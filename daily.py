#!/usr/bin/env python3
"""One day, end to end, for scheduled runs (GitHub Actions) or by hand.

  daily.py raw --shard K --shards N [--date ...] [--budget-min 150]
      Frames from raw FCI data (EUMETSAT Data Store, EUMETSAT_KEY/SECRET):
      every N-th 10-min slot starting at K, downloaded, turned into
      geocolour/fog/ir frames in work/<day>/ and deleted (needs the "raw" extra).
  daily.py gather [--date ...] [--fallback-min M]
      After the shards are merged into work/<day>/: fills missing slots,
      writes work/<day>/status.json. With --fallback-min, a day with too few
      raw frames (Data Store outage) is downloaded whole from EUMETView instead,
      within M minutes (one source per day keeps the look consistent).
  daily.py download [--date YYYY-MM-DD] [--budget-min 330]
      Alternative source: GeoColour + infrared night layers from EUMETView
      (repeated passes until complete or out of time budget), then gather.
  daily.py render --cut full|short [--date ...] [--device cpu|mps]
      60 s 16:9 (full) or 15 s 9:16 portrait (short) 4K video into out/.
  daily.py notes [--date ...]
      Release notes (markdown) on stdout.

--date defaults to yesterday (UTC).
"""
import argparse, datetime as dt, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LAYERS = {                       # folder -> (EUMETView layer, required)
    "geocolour": ("mtg_fd:rgb_geocolour", True),
    "ir": ("mtg_fd:ir105_hrfi", False),
    "fog": ("mtg_fd:rgb_fog", False),
}
SLOTS = 145                      # 00:00 .. 24:00 every 10 min
MIN_GEOCOLOUR = 130              # raw: below this the day is fetched from EUMETView instead
MIN_RENDER = 100                 # below this the day is not rendered
MAX_FILL = 3                     # longest run of missing slots filled by motion interpolation; a
                                 # longer gap (an outage of the satellite itself) is shown as such
ATTEMPTS = 6                     # raw: per slot (1 GB downloads are sometimes cut short)
MASK = os.path.join(HERE, "data", "mask.png")
CUTS = {                         # name -> (file suffix, interpolate.py args)
    "full": ("", ["--canvas", "3840x2160"]),
    # 15 s portrait 9:16 (Shorts / Reels), the whole disc across the width:
    # every 4th frame, longer shutter to keep the motion smooth
    "short": ("_15s_vertical", ["--canvas", "2160x3840", "--earth-px", "2020",
                                "--stride", "4", "--shutter", "2.0", "--body-shutter", "0.2"]),
}


def day_of(a):
    return dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)


WORK = os.environ.get("DAILY_WORK", os.path.join(HERE, "work"))


def work_dir(day):
    return os.path.join(WORK, day.strftime("%Y%m%d"))


def count(d, real=False):
    """Frames in d; real=True leaves out slots filled by fill_gaps.py."""
    if not os.path.isdir(d):
        return 0
    n = len([f for f in os.listdir(d) if f[:8].isdigit()])
    syn = os.path.join(d, "SYNTHETIC.txt")
    if real and os.path.exists(syn):
        n -= len(open(syn).read().splitlines())
    return n


def fetch(layer, start, end, out, fmt="jpeg"):
    """One downloader pass (skips frames already there). Returns a Popen."""
    cmd = [PY, os.path.join(HERE, "eumetview_frames.py"), "--start", start, "--end", end,
           "--format", fmt, "--layer", layer, "--out", out]
    log = open(out + ".log", "a")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)


def ensure_mask(day=None):
    """RGBA PNG whose alpha marks the Earth disc, from the projection geometry
    (anti-aliased by 2x supersampling); matches EUMETView's PNG alpha."""
    if os.path.exists(MASK):
        return
    import cv2, numpy as np
    from PIL import Image
    import nightgrade as ng
    import starfield as sf
    n = ng.surface_normals(2 * sf.NATIVE_SIZE)
    a = cv2.resize((~np.isnan(n[0])).astype(np.float32), (sf.NATIVE_SIZE,) * 2,
                   interpolation=cv2.INTER_AREA)
    rgba = np.zeros((sf.NATIVE_SIZE, sf.NATIVE_SIZE, 4), np.uint8)
    rgba[..., 3] = np.round(a * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(MASK), exist_ok=True)
    Image.fromarray(rgba).save(MASK)


def download(a, finish=True):
    day = day_of(a)
    wd = work_dir(day)
    os.makedirs(wd, exist_ok=True)
    start, end = f"{day.isoformat()}T00:00", f"{(day + dt.timedelta(days=1)).isoformat()}T00:00"
    deadline = time.time() + a.budget_min * 60
    ensure_mask(day)
    # all layers in parallel, repeated passes (the server times out and
    # returns 500s), until each is complete or the time budget is spent
    pending = {name: None for name in LAYERS}
    passes = {name: 0 for name in LAYERS}
    while pending and time.time() < deadline:
        for name in list(pending):
            p = pending[name]
            if p is not None and p.poll() is None:
                continue
            out = os.path.join(wd, name)
            if count(out) >= SLOTS or passes[name] >= a.passes:
                pending.pop(name)
                continue
            passes[name] += 1
            print(f"{name}: pass {passes[name]} ({count(out)}/{SLOTS})", flush=True)
            pending[name] = fetch(LAYERS[name][0], start, end, out)
        time.sleep(10)
    for p in pending.values():
        if p is not None and p.poll() is None:
            p.terminate()
    if finish:
        gather_dir(wd, day, "EUMETView")


def raw(a):
    sys.path.insert(0, os.path.join(HERE, "raw"))
    import datastore
    import fci_frame
    day = day_of(a)
    wd = work_dir(day)
    tmp = os.path.join(WORK, "raw_tmp")
    os.makedirs(tmp, exist_ok=True)
    t0 = dt.datetime.combine(day, dt.time())
    slots = [t0 + dt.timedelta(minutes=10 * i) for i in range(SLOTS) if i % a.shards == a.shard]
    built, failed = 0, []
    deadline = time.time() + a.budget_min * 60            # a failing Data Store leaves time for the fallback
    for k, t in enumerate(slots):
        if time.time() > deadline:
            failed += [s.strftime("%Y%m%d_%H%M") + ".jpg" for s in slots[k:]]
            print(f"time budget spent: {len(slots) - k} slot(s) not tried", flush=True)
            break
        name = t.strftime("%Y%m%d_%H%M") + ".jpg"
        if all(os.path.exists(os.path.join(wd, sub, name)) for sub in LAYERS):
            continue
        for attempt in range(ATTEMPTS):
            if attempt and time.time() > deadline:
                failed.append(name)
                break
            try:
                ids = [p for p in datastore.search(datastore.FDHSI, t.strftime("%Y-%m-%dT%H:%M:00Z"),
                                                   (t + dt.timedelta(minutes=9, seconds=59)).strftime("%Y-%m-%dT%H:%M:%SZ"))
                       if fci_frame.slot_time(p + ".zip") == t]
                if not ids:
                    print(f"{name}: no product", flush=True)
                    break
                t1 = time.time()
                z = datastore.download(datastore.FDHSI, ids[0], tmp, datastore.token())
                t2 = time.time()
                fci_frame.build(z, wd)
                print(f"{name}: ok ({k + 1}/{len(slots)}, download {t2 - t1:.0f} s, build {time.time() - t2:.0f} s)",
                      flush=True)
                built += 1
                break
            except Exception as e:                            # noqa: BLE001  (one slot must not stop the shard)
                print(f"{name}: attempt {attempt + 1} failed: {e}", flush=True)
                if "401" in str(e):
                    datastore.token(force=True)
                for f in os.listdir(tmp):
                    p = os.path.join(tmp, f)
                    (os.remove if os.path.isfile(p) else __import__("shutil").rmtree)(p)
                time.sleep(30 * (attempt + 1))
        else:                                                 # no break: every attempt failed
            failed.append(name)
    print(f"shard {a.shard}/{a.shards}: {built} built, {len(failed)} failed {failed}", flush=True)
    if failed and not built:                                  # nothing at all: make the job fail
        sys.exit(f"shard {a.shard}: every slot failed")


def gather(a):
    day = day_of(a)
    wd = work_dir(day)
    n = count(os.path.join(wd, "geocolour"))
    source = "raw FCI Level 1c (EUMETSAT Data Store)"
    if n < MIN_GEOCOLOUR and a.fallback_min:
        print(f"only {n} raw GeoColour frames: the whole day from EUMETView instead", flush=True)
        kept = wd + "_raw"
        if os.path.isdir(wd):
            shutil.rmtree(kept, ignore_errors=True)
            os.rename(wd, kept)
        a.budget_min = a.fallback_min
        download(a, finish=False)
        m = count(os.path.join(wd, "geocolour"))
        if m > n:
            source = "EUMETView"
            shutil.rmtree(kept, ignore_errors=True)
        else:                     # the same slots are missing there: a gap in the satellite's own data
            print(f"EUMETView has {m}: keeping the {n} raw frames", flush=True)
            shutil.rmtree(wd, ignore_errors=True)
            if os.path.isdir(kept):
                os.rename(kept, wd)
    gather_dir(wd, day, source)


def gaps(d):
    """Runs of missing 10-min slots in d (after filling): [(first, last) missing slot time]."""
    have = {f[:13] for f in os.listdir(d) if f[:8].isdigit()} if os.path.isdir(d) else set()
    t0 = dt.datetime.strptime(os.path.basename(os.path.dirname(d.rstrip("/"))), "%Y%m%d")
    out, run = [], None
    for i in range(SLOTS):
        t = t0 + dt.timedelta(minutes=10 * i)
        if t.strftime("%Y%m%d_%H%M") not in have:
            run = (run[0], t) if run else (t, t)
        elif run:
            out.append(run)
            run = None
    return out + ([run] if run else [])


def gather_dir(wd, day, source):
    ensure_mask()
    have = {name: count(os.path.join(wd, name), real=True) for name in LAYERS}
    print("frames:", have, flush=True)
    if have["geocolour"] < MIN_RENDER:
        sys.exit(f"only {have['geocolour']} GeoColour frames: not rendering this day")
    # fill short runs of missing slots (flow midpoints, listed in SYNTHETIC.txt);
    # longer ones stay empty and the renderer shows them as missing data
    for name in LAYERS:
        out = os.path.join(wd, name)
        if 2 <= count(out) < SLOTS:
            subprocess.run([PY, os.path.join(HERE, "fill_gaps.py"), out, MASK, "--max-missing", str(MAX_FILL)],
                           check=True, cwd=HERE)
    names = lambda n: sorted(f for f in os.listdir(os.path.join(wd, n)) if f[:8].isdigit()) \
        if os.path.isdir(os.path.join(wd, n)) else []
    # infrared night layers only if they cover every GeoColour frame
    night = all(set(names("geocolour")) <= set(names(n)) for n in ("ir", "fog"))
    synth = {}
    for name in LAYERS:
        f = os.path.join(wd, name, "SYNTHETIC.txt")
        synth[name] = len(open(f).read().splitlines()) if os.path.exists(f) else 0
    nodata = [f"{a:%H:%M}\u2013{b:%H:%M}" for a, b in gaps(os.path.join(wd, "geocolour"))]
    status = dict(day=day.isoformat(), source=source, downloaded=have, synthetic=synth, night_layers=night,
                  nodata=nodata)
    json.dump(status, open(os.path.join(wd, "status.json"), "w"), indent=1)
    print(json.dumps(status), flush=True)


def render(a):
    day = day_of(a)
    wd = work_dir(day)
    st = json.load(open(os.path.join(wd, "status.json")))
    ensure_mask()                  # EUMETView days hand on no mask: it is computed from the geometry
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    suffix, args = CUTS[a.cut]
    name = f"earth_{day.isoformat()}_4k{suffix}.mp4"
    cmd = [PY, os.path.join(HERE, "interpolate.py"), os.path.join(wd, "geocolour"),
           "--mask", MASK, "--sky-strength", "0.4",
           "--device", a.device, "-o", os.path.join(HERE, "out", name)] + args
    if st["night_layers"]:
        cmd += ["--night-fog", os.path.join(wd, "fog"), "--night-ir", os.path.join(wd, "ir")]
    if a.workers:
        cmd += ["--workers", str(a.workers)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def notes(a):
    day = day_of(a)
    st = json.load(open(os.path.join(work_dir(day), "status.json")))
    syn = st["synthetic"]["geocolour"]
    nodata = st.get("nodata") or []
    print(f"""The Earth from **Meteosat-12 (MTG-I1)**, 36,000 km above 0°N 0°E, on {day:%-d %B %Y} (UTC),
every 10 minutes, with the real sky behind it: stars, Moon and planets where they actually were.

- `earth_{day}_4k.mp4`: 60 s, 3840×2160, 24 fps
- `earth_{day}_4k_15s_vertical.mp4`: 15 s, 2160×3840 portrait (Shorts / Reels)

Frames: {st['downloaded']['geocolour']}/145 from {st.get('source', 'EUMETView')}{f', {syn} missing slot(s) filled by motion interpolation' if syn else ''}{f'; no data from the satellite {", ".join(nodata)} UTC, shown as a blank disc' if nodata else ''}.
Night clouds: {'GeoColour + infrared fog / low-cloud and 10.5 µm layers' if st['night_layers'] else 'GeoColour'}.

Contains modified EUMETSAT Meteosat data {day.year} (CC BY 4.0). Stars: ESA Hipparcos. Moon and planets: NASA/JPL DE421.
Milky Way: NASA SVS. Zodiacal light: Leinert et al. 1998.""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["raw", "gather", "download", "render", "notes"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--date", help="YYYY-MM-DD (default: yesterday, UTC)")
    p.add_argument("--budget-min", type=float, default=330, help="download / raw: time budget (min)")
    p.add_argument("--fallback-min", type=float, default=0,
                   help="gather: EUMETView time budget (min) if the raw frames fall short (0: no fallback)")
    p.add_argument("--passes", type=int, default=8, help="download: max passes per layer")
    p.add_argument("--cut", choices=list(CUTS), default="full")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--workers", type=int)
    a = p.parse_args()
    {"raw": raw, "gather": gather, "download": download, "render": render, "notes": notes}[a.step](a)


if __name__ == "__main__":
    main()
