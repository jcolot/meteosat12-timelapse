#!/usr/bin/env python3
"""GeoColor full discs from CIRA's SLIDER, in the renderer's frame.

  slider_frames.py --sat himawari|goes-east --date YYYY-MM-DD --out DIR [--zoom 2] [--workers 8]

Every 10-min slot from 00:00 to 24:00 (145 frames): the zoom-level tiles are
joined, and the image is resampled into the GEOS frame starfield.py uses
(2048 px, sweep y, +-HALF projection metres) centred on the satellite's
longitude. Render with STARFIELD_SAT_LON set to that longitude (printed).

Framing:
  * Himawari-9 (140.7 E): SLIDER's image is the AHI full-disc frame (11000 px at
    1 km, CFAC 40932549, i.e. 2^16/CFAC degrees of scan angle per pixel), scaled
    to the image size. Same sweep axis as ours, so an affine map; checked against
    the disc's edges (2718 px wide at zoom 2, 2719 predicted, centred to half a
    pixel).
  * GOES-19 (75.2 W): the ABI fixed grid (5424 px of 56 urad at 2 km, centres
    +-0.151844 rad), at zoom 2 exactly half that. ABI sweeps in x, so every
    frame pixel is traced to the ground and back to ABI scan angles (GOES-R PUG
    vol. 3, 5.1.2.8), then sampled.

Already-present frames are skipped; missing slots are reported (fill them with
fill_gaps.py). Then give the night side the EUMETView look the renderer expects:

  STARFIELD_SAT_LON=<lon> uv run slider_night.py DIR DIR_night

Imagery: GeoColor from CIRA/RAMMB SLIDER, credited as CIRA asks: "CSU/CIRA &
JMA/JAXA" for Himawari, "CSU/CIRA & NOAA" for GOES (the renderer's default for
these longitudes).
"""
import argparse, concurrent.futures as cf, datetime as dt, io, math, os, sys, time, urllib.request

import cv2
import numpy as np
from PIL import Image

import nightgrade as ng
import starfield as sf

URL = ("https://slider.cira.colostate.edu/data/imagery/{d:%Y/%m/%d}/{sat}---full_disk/geocolor/"
       "{d:%Y%m%d%H%M%S}/{z:02d}/{r:03d}_{c:03d}.png")
SATS = {
    # sat: SLIDER name, tile px, longitude, seconds after the slot that SLIDER's timestamps carry
    "himawari": dict(slider="himawari", tile=688, lon=140.7, secs=[0]),
    "goes-east": dict(slider="goes-19", tile=678, lon=-75.2, secs=[21, 20, 22, 19, 23, 18, 24, 17, 25]),
}
AHI_HALF_DEG = 5500 * 2 ** 16 / 40932549          # half-width of the AHI 1 km full-disc frame, scan-angle degrees
ABI_EDGE = 0.151872                               # rad: outer edge of the ABI full-disc grid (centres +-0.151844)
ABI_H = 42164160.0                                # m: ABI perspective point height + semi-major axis


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:                       # noqa: BLE001
            if getattr(e, "code", None) in (403, 404):
                return None
            time.sleep(5 * (k + 1))
    return None


def find_time(s, slot, zoom):
    """SLIDER's timestamp for a 10-min slot (scan start; GOES's carry seconds)."""
    for sec in s["secs"]:
        t = slot + dt.timedelta(seconds=sec)
        if get(URL.format(d=t, sat=s["slider"], z=zoom, r=0, c=0), tries=2) is not None:
            return t
    return None


def slot_image(s, t, zoom):
    n, T = 2 ** zoom, s["tile"]
    big = Image.new("RGB", (n * T, n * T))
    for r in range(n):
        for c in range(n):
            b = get(URL.format(d=t, sat=s["slider"], z=zoom, r=r, c=c))
            if b is None:
                return None
            big.paste(Image.open(io.BytesIO(b)).convert("RGB"), (c * T, r * T))
    return big


def ahi_to_frame(img, size=sf.NATIVE_SIZE):
    """Himawari: both frames are linear in sweep-y scan angle, same centre,
    north up, so an affine map."""
    S = img.size[0]
    ours = math.degrees(sf.HALF / sf.H_SAT)          # half-width of our frame, scan-angle degrees
    k = (ours / AHI_HALF_DEG) * (S / size)           # SLIDER px per frame px
    off = S / 2 - k * size / 2                       # pixel-centre maps: x_s + 0.5 = S/2 + (x_f + 0.5 - size/2) * k
    return img.transform((size, size), Image.AFFINE, (k, 0, off, 0, k, off), resample=Image.BICUBIC)


_ABI_MAP = {}


def abi_map(S, size=sf.NATIVE_SIZE):
    """cv2.remap maps from our frame to an S-px ABI full-disc image: the ground
    point of each frame pixel (WGS84; x toward the sub-satellite point, y east),
    seen from ABI's position, as sweep-x scan angles."""
    if S not in _ABI_MAP:
        a, b, h = sf.A_EQ, sf.B_POL, sf.H_SAT
        n = ng.surface_normals(size)                 # unit normals; the point follows from the ellipsoid
        # point on the ellipsoid with normal n: p = (a^2 nx, a^2 ny, b^2 nz) / sqrt(a^2 (nx^2+ny^2) + b^2 nz^2)
        k = 1 / np.sqrt(a * a * (n[0] ** 2 + n[1] ** 2) + b * b * n[2] ** 2)
        X, Y, Z = a * a * n[0] * k, a * a * n[1] * k, b * b * n[2] * k
        sx, sy, sz = ABI_H - X, -Y, Z
        xa = np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz))
        ya = np.arctan(sz / sx)
        px = S / (2 * ABI_EDGE)                      # px per rad
        mx = ((xa + ABI_EDGE) * px - 0.5).astype(np.float32)
        my = ((ABI_EDGE - ya) * px - 0.5).astype(np.float32)
        off = ~np.isfinite(mx)
        mx[off], my[off] = -10, -10
        _ABI_MAP[S] = (mx, my)
    return _ABI_MAP[S]


def abi_to_frame(img, size=sf.NATIVE_SIZE):
    mx, my = abi_map(img.size[0], size)
    out = cv2.remap(np.asarray(img), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return Image.fromarray(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sat", choices=sorted(SATS), required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zoom", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    s = SATS[a.sat]
    to_frame = ahi_to_frame if a.sat == "himawari" else abi_to_frame
    day = dt.date.fromisoformat(a.date)
    os.makedirs(a.out, exist_ok=True)
    t0 = dt.datetime.combine(day, dt.time())
    slots = [t0 + dt.timedelta(minutes=10 * i) for i in range(145)]
    print(f"{a.sat}: render with STARFIELD_SAT_LON={s['lon']:g}", flush=True)

    def one(slot):
        path = os.path.join(a.out, slot.strftime("%Y%m%d_%H%M") + ".jpg")
        if os.path.exists(path):
            return slot, "have"
        t = find_time(s, slot, a.zoom)
        img = slot_image(s, t, a.zoom) if t else None
        if img is None:
            return slot, "missing"
        to_frame(img).save(path + ".tmp.jpg", quality=95)
        os.replace(path + ".tmp.jpg", path)
        return slot, "ok"

    if a.sat != "himawari":
        abi_map(s["tile"] * 2 ** a.zoom)             # build once, before the threads
    missing = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, (t, st) in enumerate(ex.map(one, slots)):
            if st == "missing":
                missing.append(t.strftime("%H%M"))
            print(f"{t:%Y-%m-%d %H:%M} {st}  ({k + 1}/145)", flush=True)
    print(f"done: {145 - len(missing)}/145, missing {missing}")
    sys.exit(1 if len(missing) > 15 else 0)


if __name__ == "__main__":
    main()
