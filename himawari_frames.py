#!/usr/bin/env python3
"""Himawari-9 GeoColor full discs from CIRA's SLIDER, in the renderer's frame.

  himawari_frames.py --date YYYY-MM-DD --out DIR [--zoom 2] [--workers 8]

Every 10-min slot from 00:00 to 24:00 (145 frames): the zoom-level tiles
(688 px each, 4 x 4 at zoom 2) are joined, and the image is resampled into
the GEOS frame starfield.py uses (2048 px, sweep y, +-HALF projection metres),
centred on Himawari's 140.7 E. Render with STARFIELD_SAT_LON=140.7.

Framing: SLIDER's Himawari image is the AHI full-disc frame (11000 px at
1 km, CFAC 40932549, i.e. 2^16/CFAC degrees of scan angle per pixel) scaled to
the image size; checked against the disc's edges (2718 px wide at zoom 2,
2719 predicted, centred to half a pixel).

Imagery: NOAA/JMA Himawari-9 GeoColor by CIRA/RAMMB SLIDER. Already-present
frames are skipped; missing slots are reported (fill them with fill_gaps.py),
then give the night side the EUMETView look the renderer expects:

  STARFIELD_SAT_LON=140.7 uv run slider_night.py DIR DIR_night
"""
import argparse, concurrent.futures as cf, datetime as dt, io, math, os, sys, time, urllib.request

import numpy as np
from PIL import Image

import starfield as sf

URL = "https://slider.cira.colostate.edu/data/imagery/{d:%Y/%m/%d}/himawari---full_disk/geocolor/{d:%Y%m%d%H%M%S}/{z:02d}/{r:03d}_{c:03d}.png"
TILE = 688
AHI_HALF_DEG = 5500 * 2 ** 16 / 40932549          # half-width of the AHI 1 km full-disc frame, scan-angle degrees
SAT_LON = 140.7


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:                       # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return None
            time.sleep(5 * (k + 1))
    return None


def slot_image(t, zoom):
    n = 2 ** zoom
    big = Image.new("RGB", (n * TILE, n * TILE))
    for r in range(n):
        for c in range(n):
            b = get(URL.format(d=t, z=zoom, r=r, c=c))
            if b is None:
                return None
            big.paste(Image.open(io.BytesIO(b)).convert("RGB"), (c * TILE, r * TILE))
    return big


def to_frame(img, size=sf.NATIVE_SIZE):
    """Resample the SLIDER image into the renderer's GEOS frame (an affine map:
    both are linear in scan angle, same centre, north up)."""
    S = img.size[0]
    ours = math.degrees(sf.HALF / sf.H_SAT)          # half-width of our frame, scan-angle degrees
    k = (ours / AHI_HALF_DEG) * (S / size)           # SLIDER px per frame px
    off = S / 2 - k * size / 2                       # pixel-centre maps: x_s + 0.5 = S/2 + (x_f + 0.5 - size/2) * k
    return img.transform((size, size), Image.AFFINE, (k, 0, off, 0, k, off), resample=Image.BICUBIC)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zoom", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    day = dt.date.fromisoformat(a.date)
    os.makedirs(a.out, exist_ok=True)
    t0 = dt.datetime.combine(day, dt.time())
    slots = [t0 + dt.timedelta(minutes=10 * i) for i in range(145)]

    def one(t):
        path = os.path.join(a.out, t.strftime("%Y%m%d_%H%M") + ".jpg")
        if os.path.exists(path):
            return t, "have"
        img = slot_image(t, a.zoom)
        if img is None:
            return t, "missing"
        to_frame(img).save(path + ".tmp.jpg", quality=95)
        os.replace(path + ".tmp.jpg", path)
        return t, "ok"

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
