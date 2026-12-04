#!/usr/bin/env python3
"""Give SLIDER's GeoColor night side (Himawari, GOES) the EUMETView GeoColour look.

  slider_night.py IN_DIR OUT_DIR        (with STARFIELD_SAT_LON: 140.7 Himawari, -75.2 GOES-East)

The renderer's night grade (nightgrade.py) was tuned on EUMETView frames:
navy background, clouds as light above it. CIRA's GeoColor draws the night a
little differently: a neutral black sea, purple land, more and brighter grey
cloud, and low cloud light blue at the top of the scale. Rendered as is, the
night side comes out greyer and hazier than the Meteosat videos.

This remaps only the night side (solar zenith ramp NIGHT_ZEN): the luminance by
a quantile-matching curve, then the colour, per luminance, from SLIDER's mean
chroma to EUMETView's, keeping part (KEEP) of each pixel's own colour. Both
tables were fitted on full-night pixels (zenith > 100 deg): six SLIDER frames
of 2026-12-02 (13-18 UTC) against seven EUMETView frames of 2026-11-08/09
(21-02 UTC). City lights are left as they are.
"""
import datetime as dt, glob, os, shutil, sys

import numpy as np
from PIL import Image

import nightgrade as ng
import starfield as sf

NIGHT_ZEN = (82.0, 90.0)
KEEP = 0.5
# luminance quantiles (0, 2.5, ..., 97.5, 99.5, 100 %): SLIDER -> EUMETView
L_SL = [0.0, 5.0, 7.0, 8.0, 9.7, 11.0, 12.0, 14.0, 15.0, 17.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.3,
        31.0, 34.0, 37.0, 40.0, 44.0, 48.3, 53.0, 57.3, 62.0, 67.0, 72.3, 78.0, 84.0, 91.0, 98.3,
        106.0, 114.0, 122.3, 131.0, 139.0, 148.7, 159.7, 172.3, 188.7, 212.0, 255.0]
L_EV = [0.0, 8.3, 9.0, 9.3, 9.7, 10.3, 11.0, 12.0, 13.3, 15.0, 16.3, 18.3, 20.3, 22.3, 24.3, 27.0,
        29.3, 31.7, 34.0, 36.3, 39.0, 41.3, 43.3, 45.7, 48.7, 52.0, 55.7, 60.0, 64.3, 69.0, 74.0,
        79.3, 84.7, 90.7, 96.7, 103.7, 111.3, 121.0, 134.0, 155.0, 197.0, 255.0]
# mean chroma (RGB minus luminance) in 20-level luminance bins centred on BINS
BINS = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230]
CH_SL = [[-0.1, -0.1, 0.2], [-1.0, -1.8, 2.8], [-2.4, -3.2, 5.7], [-3.5, -3.0, 6.6], [-3.7, -2.3, 6.0],
         [-4.1, -2.3, 6.4], [-4.9, -2.4, 7.3], [-5.9, -2.3, 8.2], [-7.0, -2.1, 9.1], [-9.2, -1.8, 11.1],
         [-19.6, -1.8, 21.4], [-19.4, -1.6, 21.1]]
CH_EV = [[-3.9, -3.1, 7.1], [-5.2, -4.1, 9.3], [-6.3, -4.7, 11.0], [-7.8, -2.9, 10.8], [-10.7, -2.4, 13.1],
         [-13.1, -2.0, 15.2], [-12.9, -1.7, 14.6], [-10.7, -1.3, 12.0], [-10.0, -1.0, 11.0], [-2.1, -0.3, 2.4],
         [0.2, -0.1, -0.1], [0.5, -0.0, -0.5]]


def chroma(table, L):
    t = np.asarray(table, np.float32)
    return np.stack([np.interp(L, BINS, t[:, k]) for k in range(3)], -1)


def lights(img):
    """City lights: warm pixels (red well above blue), as in NightGrade."""
    rb = img[..., 0] - img[..., 2]
    return np.clip((rb - 10) / 20, 0, 1)


def remap(img):
    """The full-night remap of a float32 (H, W, 3) 0-255 SLIDER frame."""
    L = img.mean(-1)
    L2 = np.interp(L, L_SL, L_EV).astype(np.float32)
    own = img - L[..., None] - chroma(CH_SL, L)
    out = L2[..., None] + chroma(CH_EV, L2) + KEEP * own
    # never warm: SLIDER's whitest tops sit in its bluest bins, so subtracting
    # that bin's mean would tint them red, and the renderer would take them
    # for city lights
    warm = np.maximum(out[..., 0] - out[..., 2], 0) / 2
    out[..., 0] -= warm
    out[..., 2] += warm
    w = lights(img)[..., None]
    return np.clip(out + w * (img - out), 0, 255)


def grade(img, sun_dir):
    """img: float32 (H, W, 3); sun_dir: unit vector to the Sun, satellite axes."""
    n = ng.night_weight_band(sun_dir, *NIGHT_ZEN)
    n = (n * np.isfinite(ng.load_normals()[0]))[..., None]     # the disc only: space stays black
    return img + n * (remap(img) - img)


def main():
    src, dst = sys.argv[1:3]
    if not sf.SAT_LON:
        sys.exit("set STARFIELD_SAT_LON (140.7 Himawari-9, -75.2 GOES-19)")
    os.makedirs(dst, exist_ok=True)
    sky = sf.Sky(mag_limit=1.0)
    for f in glob.glob(os.path.join(src, "*.txt")):             # e.g. fill_gaps.py's SYNTHETIC.txt
        shutil.copy(f, dst)
    for f in sorted(glob.glob(os.path.join(src, "*.jpg"))):
        out = os.path.join(dst, os.path.basename(f))
        if os.path.exists(out):
            continue
        t = dt.datetime.strptime(os.path.basename(f)[:13], "%Y%m%d_%H%M").replace(tzinfo=dt.timezone.utc)
        img = np.asarray(Image.open(f).convert("RGB"), np.float32)
        Image.fromarray(grade(img, sky.sun_dir(t)).round().astype(np.uint8)).save(out, quality=95)
        print(os.path.basename(f), flush=True)


if __name__ == "__main__":
    main()
