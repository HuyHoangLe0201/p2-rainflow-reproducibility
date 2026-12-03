"""Digitise three power traces from E464 brake measurements, Fig. 4(a)."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image


def digitize(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    assert rgb.shape == (562, 1404, 3)
    times = np.arange(231) / 10
    px = 100 + times * (759.5 - 100) / 20
    columns = [[], [], []]
    for i, x in enumerate(np.rint(px).astype(int)):
        left, right = max(103,x-1), min(856,x+2)
        r,g,b = rgb[83:496,left:right].transpose(2,0,1)
        y = np.arange(83,496)[:,None]
        legend = (x >= 478) & (y >= 423)
        masks = [(b-r > 65) & (g-r > 33) & (y > 115) & ~legend,
                 (r>163) & (g<128) & (b<128) & (r-g>88) & (r-b>88) & (y>142) & ~legend,
                 (np.maximum(np.maximum(r,g),b)<100) & (y<189) & (y>85)]
        for result, mask in zip(columns,masks):
            rows = np.where(mask)[0]
            result.append(np.median(rows)+83 if rows.size else np.nan)
    power = []
    for result in columns:
        keep = np.flatnonzero(np.isfinite(result))
        assert keep.size > 205
        pixels = np.interp(times, times[keep], np.asarray(result)[keep])
        power.append((185.5-pixels) * (3000 / (499.5-185.5)))
    return np.column_stack((times,*power))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    np.savetxt(args.output, digitize(args.image), fmt="%.8f", delimiter=",", newline="\n",
               header="time_s,pantograph_kW,braking_kW,rheostat_kW", comments="")
