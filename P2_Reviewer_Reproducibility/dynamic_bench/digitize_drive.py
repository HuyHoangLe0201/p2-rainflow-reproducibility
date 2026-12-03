"""Digitise Fedele et al. (TTE), Fig. 13, from the publisher vector paths."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import fitz
import numpy as np


PDF_SHA256 = "7b8f1e19bb3b0bd72449682ee66da99d66879895a3cdbfb8b5566377841ca7c5"


def digitize(path):
    assert sha256(path.read_bytes()).hexdigest() == PDF_SHA256
    with fitz.open(path) as paper:
        plots = {path["seqno"]:path for path in paper[9].get_drawings()}

    t = np.linspace(0,120,1201)

    def series(seq, x0, x1, offset, scale, padded=False):
        lines = plots[seq]["items"]
        assert all(line[0] == "l" for line in lines)
        points = np.array([(p.x,p.y) for line in lines for p in line[1:]])
        assert np.min(np.diff(points[:,0])) > -0.003
        times = (points[:,0]-x0) * 120/(x1-x0)
        values = (offset-points[:,1]) / scale
        if not padded:
            assert abs(times[0]) < .01 and abs(times[-1]-120) < .01
        return np.interp(t,times,values,left=0 if padded else values[0],right=0 if padded else values[-1])

    # Calibrate against the labelled -2, 0, and +2 kW tick marks.
    power_zero = plots[277]["rect"].y0
    power_scale = (plots[276]["rect"].y0-plots[278]["rect"].y0)/4
    x0,x1 = plots[301]["rect"].x0,plots[301]["rect"].x1
    power = [series(i,x0,x1,power_zero,power_scale) for i in (301,302,303)]
    speed_top,speed_bottom = plots[370]["rect"].y0,plots[369]["rect"].y0
    speed = series(410,plots[369]["rect"].x0,plots[369]["rect"].x1,
                   speed_bottom,(speed_bottom-speed_top)/150,padded=True)
    csc_rect = plots[446]["rect"]
    sharing = series(446,csc_rect.x0,csc_rect.x1,csc_rect.y1,csc_rect.height)
    return np.column_stack((t,*power,speed,sharing))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source_pdf",type=Path)
    parser.add_argument("output_csv",type=Path)
    args = parser.parse_args()
    with args.output_csv.open("w",encoding="utf-8",newline="\n") as stream:
        np.savetxt(stream,digitize(args.source_pdf),delimiter=",",fmt="%.8f",comments="",
                   header="t_s,motor_ac_kW,rectifier_dc_kW,battery_dc_kW,motor_speed_rad_s,csc_duty")
