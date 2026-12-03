"""Extract the plotted phase-a and phase-b traces of Fedele Fig. 11(c,d)."""

from argparse import ArgumentParser
from pathlib import Path

import fitz
import numpy as np


def intersections(items, x):
    segments = np.array([[tuple(seg[1]),tuple(seg[2])] for seg in items if seg[0] == "l"])
    left,right = segments[:,0],segments[:,1]
    nonvertical = left[:,0] != right[:,0]
    out = []
    for xx in x:
        cuts = nonvertical & (np.minimum(left[:,0],right[:,0]) <= xx) & (xx < np.maximum(left[:,0],right[:,0]))
        a,b = left[cuts],right[cuts]
        assert len(a)
        yy = a[:,1]+(xx-a[:,0])*(b[:,1]-a[:,1])/(b[:,0]-a[:,0])
        out.append((yy.min()+yy.max())/2)
    return np.array(out)


def digitise(pdf, output):
    doc = fitz.open(pdf)
    page = doc[6]
    assert "Experimental waveforms of ac and dc currents" in page.get_text()
    paths = page.get_drawings()
    boxes = {"development": (2017,2018,348.163,548.383,251.941),
             "holdout": (2664,2665,348.723,548.020,335.199)}
    t = np.arange(20,1581)/4000
    for case,(a,b,start,stop,zero) in boxes.items():
        assert len(paths[a]["items"]) > 1500 and len(paths[b]["items"]) > 1500
        x = np.interp(t,(0,.4),(start,stop))
        # 5 A per annotated vertical grid interval (3.253 points).
        phase = [(zero-intersections(paths[k]["items"], x))*5/3.253 for k in (a,b)]
        np.savetxt(output/f"{case}-phase-current.csv",np.column_stack((t,*phase)),fmt="%.9f",
                   delimiter=",",newline="\n",header="time_s,phase_a_A,phase_b_A",comments="")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    digitise(args.pdf,args.output)
