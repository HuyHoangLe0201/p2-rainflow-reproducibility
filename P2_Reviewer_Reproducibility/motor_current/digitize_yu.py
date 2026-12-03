"""Extract the lower green and upper red motor-current traces in Yu Fig. 3(e)."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image


def digitize(image):
    img = np.asarray(Image.open(image).convert("RGB"), dtype=np.int16)
    assert img.shape == (735,1208,3)
    t = np.arange(1290.,1409.)
    x = np.rint(109. + (t-1300.)*(460.-109.)/200).astype(int)
    r,g,b = img[510:631,x,:].transpose(2,0,1)
    y = 510 + np.arange(r.shape[0])[:,None]
    green_score = (g-r)+(g-b)
    valid_green = (g-r >= 9) & (g-b >= 4) & (r<235) & (b<235)
    green_i = np.argmax(np.where(valid_green,green_score,-1),axis=0)
    assert np.all(valid_green[green_i,np.arange(len(t))])
    green_y = 510+green_i
    near = (y <= green_y+2) & (y >= green_y-16)
    red_score = (r-g) - np.abs(g-b)
    valid_red = (r-g >= 24) & (r-b >= 26) & (red_score >= 14) & near
    red_i = np.argmax(np.where(valid_red,red_score,-1),axis=0)
    has_red = valid_red[red_i,np.arange(len(t))]
    scale = 600/(629.5-516.7)
    lower = np.maximum((629.5-green_y)*scale,0.)
    upper = np.where(has_red,np.maximum((629.5-(510+red_i))*scale,0.),np.nan)
    return np.column_stack((t,lower,upper))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("csv",type=Path)
    args = parser.parse_args()
    np.savetxt(args.csv,digitize(args.image),delimiter=",",fmt="%.8f",newline="\n",
               header="source_time_s,green_i7_A,red_i2_A",comments="")
