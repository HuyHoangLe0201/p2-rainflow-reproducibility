"""Digitise the slow electrical traces of the published Madrid braking examples."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image


AXES = {
    6: dict(digest="b397302284955abd30ff6115f9cfa63910b533150bea9b6a578760a12795eb30",
            x=(156, 1454), v=(22, 1800, 333, 1400), i=(75, 600, 989, -600),
            v_rows=(15, 190), f_rows=(398, 1030), r_rows=(465, 543), energy=(4.82, None)),
    7: dict(digest="b7f75800d0985ea9e23110cac8585dfc686772e1bd46ba3128e469805e736852",
            x=(156, 1430), v=(41, 1800, 183, 1600), i=(74, 600, 898, -600),
            v_rows=(10, 205), f_rows=(160, 630), r_rows=(300, 507), energy=(3.17, 2.53)),
}


def digitize(root, figure):
    axis = AXES[figure]
    path = root / f"madrid-fig{figure}-large.jpg"
    assert sha256(path.read_bytes()).hexdigest() == axis["digest"]
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    t = np.linspace(0, 50, 251)
    x0, x1 = axis["x"]
    recorded = [[], [], []]

    for tt in t:
        x = round(x0 + tt / 50 * (x1 - x0))
        for j, (row_name, indicator) in enumerate((
            ("v_rows", lambda r,g,b: (g-r > 10) & (g-b > 30)),
            ("f_rows", lambda r,g,b: (b-r > 44) & (g-r > 24) & (b-g > 14)),
            ("r_rows", lambda r,g,b: (np.maximum(np.maximum(r, g), b) < 103)
             & (np.abs(r-g) < 40) & (np.abs(g-b) < 40)),
        )):
            top, bottom = axis[row_name]
            r,g,b = rgb[top:bottom, x-3:x+4].transpose(2, 0, 1)
            ys, xs = np.nonzero(indicator(r, g, b))
            if j == 2:
                # Exclude the axis stroke at the very left and avoid vertical tick marks.
                keep = ((x + xs - 3) > x0 + 4)
                ys = ys[keep]
            recorded[j].append(top + np.median(ys) if len(ys) else np.nan)
    values = []
    for rows, key in zip(recorded, ("v", "i", "i")):
        y0,q0,y1,q1 = axis[key]
        y = np.asarray(rows)
        valid = np.flatnonzero(np.isfinite(y))
        assert len(valid) >= 240
        q = q0 + (np.interp(t, t[valid], y[valid]) - y0) * (q1 - q0) / (y1-y0)
        values.append(q)
    vf, current, ir = values
    ir = np.maximum(ir, 0.)
    power = vf * (current-ir)
    eps = (vf * ir)
    print(figure, "voltages", vf.min(), vf.max(), "currents", current.min(), current.max(), ir.max())
    print(figure, "peak generated kW", np.max(-power)/1e3,
          "signed kWh", -np.trapezoid(power,t)/3.6e6,
          "dissipated kWh", np.trapezoid(eps,t)/3.6e6, "published", axis["energy"])
    np.savetxt(root / f"madrid-fig{figure}-trace.csv", np.column_stack((t,vf,current,ir,power)),
               fmt="%.10f", delimiter=",", header="time_s,filtered_voltage_V,cabinet_current_A,rheostat_mean_current_A,signed_inverter_dc_power_W", comments="")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for number in ([int(sys.argv[2])] if len(sys.argv) > 2 else (6, 7)):
        digitize(root, number)
