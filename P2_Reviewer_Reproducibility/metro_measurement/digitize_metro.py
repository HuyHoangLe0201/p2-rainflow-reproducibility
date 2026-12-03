"""Recover slow measurements from published Shanghai plots and compare power balances."""

from hashlib import sha256
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def read_image(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def trace(image, time, x_axis, y_axis, colour, mode="median"):
    x0, x1, max_time = x_axis
    y0, value0, y1, value1 = y_axis
    lo = max(0, min(y0, y1) - 4)
    hi = min(image.shape[0], max(y0, y1) + 5)
    estimates = []
    for t in time:
        x = round(x0 + (x1 - x0) * t / max_time)
        r, g, b = image[lo:hi, x - 2:x + 3].transpose(2, 0, 1)
        mask = (b > r + 65) & (b > g + 65) if colour == "blue" else (
            (b > g + 65) & (r > g + 65) & (r > 85))
        rows, _ = np.nonzero(mask)
        if not len(rows):
            estimates.append(np.nan)
            continue
        selector = {"median": np.median, "max": np.max, "min": np.min}
        y = lo + selector[mode](rows)
        estimates.append(value0 + (y - y0) * (value1 - value0) / (y1 - y0))
    return np.array(estimates)


def main(folder):
    spec = json.loads((folder / "metro_protocol.json").read_bytes())
    fig7 = read_image(folder / "shanghai-fig7.png", spec["fig7_sha256"])
    fig8 = read_image(folder / "shanghai-fig8.png", spec["fig8_sha256"])
    time = np.arange(181) / 4
    speed = trace(fig7, time, (227, 1865, 50), (776, 0, 25, 60), "blue")
    assert np.isfinite(speed[(time >= 4) & (time < 44)]).all()
    speed = np.maximum(0., np.nan_to_num(speed)) / 3.6
    speed[time < 3] = 0.
    speed[-1] = 0.
    voltage = trace(fig7, time, (2287, 3927, 50), (776, 1300, 25, 1900), "blue")
    # The current graph occupies 700 A above zero; include the extra top range.
    current = trace(fig7, time, (230, 1866, 50), (1943, -200, 1192, 700), "blue")
    pos = trace(fig8, time, (311, 2659, 45), (1427, -1000, 31, 1000), "magenta")
    brake_pulse = trace(fig8, time, (311, 2659, 45), (1427, -1000, 31, 1000), "blue", "max")
    # Restrict the Figure 8 blue channel to the braking window, clear of its legend.
    brake_pulse[(time < 30) | (time > 42)] = np.nan
    chopper = trace(fig7, time, (2284, 3922, 50), (1943, 0, 1192, 1600), "blue", "min")
    smoothed = []
    for index, centre in enumerate(time):
        left = min(max(index - 4, 0), len(time) - 9)
        samples = slice(left, left + 9)
        coeff = np.polynomial.polynomial.polyfit(time[samples] - centre, speed[samples], 2)
        smoothed.append(coeff[:2])
    speed_smoothed, acceleration = np.array(smoothed).T
    speed_smoothed = np.maximum(0., speed_smoothed)
    a, b, c = spec["davis_N_m_per_s"]
    resistance = a + b * speed_smoothed + c * speed_smoothed**2
    wheel = (spec["train_mass_kg"] * acceleration + resistance) * speed_smoothed
    predicted = wheel / spec["cars_equal_share"] / 1000
    measured = voltage * current / 1000
    first, last = spec["validation_window_s"]
    drive = (time >= first) & (time <= last)
    a0, a1 = spec["braking_check_window_s"]
    braking = (time >= a0) & (time <= a1)
    assert np.isfinite(measured[drive]).all() and np.isfinite(pos[drive]).all()
    assert np.isfinite(measured[braking]).all() and np.isfinite(brake_pulse[braking]).all()

    def energy(signal, mask):
        return float(np.trapezoid(signal[mask], time[mask]) / 1000)

    def error(pred, sensor, mask):
        delta = (pred - sensor)[mask]
        return dict(MAE_kW=float(np.mean(np.abs(delta))),
                    rms_kW=float(np.sqrt(np.mean(delta**2))),
                    bias_kW=float(np.mean(delta)))

    report = dict(traction_window_s=[first, last], brake_window_s=[a0, a1],
                  traction_DC_MJ=energy(measured, drive), traction_fig8_MJ=energy(pos, drive),
                  traction_kinematic_MJ=energy(predicted, drive),
                  traction_consistency=error(pos, measured, drive),
                  traction_kinematic_error=error(predicted, measured, drive),
                  brake_grid_return_MJ=energy(np.maximum(-measured, 0.), braking),
                  brake_kinematic_MJ=energy(np.maximum(-predicted, 0.), braking),
                  brake_pulse_peak_kW=float(np.nanmax(-brake_pulse)),
                  chopper_upper_edge_peak_A=float(np.nanmax(chopper[braking])))
    with (folder / "metro_trace.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["time_s", "speed_m_s", "smoothed_speed_m_s", "wheel_power_W",
                         "dc_voltage_V", "dc_current_A", "figure8_absorbed_kW",
                         "figure8_braking_pulse_kW", "chopper_upper_edge_A"])
        writer.writerows(zip(time, speed, speed_smoothed, wheel, voltage, current, pos,
                             brake_pulse, chopper))
    (folder / "metro_measurement_check.json").write_text(json.dumps(report, indent=2) + "\n",
                                                         encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
