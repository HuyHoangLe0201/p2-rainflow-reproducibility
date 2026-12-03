"""Audit the E464 archive independently of the converter simulator."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_bytes(),parse_float=D)


def verify(results):
    source = Path(__file__).parent
    spec, data = load(source/"protocol.json"), load(results/"result.json")
    trace = source/"e464-fig4-trace.csv"
    assert data["trace_sha256"] == spec["trace_sha256"] == sha256(trace.read_bytes()).hexdigest()
    assert sha256((source/"protocol.json").read_bytes()).hexdigest() == data["protocol_sha256"]
    assert spec["budget"] == data["budget"] == D("4.018221482789021")
    t,line,brake,resistors = np.loadtxt(trace,skiprows=1,delimiter=",").T
    energies = [-np.trapezoid(series,t)/3600 for series in (brake,line-resistors)]
    np.testing.assert_allclose(energies,[float(data[name]) for name in ("red_integral_kWh","balance_integral_kWh")],rtol=1e-13)
    assert abs(energies[1]/energies[0]-1) < float(spec["energy_fraction_limit"])
    assert (np.sqrt(np.mean((brake-line+resistors)**2))/-min(brake)) < float(spec["normalized_power_rmse_limit"])
    assert data["steps"] == 140000 and data["dt_s"] == D("0.0002")

    rows = data["catalogue"]
    assert data["attempted"] == len(rows) == 36
    assert [row["policy"] for row in rows] == [[0,j,k] for j,k in product(range(6),repeat=2)]

    def tracking(row):
        return row["rms_A"], row["peak_bound_C"], row["policy"]

    complete = [r for r in rows if r["completed"]]
    assert data["screened"] == len(complete)
    eligible = [r for r in complete if r["rest_peak_A"] <= spec["rest_max_sampled_phase_abs_current_A"]
                and r["braking_work_J"] < 0]
    thermal = min(eligible,key=tracking)
    work = thermal["braking_work_J"]
    delta = spec["braking_relative"]
    cap = min(spec["braking_rms_cap_A"],(1+delta)*thermal["braking_rms_A"]+spec["braking_rms_offset_A"])
    matching = [r for r in eligible if abs(r["braking_work_J"]-work) <= delta*abs(work) and r["braking_rms_A"] <= cap]
    within = [r for r in matching if r["RF_max"] <= spec["budget"]]
    for row in complete:
        assert row["terminal"]["pass_terminal"] and len(row["RF_per_device"]) == 30
        assert row["RF_max"] == max(row["RF_per_device"])
        assert row["budget_pass"] == (row["RF_max"] <= spec["budget"])
        assert row["service_matched"] == (row in matching)
    for name,group in (("matched",matching),("within",within)):
        assert data[name] == len(group)
        assert data[f"distinct_{name}"] == len({row["actions_sha256"] for row in group})
    hard = min(within,key=tracking,default=None)
    soft = min(matching,key=lambda r:(r["rms_A"]**2/D("958.01509303036") + r["RF_max"]/D("6.908540936915"),*tracking(r)))
    lowest = min(matching,key=lambda r:(r["RF_max"],r["rms_A"],r["policy"]))
    decision = "refuse" if hard is None else "retain" if hard["actions_sha256"] == thermal["actions_sha256"] else "change"
    assert data["decision"] == decision
    selections = {key:row for key,row in (("thermal",thermal),("minimum",lowest),("soft",soft),("hard",hard)) if row is not None}
    assert selections.keys() == data["picks"].keys()
    with np.load(results/"witness_actions.npz",allow_pickle=False) as witness:
        for key,row in selections.items():
            assert all(row[col] == value for col,value in data["picks"][key].items())
            assert len(witness[key]) == data["steps"]
            assert sha256(witness[key].tobytes()).hexdigest() == row["actions_sha256"]
            bounds = data["arithmetic"][key]
            lo,hi = D(bounds["lower"]), D(bounds["upper"])
            assert lo <= row["RF_max"] <= hi
            state = "within" if hi <= data["budget"] else "over" if lo > data["budget"] else "unresolved"
            assert bounds["state"] == state
    print(f"Verified E464: {data['distinct_within']}/{data['distinct_matched']} distinct under budget, {decision}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    verify(parser.parse_args().results)
