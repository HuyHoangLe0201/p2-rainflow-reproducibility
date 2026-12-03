"""Check the EMU current replay from archived scores and action witnesses."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes(),parse_float=D)


def verify(development, results):
    source = Path(__file__).resolve().parent
    protocol = source/"protocol.json"
    spec = read(protocol)
    data = read(results/"result.json")
    lock = read(source/"budget-lock.json")
    assert sha256(protocol.read_bytes()).hexdigest() == data["protocol_sha256"] == lock["protocol_sha256"]
    assert sha256(development.read_bytes()).hexdigest() == spec["development_sha256"] == lock["development_sha256"]
    dev = read(development)
    minimum, baseline = (dev["picks"][k]["RF_max"] for k in ("minimum","thermal"))
    assert minimum == min(r["RF_max"] for r in dev["catalogue"] if r["service_matched"])
    assert (minimum,baseline) == (lock["development_minimum"],lock["development_thermal"])
    assert abs((minimum+baseline)/2-lock["budget"]) < D("1e-14") and lock["budget"] == data["budget"]
    assert data["development_budget"] == lock
    csv = source/"yu-fig3e-current.csv"
    assert sha256(csv.read_bytes()).hexdigest() == spec["trace_sha256"] == data["trace_sha256"]
    t,i7,i2 = np.loadtxt(csv,skiprows=1,delimiter=",").T
    assert [t[0],t[-1]] == data["source_window_s"] and data["steps"] == 615000
    active = i7 > float(spec["red_check_threshold_A"])
    usable = active & np.isfinite(i2)
    relative = np.linalg.norm(i7[usable]-i2[usable])/np.linalg.norm(i2[usable])
    assert (active.sum(),usable.sum()) == (data["active_samples"],data["paired_samples"])
    assert usable.sum()/active.sum() >= float(spec["red_check_coverage_min"])
    assert relative <= float(spec["red_check_error_max"])
    np.testing.assert_allclose(relative,float(data["envelope_comparison_rms_relative"]),rtol=1e-12)

    catalogue = data["catalogue"]
    assert [r["policy"] for r in catalogue] == [[0,j,k] for j,k in product(range(6),repeat=2)]
    assert len(catalogue) == data["attempted"] == 36

    def key(r):
        return r["rms_A"],r["peak_bound_C"],r["policy"]

    ready = [r for r in catalogue if r["completed"]]
    assert len(ready) == data["screened"]
    rest_ok = [r for r in ready if r["rest_peak_A"] <= spec["rest_max_sampled_phase_abs_current_A"] and r["braking_work_J"]<0]
    thermal = min(rest_ok,key=key)
    rel = spec["braking_relative"]
    limit = min(spec["braking_rms_cap_A"],(1+rel)*thermal["braking_rms_A"]+spec["braking_rms_offset_A"])
    work = thermal["braking_work_J"]
    matched = [r for r in rest_ok if r["braking_rms_A"] <= limit and abs(r["braking_work_J"]-work) <= rel*abs(work)]
    within = [r for r in matched if r["RF_max"] <= data["budget"]]
    for r in ready:
        assert r["terminal"]["pass_terminal"] and len(r["RF_per_device"]) == 30
        assert max(r["RF_per_device"]) == r["RF_max"]
        assert r["service_matched"] == (r in matched)
        assert r["budget_pass"] == (r["RF_max"] <= data["budget"])
    for name,subset in (("matched",matched),("within",within)):
        assert len(subset) == data[name]
        assert len({r["actions_sha256"] for r in subset}) == data[f"distinct_{name}"]
    hard = min(within,key=key,default=None)
    soft = min(matched,key=lambda r:(r["rms_A"]**2/D("958.01509303036") + r["RF_max"]/D("6.908540936915"), *key(r)))
    lowest = min(matched,key=lambda r:(r["RF_max"],r["rms_A"],r["policy"]))
    decision = "refuse" if hard is None else "retain" if hard["actions_sha256"] == thermal["actions_sha256"] else "change"
    assert decision == data["decision"]
    witnesses = {k:r for k,r in (("hard",hard),("thermal",thermal),("soft",soft),("minimum",lowest)) if r is not None}
    assert witnesses.keys() == data["picks"].keys()
    with np.load(results/"witness_actions.npz",allow_pickle=False) as actions:
        assert len({sha256(actions[k][:200000].tobytes()).hexdigest() for k in witnesses}) == 1
        for k,r in witnesses.items():
            assert all(r[field] == val for field,val in data["picks"][k].items())
            assert len(actions[k]) == data["steps"] and sha256(actions[k].tobytes()).hexdigest() == r["actions_sha256"]
            enclosure = data["arithmetic"][k]
            lo,hi = D(enclosure["lower"]),D(enclosure["upper"])
            assert lo <= r["RF_max"] <= hi
            state = "within" if hi <= data["budget"] else "over" if lo > data["budget"] else "unresolved"
            assert state == enclosure["state"]
    print(f"Verified EMU envelope and selection: {data['distinct_within']}/{data['distinct_matched']} distinct within, {decision}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("development",type=Path)
    parser.add_argument("results",type=Path)
    args = parser.parse_args()
    verify(args.development,args.results)
