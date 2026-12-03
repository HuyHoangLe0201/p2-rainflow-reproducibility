"""Independently verify the locked measured-phase comparison."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes(),parse_float=D)


def ordering(record):
    return record["whole_RMS_A"],record["peak_C"],record["policy"]


def check_case(spec,record,folder,budget):
    rows=record["catalogue"]
    assert [r["policy"] for r in rows] == [[0,j,k] for j,k in product(range(6),repeat=2)]
    complete=[r for r in rows if r["completed"]]
    assert len(complete)==record["completed"] and len(rows)==record["attempted"]
    eligible=[r for r in complete if r["rest_max_A"]<=spec["rest_abs_phase_limit_A"] and r["traction_work_J"]>0]
    thermal=min(eligible,key=ordering)
    work=thermal["traction_work_J"]
    rel=spec["service_rel"]
    cap=min(spec["rms_cap_A"],(1+rel)*thermal["traction_RMS_A"]+spec["rms_offset_A"])
    matched=[r for r in eligible if r["traction_RMS_A"]<=cap and abs(r["traction_work_J"]-work)<=rel*abs(work)]
    within=[r for r in matched if budget is not None and r["RF_max"]<=budget]
    for row in complete:
        assert row["terminal"]["pass_terminal"]
        assert len(row["RF_devices"])==30 and max(row["RF_devices"])==row["RF_max"]
        assert bool(row["matched"]) == (row in matched)
        assert row["within_budget"] == (None if budget is None else row["RF_max"]<=budget)
    assert record["matched"]==len(matched)
    assert record["distinct_matched"]==len({r["action_sha256"] for r in matched})
    assert record["within"]==(len(within) if budget is not None else None)
    if budget is not None:
        assert record["distinct_within"]==len({r["action_sha256"] for r in within})
    minimum=min(matched,key=lambda r:(r["RF_max"],r["whole_RMS_A"],r["policy"]))
    soft=min(matched,key=lambda r:(r["whole_RMS_A"]**2/spec["soft_mse_reference_A2"]
                                  +r["RF_max"]/spec["soft_rf_reference"],*ordering(r)))
    picks={"thermal":thermal,"minimum":minimum,"soft":soft}
    if within:
        picks["hard"]=min(within,key=ordering)
    expected=("calibration" if budget is None else "refuse" if "hard" not in picks else
              "retain" if picks["hard"]["action_sha256"]==thermal["action_sha256"] else "change")
    assert record["decision"]==expected and record["budget"]==budget
    with np.load(folder/"witness_actions.npz",allow_pickle=False) as actions:
        assert set(actions.files)==picks.keys()==record["selected"].keys()
        for key,row in picks.items():
            assert all(row[name]==value for name,value in record["selected"][key].items())
            assert len(actions[key])==record["steps"]
            assert sha256(actions[key].tobytes()).hexdigest()==row["action_sha256"]
            if budget is not None:
                enclosure=record["arithmetic"][key]
                low,high=D(enclosure["lower"]),D(enclosure["upper"])
                assert low<=row["RF_max"]<=high
                assert enclosure["state"]==("within" if high<=budget else "over" if low>budget else "unresolved")
    return minimum["RF_max"],thermal["RF_max"]


def verify(root):
    protocol=SOURCE/"protocol.json"
    spec=read(protocol)
    dev_path=root/"development/result.json"
    dev=read(dev_path)
    locked=read(root/"budget-lock.json")
    holdout=read(root/"holdout/result.json")
    assert dev["case"]=="development" and holdout["case"]=="holdout"
    assert sha256(protocol.read_bytes()).hexdigest()==locked["protocol_sha256"]==dev["protocol_sha256"]==holdout["protocol_sha256"]
    assert sha256(dev_path.read_bytes()).hexdigest()==locked["development_sha256"]
    for case,result in (("development",dev),("holdout",holdout)):
        trace=SOURCE/f"{case}-phase-current.csv"
        assert sha256(trace.read_bytes()).hexdigest()==spec[f"{case}_trace_sha256"]
        assert result["steps"]==175000
        for side in ("phase_a_held_rmse_fraction","phase_b_rmse_fraction"):
            assert result["fit"][side]<=spec["max_relative_current_rmse"]
        assert abs(result["fit"]["amplitude_A"]*dev["scale"]-result["crest_A"])<D("0.000001")
    low,high=check_case(spec,dev,root/"development",None)
    assert (low,high)==(locked["minimum"],locked["thermal"])
    assert abs((low+high)/2-locked["budget"])<max(D("1e-20"),abs(locked["budget"])*D("1e-14"))
    assert holdout["budget_lock"]==locked and dev["scale"]==holdout["scale"]
    check_case(spec,holdout,root/"holdout",locked["budget"])
    print(f"Verified phase-current pair: {holdout['distinct_within']}/{holdout['distinct_matched']} distinct within, {holdout['decision']}.")
    rms=holdout["selected"]["thermal"]["traction_RMS_A"]
    strict=[row for row in holdout["catalogue"] if row.get("matched") and row["traction_RMS_A"]<=(1+spec["service_rel"])*rms]
    print(f"Without the RMS additive increment: {sum(row['within_budget'] for row in strict)}/{len(strict)} settings within.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    verify(parser.parse_args().results)
