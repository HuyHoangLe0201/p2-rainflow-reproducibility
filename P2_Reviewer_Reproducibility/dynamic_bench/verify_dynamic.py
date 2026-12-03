"""Audit the locked data, independent selection, and action witnesses."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


def verify(archive, trace, folder):
    protocol_path = Path(__file__).resolve().parent/"dynamic_protocol.json"
    protocol = json.loads(protocol_path.read_bytes(),parse_float=D)
    final = json.loads((folder/"result.json").read_bytes(),parse_float=D)
    assert final["protocol_sha256"] == sha256(protocol_path.read_bytes()).hexdigest()
    lock = archive/"phase_current/replay/budget-lock.json"
    assert sha256(lock.read_bytes()).hexdigest() == protocol["budget_lock_sha256"]
    assert sha256(trace.read_bytes()).hexdigest() == protocol["trace_sha256"]
    assert protocol["budget"] == final["budget"] == json.loads(lock.read_bytes(),parse_float=D)["budget"]
    catalogue = final["catalogue"]
    assert [row["policy"] for row in catalogue] == [[0,j,k] for j,k in product(range(6),repeat=2)]
    assert final["steps"]*final["dt_s"] == protocol["end_s"]
    assert len(catalogue) == final["attempted"] == 36
    completed = [r for r in catalogue if r["completed"]]
    assert len(completed) == final["completed"]
    for row in completed:
        assert row["terminal"]["pass_terminal"]
        assert len(row["RF_devices"]) == 30 and max(row["RF_devices"]) == row["RF_max"]
    screened = [r for r in completed if r["rest_peak_A"] <= protocol["rest_abs_current_A"]
                and r["phase_work_J"][0]>0>r["phase_work_J"][1]]

    def track(row):
        return row["mission_RMS_A"],row["peak_C"],row["policy"]

    def unique(rows):
        return len({row["actions_sha256"] for row in rows})

    reference = min(screened,key=track,default=None)
    assert reference is None if final["reference"] is None else all(
        reference[key] == value for key,value in final["reference"].items())
    rel = protocol["relative_service_tolerance"]
    assert rel == D(".005") and protocol["rms_additive_A"] == 0

    def match(row):
        caps = [min(protocol["rms_absolute_cap_A"],(1+rel)*x) for x in reference["phase_RMS_A"]]
        return all(actual<=cap for actual,cap in zip(row["phase_RMS_A"],caps,strict=True)) and all(
            abs(actual-target)<=rel*abs(target) for actual,target in
            zip(row["phase_work_J"],reference["phase_work_J"],strict=True))

    matched = [r for r in screened if match(r)]
    admissible = [r for r in matched if r["RF_max"]<=final["budget"]]
    assert len(matched) == final["matched"] and unique(matched) == final["distinct_matched"]
    assert len(admissible) == final["within_budget"] and unique(admissible) == final["distinct_within_budget"]
    assert all(row["service_matched"] == (row in matched) for row in catalogue)
    dropout = final["dropout"]
    if not matched:
        assert final["decision"] == "refuse" and dropout["executed_steps"] == 0 and not final["picks"]
        print("Verified empty service-matched catalogue and no executed action.")
        return

    thermal = min(matched,key=track)
    soft = min(matched,key=lambda p:(p["mission_RMS_A"]**2/protocol["soft_mse_reference_A2"]
               +protocol["soft_weight"]*p["RF_max"]/protocol["soft_rf_reference"],*track(p)))
    minimum = min(matched,key=lambda p:(p["RF_max"],p["mission_RMS_A"],p["policy"]))
    hard = min(admissible,key=track,default=None)
    selections = dict(thermal=thermal,soft=soft,minimum=minimum)
    if hard is not None:
        selections["hard"] = hard
    decision = ("retain" if hard["actions_sha256"]==thermal["actions_sha256"] else "change") if hard else "refuse"
    assert final["decision"]==decision and final["picks"].keys()==selections.keys()

    with np.load(folder/"actions.npz",allow_pickle=False) as witness:
        commit,missing = (int(protocol[label]/final["dt_s"]) for label in ("commit_s","missing_s"))
        prefix_digests = set()
        for name,row in selections.items():
            for key,value in final["picks"][name].items():
                assert value==row[key]
            actions = witness[name]
            assert actions.shape == (final["steps"],)
            assert sha256(actions.tobytes()).hexdigest() == row["actions_sha256"]
            prefix_digests.add(sha256(actions[:commit].tobytes()).hexdigest())
            interval = final["arithmetic"][name]
            low,high = D(interval["lower"]),D(interval["upper"])
            assert low<=row["RF_max"]<=high
            state = "within" if high<=final["budget"] else "over" if low>final["budget"] else "unresolved"
            assert interval["state"] == state
        assert len(prefix_digests)==final["distinct_first_prefixes"]==1
        if hard is None:
            assert dropout["status"]=="refused_initialization" and dropout["executed_steps"]==0
            assert final["arithmetic"]["minimum"]["state"]=="over"
        else:
            assert final["arithmetic"]["hard"]["state"]=="within"
            if decision=="change":
                assert final["arithmetic"]["thermal"]["state"]=="over"
            assert dropout["status"]=="completed" and dropout["executed_steps"]==final["steps"]
            assert dropout["executed_summary"]==final["picks"]["hard"]
            np.testing.assert_array_equal(witness["hard"],witness["executed"])
            assert dropout["executed_sha256"]==hard["actions_sha256"]
            events = [event for event in dropout["events"] if event["reason"]=="planner_unavailable"]
            assert [event["step"] for event in events]==([missing] if dropout["admitted_distinct_update"] else [commit,missing])
            assert all(not event["accepted"] and event["backup_before"]==event["backup_after"] for event in events)
            if dropout["admitted_distinct_update"]:
                np.testing.assert_array_equal(witness["initial"][:commit],witness["executed"][:commit])
                changed = np.flatnonzero(witness["initial"][:missing]!=witness["executed"][:missing])
                assert len(changed)==dropout["differences_before_loss"] and changed[0]>=commit
                assert dropout["initial_arithmetic"]["state"]=="within"

    print(f"Verified {decision}: {unique(admissible)}/{unique(matched)} distinct schedules; {dropout['status']}.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("trace",type=Path)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    verify(args.archive.resolve(),args.trace.resolve(),args.folder.resolve())
