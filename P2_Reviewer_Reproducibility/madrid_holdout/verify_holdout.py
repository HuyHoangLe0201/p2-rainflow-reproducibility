"""Independently check the archived selection and replacement record."""

from argparse import ArgumentParser
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes(), parse_float=D)


def tracking_key(row):
    return row["rms_A"], row["peak_bound_C"], row["policy"]


def digest(actions):
    return sha256(actions.tobytes()).hexdigest()


def verify(results):
    protocol_file = SOURCE / "protocol.json"
    spec = read(protocol_file)
    report = read(results / "result.json")
    assert sha256(protocol_file.read_bytes()).hexdigest() == report["protocol_sha256"]
    assert sha256((SOURCE / "madrid-fig7-trace.csv").read_bytes()).hexdigest() == spec["trace_sha256"]
    assert spec["budget"] == report["parameters"]["budget"] == D("4.018221482789021")
    assert report["steps"] == 275000 and report["dt_s"] == D("0.0002")

    catalogue = report["catalogue"]
    assert [row["policy"] for row in catalogue] == [[0,a,b] for a,b in product(range(6),repeat=2)]
    assert report["attempted"] == len(catalogue)
    complete = [row for row in catalogue if row["completed"]]
    assert report["completed"] == len(complete)
    dry = [row for row in complete if row["rest_peak_A"] <= spec["rest_max_sampled_phase_abs_current_A"]]
    reference = min((row for row in dry if row["braking_work_J"] < 0), key=tracking_key)
    anchor_work = reference["braking_work_J"]
    rel = spec["braking_relative"]
    current_cap = min(spec["braking_rms_cap_A"],
                      (1+rel)*reference["braking_rms_A"]+spec["braking_rms_offset_A"])
    matched, within = [], []
    for row in complete:
        work = row["braking_work_J"]
        rest_pass = row["rest_peak_A"] <= spec["rest_max_sampled_phase_abs_current_A"]
        match = rest_pass and work < 0 and row["braking_rms_A"] <= current_cap and abs(work-anchor_work) <= rel*abs(anchor_work)
        assert row["rest_pass"] == rest_pass and row["service_matched"] == match
        assert row["terminal"]["pass_terminal"]
        assert len(row["RF_per_device"]) == 30 and max(row["RF_per_device"]) == row["RF_max"]
        assert row["budget_pass"] == (row["RF_max"] <= spec["budget"])
        if match:
            matched.append(row)
            if row["budget_pass"]:
                within.append(row)

    for key, subset in (("matched", matched), ("within", within)):
        assert report[key] == len(subset)
        assert report[f"distinct_{key}"] == len({r["actions_sha256"] for r in subset})
    thermal, hard = reference, min(within, key=tracking_key, default=None)
    soft = min(matched,key=lambda r:(r["rms_A"]**2 / report["parameters"]["soft_MSE_reference_A2"]
                                      + r["RF_max"] / report["parameters"]["soft_RF_reference"], *tracking_key(r)))
    assert report["minimum_matched_RF"] == min(r["RF_max"] for r in matched)
    for selected, key in ((thermal,"thermal"), (soft,"soft"), (hard,"hard")):
        if selected is None:
            assert report[key] is None
        else:
            assert all(selected[k] == v for k,v in report[key].items())
    decision = "refuse" if hard is None else "retain" if hard["actions_sha256"] == thermal["actions_sha256"] else "change"
    assert report["decision"] == decision

    drop = report["dropout"]
    with np.load(results/"witness_actions.npz", allow_pickle=False) as actions:
        baseline = actions["thermal"]
        assert digest(baseline) == thermal["actions_sha256"]
        assert len(baseline) == report["steps"]
        if drop["status"] == "completed":
            initial, executed = actions["initial"], actions["executed"]
            original = next(r for r in within if r["policy"] == drop["initial_policy"])
            assert digest(initial) == original["actions_sha256"]
            assert digest(executed) == hard["actions_sha256"] == drop["executed_actions_sha256"]
            assert len(executed) == drop["executed_steps"] == report["steps"]
            commit, lost = (int(spec[k] / report["dt_s"]) for k in ("commit_s", "missing_s"))
            differences = np.flatnonzero(initial != executed)
            assert commit <= differences[0] < lost and differences[0] == drop["first_different_step"]
            assert np.count_nonzero(differences < lost) == drop["differences_before_loss"]
            old, new = digest(initial.astype("<i8")), digest(executed.astype("<i8"))
            accepted, missing = drop["events"][-2:]
            assert accepted == dict(step=commit, accepted=True, reason="certificate_committed",
                                    backup_before=old, backup_after=new)
            assert missing == dict(step=lost, accepted=False, reason="planner_unavailable",
                                   backup_before=new, backup_after=new)
            if decision == "change":
                declined = drop["events"][0]
                assert declined["reason"] == "certificate_failed" and declined["step"] == commit
                assert declined["backup_before"] == declined["backup_after"] == old
            assert all(D(report["arithmetic"][key]["upper"]) < spec["budget"] for key in ("initial", "executed"))
        elif hard is None:
            assert drop["status"] == "no_admissible_plan" and actions.files == ["thermal"]
        else:
            assert drop["status"] == "no_distinct_continuation_before_loss"
            assert digest(actions["hard"]) == hard["actions_sha256"]
    print(f"Verified {report['attempted']} settings, {report['distinct_matched']} distinct service matches, "
          f"gate={decision}, replacement and loss={drop['status']}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
