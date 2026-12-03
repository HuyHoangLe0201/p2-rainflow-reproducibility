"""Audit development-budget provenance, catalogue selection and replayed witnesses."""

from argparse import ArgumentParser
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_transfer as experiment


def verify(archive, source, protocol, development, holdout, enclosure):
    sys.path.insert(0, str(archive))
    from verify_native import rms_key, service_match, valid_signs, verify_comparison

    lock = experiment.load_budget(development / "budget_lock.json", development / "result.json")
    spec = json.loads(protocol.read_bytes(), parse_float=Decimal)
    assert experiment.fingerprint(protocol.read_bytes()) == lock["protocol_sha256"]
    assert experiment.fingerprint((development / "result.json").read_bytes()) == lock["development_sha256"]
    for window, directory in (("development", development), ("holdout", holdout)):
        report = json.loads((directory / "result.json").read_bytes(), parse_float=Decimal)
        assert report["protocol_sha256"] == lock["protocol_sha256"]
        assert report["source_s"] == spec["intervals_s"][window] and report["steps"] == 1_240_000
        assert report["source_time_preserved"] and report["step_s"] == Decimal(".0002")
        assert sum(p["steps"] for p in report["phases"].values()) == report["steps"]
        assert report["frozen_parameters"]["budget"] == Decimal(str(lock["budget"]))
        catalogue = report["catalogue"]
        assert report["attempted"] == len(catalogue) == 21
        labels = [(r["name"][0], tuple(r["name"][1]) if r["name"][0] == "original" else r["name"][1])
                  for r in catalogue]
        assert labels == experiment.catalogue_tasks(spec["peng"])
        screened = [r for r in catalogue if r["completed"]]
        originals = [r for r in screened if r["name"][0] == "original"]
        assert len(screened) == report["screened"]
        ref = min(filter(valid_signs, originals), key=rms_key)
        assert ref["name"] == report["fixed_reference"]
        for r in screened:
            assert r["terminal"]["pass_terminal"]
            assert len(r["RF_per_device"]) == 30 and max(r["RF_per_device"]) == r["RF_max"]
            assert r["service_matched"] == service_match(r, ref)
            assert r["budget_pass"] == (r["RF_max"] <= report["frozen_parameters"]["budget"])
        verify_comparison(originals, ref, report["original"], report["frozen_parameters"])
        verify_comparison(screened, ref, report["pooled"], report["frozen_parameters"])
        if window == "development":
            assert report["pooled"]["minimum_matched_RF"] == Decimal(str(lock["D_min"]))
            assert report["pooled"]["thermal"]["RF_max"] == Decimal(str(lock["D_thermal"]))
        else:
            assert report["development_budget"]["development_sha256"] == lock["development_sha256"]
        print(f"{window}: {report['pooled']['decision']} at B={lock['budget']}", flush=True)

    dropout = report["dropout"]
    with np.load(holdout / "witness_actions.npz", allow_pickle=False) as actions:
        thermal = report["pooled"]["thermal"]
        hard = report["pooled"]["hard"]
        assert experiment.fingerprint(actions["thermal"].tobytes()) == thermal["actions_sha256"]
        if hard is None:
            assert report["pooled"]["decision"] == "refuse"
            assert dropout["status"] == "blocked_at_initialisation" and dropout["executed_steps"] == 0
            assert set(actions.files) == {"thermal"}
        else:
            trace = actions["executed"]
            assert dropout["status"] == "completed" and dropout["executed_steps"] == report["steps"]
            assert experiment.fingerprint(trace.tobytes()) == hard["actions_sha256"]
            assert dropout["replay"]["actions_sha256"] == hard["actions_sha256"]
            assert dropout["replay"]["RF_per_device"] == hard["RF_per_device"]
            for step, event in zip(spec["dropout_s"], dropout["events"][-2:]):
                assert event["step"] == int(step / report["step_s"])
                assert event["reason"] == "planner_unavailable" and not event["accepted"]
                assert event["backup_before"] == event["backup_after"] == experiment.fingerprint(
                    trace.astype("<i8").tobytes())
            if report["pooled"]["decision"] == "change":
                assert dropout["events"][0]["reason"] == "certificate_failed"

        if enclosure:
            bound_witnesses(archive, source, protocol, report, actions, enclosure)


def bound_witnesses(archive, source, protocol, report, actions, output):
    experiment.setup(archive, source, protocol, "holdout")
    native, b, locked, _ = experiment.CONTEXT
    duration = locked.context[2]
    _, _, _, profile, phases, tables, _, _, metadata = native.active
    assert metadata["profile_sha256"] == report["profile_sha256"]
    assert metadata["model_sha256"] == report["model_sha256"]
    from rf_enclosure import decimal_bound, enclose

    traces = {label: actions[label] for label in actions.files}
    minimum = min((r for r in report["catalogue"] if r["completed"] and r["service_matched"]),
                  key=lambda r: r["RF_max"])
    if not any(experiment.fingerprint(trace.tobytes()) == minimum["actions_sha256"]
               for trace in traces.values()):
        family, key = minimum["name"]
        plan = experiment.generate((family, tuple(key) if family == "original" else key))
        assert not isinstance(plan, dict)
        assert experiment.fingerprint(plan.actions.tobytes()) == minimum["actions_sha256"]
        np.testing.assert_array_equal(plan.damage, [float(v) for v in minimum["RF_per_device"]])
        traces["minimum_matched"] = plan.actions

    bounds = {}
    budget = Fraction(report["frozen_parameters"]["budget"])
    for label, trace in traces.items():
        n, mask, _, _, _, snapshot, _, temps = b.verify_replay(profile, phases, trace, *tables, record_rf=True)
        assert n == report["steps"] and not mask
        assert duration.terminal_check(snapshot, *tables[:2])["pass_terminal"]
        charges = b.FACTOR * duration.cooldown_damage(snapshot)
        intervals, _ = enclose(temps)
        del temps
        assert all(lo <= Fraction(float(charge)) <= hi for charge, (lo, hi) in zip(charges, intervals))
        lower = max(value[0] for value in intervals)
        upper = max(value[1] for value in intervals)
        status = "within" if upper <= budget else "over" if lower > budget else "unresolved"
        bounds[label] = dict(lower=decimal_bound(lower, upward=False),
                             upper=decimal_bound(upper, upward=True), status=status,
                             RF_per_device=[[decimal_bound(lo, upward=False), decimal_bound(hi, upward=True)]
                                            for lo, hi in intervals])
    experiment.save_json(output, bounds)
    print("Recorded-temperature enclosures:", {label: data["status"] for label, data in bounds.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("--enclosure", type=Path)
    args = parser.parse_args()
    verify(args.archive.resolve(), args.source.resolve(), args.protocol.resolve(),
           args.development.resolve(), args.holdout.resolve(), args.enclosure)
