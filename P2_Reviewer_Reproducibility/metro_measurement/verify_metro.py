"""Verify the archived Shanghai catalogue and optionally enclose its measured-duty witnesses."""

from argparse import ArgumentParser
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_metro as experiment


def verify(archive, source, replay, enclosure):
    sys.path.insert(0, str(archive))
    from verify_native import rms_key, service_match, valid_signs, verify_comparison

    row = json.loads((replay / "result.json").read_bytes(), parse_float=Decimal)
    spec = json.loads((source / "metro_protocol.json").read_bytes(), parse_float=Decimal)
    budget = row["parameters"]["budget"]
    assert row["steps"] == 250_000 and row["dt_s"] == Decimal(".0002") and row["duration_s"] == 50
    assert budget == spec["budget"] == row["developed_budget"]["budget"]
    assert row["developed_budget"]["development_sha256"] == spec["development_sha256"]
    assert sha256((source / "metro_protocol.json").read_bytes()).hexdigest() == row["protocol_sha256"]
    assert sha256((source / "metro_trace.csv").read_bytes()).hexdigest() == row["trace_sha256"]
    assert row["attempted"] == len(row["catalogue"]) == 21
    screened = [r for r in row["catalogue"] if r["completed"]]
    original = [r for r in screened if r["name"][0] == "original"]
    assert len(screened) == row["screened"]
    anchor = min(filter(valid_signs, original), key=rms_key)
    assert anchor["name"] == row["fixed_reference"]
    for candidate in screened:
        assert candidate["terminal"]["pass_terminal"]
        assert candidate["service_matched"] == service_match(candidate, anchor)
        assert candidate["RF_max"] == max(candidate["RF_per_device"])
        assert candidate["budget_pass"] == (candidate["RF_max"] <= budget)
    verify_comparison(original, anchor, row["original"], row["parameters"])
    verify_comparison(screened, anchor, row["pooled"], row["parameters"])
    fallback = row["dropout"]
    with np.load(replay / "witness_actions.npz", allow_pickle=False) as actions:
        assert sha256(actions["thermal"].tobytes()).hexdigest() == row["pooled"]["thermal"]["actions_sha256"]
        hard = row["pooled"]["hard"]
        if hard is None:
            assert fallback["status"] == "blocked_at_initialisation" and fallback["executed_steps"] == 0
            assert set(actions.files) == {"thermal"}
        else:
            executed = actions["executed"]
            assert sha256(executed.tobytes()).hexdigest() == hard["actions_sha256"]
            assert fallback["status"] == "completed" and fallback["executed_steps"] == len(executed)
            assert fallback["replay"]["budget_pass"] and fallback["replay"]["terminal_pass"]
            assert fallback["replay"]["service_pass"]
            assert fallback["replay"]["RF_per_device"] == hard["RF_per_device"]
            events = [e for e in fallback["events"] if e["reason"] == "planner_unavailable"]
            assert [e["step"] for e in events] == [
                int(t / row["dt_s"]) for t in spec["boundaries_and_lost_updates_s"]]
            assert all(e["backup_before"] == e["backup_after"] ==
                       sha256(executed.astype("<i8").tobytes()).hexdigest() for e in events)
            if row["pooled"]["decision"] == "change":
                assert fallback["events"][0]["reason"] == "certificate_failed"
        if enclosure is not None:
            enclose(archive, source, row, actions, enclosure)
    print(row["pooled"]["decision"], fallback["status"], "PASS")


def enclose(archive, source, report, actions, output):
    experiment.initialize(archive, source)
    native, b, duration, prior, _, _, _ = experiment.CONTEXT
    _, _, _, profile, phases, tables, _, _, meta = native.active
    assert meta["profile_sha256"] == report["profile_sha256"]
    assert meta["model_sha256"] == report["model_sha256"]
    from rf_enclosure import enclose as exact_bounds, decimal_bound

    traces = {label: actions[label] for label in actions.files}
    minimum = min(filter(lambda r: r["completed"] and r["service_matched"], report["catalogue"]),
                  key=lambda r: r["RF_max"])
    if (report["pooled"]["decision"] == "refuse"
        and sha256(traces["thermal"].tobytes()).hexdigest() != minimum["actions_sha256"]):
        family, key = minimum["name"]
        item = experiment.generate((family, tuple(key) if family == "original" else key))
        assert not isinstance(item, dict)
        assert b.array_digest(item.actions) == minimum["actions_sha256"]
        traces["minimum_matched"] = item.actions
    bounds = {}
    budget = Fraction(report["parameters"]["budget"])
    for key, trace in traces.items():
        n, failed, _, _, _, snap, _, temperatures = b.verify_replay(
            profile, phases, trace, *tables, record_rf=True)
        assert n == len(trace) and not failed and duration.terminal_check(snap, *tables[:2])["pass_terminal"]
        charge = b.FACTOR * duration.cooldown_damage(snap)
        intervals, _ = exact_bounds(temperatures)
        assert all(lo <= Fraction(float(value)) <= hi for value, (lo, hi) in zip(charge, intervals))
        lower, upper = max(lo for lo, _ in intervals), max(hi for _, hi in intervals)
        status = "within" if upper <= budget else "over" if lower > budget else "unresolved"
        bounds[key] = dict(lower=decimal_bound(lower, False), upper=decimal_bound(upper, True),
                           status=status, steps=n)
    prior.save_json(output, bounds)
    for key, value in bounds.items():
        print(key, value)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--enclosure", type=Path)
    args = parser.parse_args()
    verify(args.archive.resolve(), args.source.resolve(), args.replay.resolve(), args.enclosure)
