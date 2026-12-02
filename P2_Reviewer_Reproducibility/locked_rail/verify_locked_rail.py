"""Independently audit selection and retained-schedule evidence from the saved trial."""

from argparse import ArgumentParser
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


def verify(archive, protocol_file, trial):
    sys.path.insert(0, str(archive))
    from verify_native import service_match, valid_signs, rms_key, verify_comparison

    protocol_bytes = protocol_file.read_bytes()
    protocol = json.loads(protocol_bytes, parse_float=Decimal)
    row = json.loads((trial / "locked_rail_result.json").read_bytes(), parse_float=Decimal)
    assert sha256(protocol_bytes).hexdigest() == row["protocol_sha256"]
    assert row["source_s"] == protocol["source_s"] == [882, 1130]
    assert row["duration_s"] == 248 and row["steps"] == 1_240_000
    assert row["compression"] == 1 and row["step_s"] == Decimal(".0002")
    assert sum(row["phase_steps"].values()) == row["steps"]
    source, = (archive / "P2_PublicRail_FCH2Rail_20261122").glob("*simulated_trajectory.csv")
    assert sha256(source.read_bytes()).hexdigest() == row["source_sha256"]

    freeze = row["frozen_parameters"]
    assert freeze["budget"] == protocol["budget_per_device"] == 40
    assert freeze["penalty_weight"] == protocol["soft_penalty_weight"]
    assert [freeze["soft_MSE_reference_A2"], freeze["soft_RF_reference"]] == protocol["soft_normalisers"]
    catalogue = row["catalogue"]
    assert len(catalogue) == row["attempted"] == 30
    assert {tuple(r["name"][1]) for r in catalogue if r["name"][0] == "original"} == set(
        product(range(3), repeat=3))
    assert {r["name"][1] for r in catalogue if r["name"][0] == "Peng"} == set(protocol["Peng"])
    screened = [record for record in catalogue if record["completed"]]
    original = [record for record in screened if record["name"][0] == "original"]
    assert len(screened) == row["screened"]
    reference = min(filter(valid_signs, original), key=rms_key)
    assert reference["name"] == row["fixed_service_reference"]
    for record in screened:
        assert record["terminal"]["pass_terminal"]
        assert len(record["RF_per_device"]) == 30
        assert max(record["RF_per_device"]) == record["RF_max"]
        assert record["budget_pass"] == (record["RF_max"] <= freeze["budget"])
        assert record["service_matched"] == service_match(record, reference)
        assert all(record["service"][p]["steps"] == v for p, v in row["phase_steps"].items())
    verify_comparison(original, reference, row["original"], freeze)
    verify_comparison(screened, reference, row["pooled"], freeze)

    dropout = row["dropout"]
    hard = row["pooled"]["hard"]
    thermal = row["pooled"]["thermal"]
    thermal_replay = row["thermal_replay"]
    assert thermal_replay["actions_sha256"] == thermal["actions_sha256"]
    assert thermal_replay["RF_per_device"] == thermal["RF_per_device"]
    assert thermal_replay["steps"] == row["steps"]
    with np.load(trial / "witness_actions.npz", allow_pickle=False) as traces:
        assert traces["thermal"].size == row["steps"] and traces["thermal"].dtype == np.uint8
        assert sha256(traces["thermal"].tobytes()).hexdigest() == thermal["actions_sha256"]
        if hard is None:
            assert dropout["status"] == "blocked_at_initialisation"
            assert dropout["executed_steps"] == 0 and set(traces.files) == {"thermal"}
        else:
            assert dropout["status"] == "completed" and dropout["executed_steps"] == row["steps"]
            executed = traces["executed"]
            assert executed.shape == traces["thermal"].shape and executed.dtype == np.uint8
            assert sha256(executed.tobytes()).hexdigest() == hard["actions_sha256"]
            assert dropout["replay"]["actions_sha256"] == hard["actions_sha256"]
            assert dropout["replay"]["RF_per_device"] == hard["RF_per_device"]
            assert all(dropout["replay"][key] for key in ("thermal_and_electrical_pass",
                                                         "terminal_pass", "service_pass", "budget_pass"))
            manager_hash = sha256(executed.astype("<i8").tobytes()).hexdigest()
            events = dropout["events"]
            assert [event["step"] for event in events if event["reason"] == "planner_unavailable"] == [
                int(t / row["step_s"]) for t in protocol["dropout_s"]]
            assert all(not event["accepted"] and event["backup_before"] == event["backup_after"] ==
                       manager_hash for event in events)
            if row["pooled"]["decision"] == "change":
                assert not thermal["budget_pass"] and events[0]["reason"] == "certificate_failed"

    for witness in [thermal_replay] + ([dropout["replay"]] if hard else []):
        assert witness["independent_RF_abs_error"] < Decimal("1e-9")
        assert witness["terminal_pass"] and witness["service_pass"]
        for item in witness["ledger"]:
            assert len(item["settled"]) == len(item["remaining"]) == 30
            for charge, settled, remaining in zip(witness["RF_per_device"], item["settled"],
                                                  item["remaining"]):
                assert settled >= 0 and remaining >= -Decimal("1e-12")
                assert abs(charge - settled - remaining) < Decimal("1e-11")
    print("Locked rail trial PASS:", row["pooled"]["decision"], dropout["status"])


def enclose_witnesses(archive, protocol_file, trial, output):
    from fractions import Fraction

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_locked_rail import initialize
    import run_locked_rail

    initialize(archive, protocol_file)
    from rf_enclosure import decimal_bound, enclose

    native, b, duration, _, _, protocol = run_locked_rail.context
    _, _, _, profile, phases, tables, _, _, metadata = native.active
    row = json.loads((trial / "locked_rail_result.json").read_bytes())
    assert metadata["profile_sha256"] == row["profile_sha256"]
    assert metadata["model_sha256"] == row["model_sha256"]
    reports = {}
    with np.load(trial / "witness_actions.npz", allow_pickle=False) as traces:
        for key in traces.files:
            actions = traces[key]
            n, failure, _, _, _, snap, _, temperatures = b.verify_replay(
                profile, phases, actions, *tables, record_rf=True)
            assert n == len(profile) and not failure
            assert duration.terminal_check(snap, *tables[:2])["pass_terminal"]
            damage = b.FACTOR * duration.cooldown_damage(snap)
            values, _ = enclose(temperatures)
            del temperatures
            assert all(lo <= Fraction(float(value)) <= hi
                       for value, (lo, hi) in zip(damage, values))
            lo = max(pair[0] for pair in values)
            hi = max(pair[1] for pair in values)
            budget = Fraction(protocol["budget_per_device"])
            if max(damage) <= budget:
                assert hi <= budget
            else:
                assert lo > budget
            reports[key] = dict(actions_sha256=b.array_digest(actions),
                                lower=decimal_bound(lo, upward=False),
                                upper=decimal_bound(hi, upward=True),
                                all_lower=[decimal_bound(value[0], upward=False) for value in values],
                                all_upper=[decimal_bound(value[1], upward=True) for value in values])
    output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Recorded-sample RF enclosures PASS:", ", ".join(reports))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--enclose", type=Path, help="Write the recorded-sample bounds to this JSON file")
    args = parser.parse_args()
    archive, protocol, trial = args.archive.resolve(), args.protocol.resolve(), args.trial.resolve()
    verify(archive, protocol, trial)
    if args.enclose:
        enclose_witnesses(archive, protocol, trial, args.enclose.resolve())
