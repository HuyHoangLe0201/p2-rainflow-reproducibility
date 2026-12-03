"""Audit the screening, matched decisions, DC energy and stored actions."""

from argparse import ArgumentParser
from decimal import Decimal as D
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_madrid as experiment


def service_match(row, ref):
    for phase in ("regeneration", "idle"):
        a, b = row["service"][phase], ref["service"][phase]
        if a["steps"] != b["steps"] or a["rms_A"] > min(D("92.4"), D("1.005") * b["rms_A"] + D(".05")):
            return False
        if phase == "regeneration" and (a["work_J"] >= 0 or
                abs(a["work_J"] - b["work_J"]) > D(".005") * abs(b["work_J"])):
            return False
    return True


def verify_pool(rows, ref, data, expected):
    def order(r):
        return (r["rms_A"], r["peak_bound_C"], r["policy"])

    matched = [r for r in rows if service_match(r, ref)]
    within = [r for r in matched if r["RF_max"] <= data["budget"]]
    assert len(matched) == expected["matched"] and len(within) == expected["within_budget"]
    assert len({r["actions_sha256"] for r in matched}) == expected["distinct_matched"]
    assert len({r["actions_sha256"] for r in within}) == expected["distinct_within"]
    thermal = min(matched, key=order)
    hard = min(within, key=order, default=None)
    soft = min(matched, key=lambda r: (r["rms_A"]**2/data["soft_MSE_reference_A2"] +
               data["penalty_weight"]*r["RF_max"]/data["soft_RF_reference"], *order(r)))
    for name, row in (("thermal", thermal), ("soft", soft), ("hard", hard)):
        if row is None:
            assert expected[name] is None
        else:
            assert expected[name]["actions_sha256"] == row["actions_sha256"]
    decision = "refuse" if hard is None else (
        "retain" if hard["actions_sha256"] == thermal["actions_sha256"] else "change")
    assert decision == expected["decision"]
    assert min(r["RF_max"] for r in matched) == expected["minimum_matched_RF"]


def verify(archive, source, results, enclosure):
    spec = json.loads((source/"madrid_protocol.json").read_bytes(), parse_float=D)
    report = json.loads((results/"result.json").read_bytes(), parse_float=D)
    reported = report["parameters"]
    assert report["steps"] == 275_000 and report["dt_s"] == D(".0002")
    assert report["recorded_braking_s"] == spec["duration_s"] == 50
    assert report["boundaries_s"] == spec["boundaries_and_lost_updates_s"] == [10, 30]
    assert sha256((source/"madrid_protocol.json").read_bytes()).hexdigest() == report["protocol_sha256"]
    assert sha256((source/"madrid-fig6-trace.csv").read_bytes()).hexdigest() == report["trace_sha256"]
    assert reported["budget"] == spec["budget"] == D("4.018221482789021")
    assert len(report["catalogue"]) == report["attempted"] == 21
    ready = [r for r in report["catalogue"] if r["completed"]]
    original = [r for r in ready if r["name"][0] == "original"]
    ref = min((r for r in original if r["service"]["regeneration"]["work_J"] < 0),
              key=lambda r:(r["rms_A"], r["peak_bound_C"], r["policy"]))
    assert ref["name"] == report["fixed_reference"]
    assert len(ready) == report["screened"]
    for r in ready:
        assert r["terminal"]["pass_terminal"] and r["service_matched"] == service_match(r, ref)
        assert r["budget_pass"] == (r["RF_max"] <= reported["budget"])
        assert len(r["RF_per_device"]) == 30 and max(r["RF_per_device"]) == r["RF_max"]

    verify_pool(original, ref, reported, report["original"])
    verify_pool(ready, ref, reported, report["pooled"])
    with np.load(results/"witness_actions.npz", allow_pickle=False) as traces:
        thermal, hard = report["pooled"]["thermal"], report["pooled"]["hard"]
        assert sha256(traces["thermal"].tobytes()).hexdigest() == thermal["actions_sha256"]
        dropout = report["dropout"]
        if hard is None:
            assert dropout["status"] == "blocked_at_initialisation" and not dropout["executed_steps"]
            assert set(traces.files) == {"thermal"}
        else:
            actions = traces["executed"]
            assert sha256(actions.tobytes()).hexdigest() == hard["actions_sha256"]
            assert dropout["status"] == "completed" and dropout["executed_steps"] == len(actions)
            assert dropout["replay"]["RF_per_device"] == hard["RF_per_device"]
            for tag in ("budget_pass", "service_pass", "terminal_pass"):
                assert dropout["replay"][tag]
            missing = [e for e in dropout["events"] if e["reason"] == "planner_unavailable"]
            assert [e["step"] for e in missing] == [50_000,150_000]
            assert all(e["backup_before"] == e["backup_after"] ==
                       sha256(actions.astype("<i8").tobytes()).hexdigest() for e in missing)
            if report["pooled"]["decision"] == "change":
                assert dropout["events"][0]["reason"] == "certificate_failed"
        if enclosure:
            exact_witnesses(archive, source, report, traces, enclosure)
    print("Verified Madrid decision:", report["pooled"]["decision"], dropout["status"])


def exact_witnesses(archive, source, report, traces, output):
    experiment.initialize(archive, source)
    native,b,duration,prior,_,_,_ = experiment.CONTEXT
    _,_,_,profile,phases,tables,_,_,meta = native.active
    assert report["profile_sha256"] == meta["profile_sha256"]
    assert report["model_sha256"] == meta["model_sha256"]
    from rf_enclosure import enclose, decimal_bound

    def check(trace):
        n,failed,_,_,_,snap,_,temps = b.verify_replay(profile,phases,trace,*tables,record_rf=True)
        assert n==len(trace) and not failed and duration.terminal_check(snap,*tables[:2])["pass_terminal"]
        charges = b.FACTOR * duration.cooldown_damage(snap)
        intervals,_ = enclose(temps)
        assert all(lo <= Fraction(float(value)) <= hi for value,(lo,hi) in zip(charges,intervals))
        lo,hi=max(pair[0] for pair in intervals),max(pair[1] for pair in intervals)
        budget=Fraction(report["parameters"]["budget"])
        return dict(lower=decimal_bound(lo,False),upper=decimal_bound(hi,True),
                    state="within" if hi <= budget else "over" if lo > budget else "unresolved")

    cache={}
    figures={}
    for label in traces.files:
        trace=traces[label]
        digest=b.array_digest(trace)
        if digest not in cache:
            cache[digest] = check(trace), experiment.port_energy(trace)
        counts,dc=cache[digest]
        reference=report["dc_checks"][label]
        np.testing.assert_allclose(dc["reconstructed_energy_kWh"],
                                   float(reference["reconstructed_energy_kWh"]), rtol=1e-11)
        figures[label]=dict(arithmetic=counts, dc=dc)
        print(label,counts,dc["reconstructed_energy_kWh"])
    prior.save_json(output,figures)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("--enclosure",type=Path)
    args=parser.parse_args()
    verify(args.archive.resolve(), args.source.resolve(), args.results.resolve(), args.enclosure)
