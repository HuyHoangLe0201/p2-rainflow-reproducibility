"""Recompute the reported source-time selection decisions from the saved catalogue rows."""
from argparse import ArgumentParser
from decimal import Decimal as D
from itertools import product
import json
from pathlib import Path


TOL = D(".005")
PHASES = "traction", "regeneration", "idle"
RAILS = {"native194": ([0, 194], 970_000), "heldout220": ([662, 882], 1_100_000)}


def valid_signs(row):
    return row["service"]["traction"]["work_J"] > 0 > row["service"]["regeneration"]["work_J"]


def rms_key(row):
    return row["rms_A"], row["peak_bound_C"], row["policy"]


def service_match(candidate, reference):
    if not valid_signs(candidate):
        return False
    for key in PHASES:
        trial, ref = candidate["service"][key], reference["service"][key]
        if trial["steps"] != ref["steps"] or trial["rms_A"] > min(D("92.4"), (1+TOL)*ref["rms_A"]+D(".05")):
            return False
        if key != "idle" and abs(trial["work_J"]-ref["work_J"]) > TOL*abs(ref["work_J"]):
            return False
    return True


def verify_comparison(rows, reference, report, frozen):
    budget = frozen["budget"]
    matched = [r for r in rows if service_match(r, reference)]
    within = [r for r in matched if max(r["RF_per_device"]) <= budget]
    thermal = min(matched, key=rms_key)
    soft = min(matched, key=lambda r:(
        r["rms_A"]**2/frozen["soft_MSE_reference_A2"] +
        frozen["penalty_weight"]*r["RF_max"]/frozen["soft_RF_reference"], *rms_key(r)))
    hard = min(within, key=rms_key, default=None)
    decision = "refuse" if hard is None else "retain" if hard["name"] == thermal["name"] else "change"
    assert report["decision"] == decision
    assert (report["matched"], report["within_budget"]) == (len(matched), len(within))
    assert report["minimum_completed_RF"] == min(r["RF_max"] for r in rows)
    assert report["minimum_matched_RF"] == min(r["RF_max"] for r in matched)
    assert report["distinct_matched"] == len({r["actions_sha256"] for r in matched})
    assert report["distinct_within"] == len({r["actions_sha256"] for r in within})
    for name, selection in (("thermal", thermal), ("soft", soft), ("hard", hard)):
        if selection is None:
            assert report[name] is None
        else:
            assert report[name]["actions_sha256"] == selection["actions_sha256"]


def verify(path):
    d = json.loads(path.read_bytes(), parse_float=D)
    seconds, steps = RAILS[d["duty"]]
    assert d["source_seconds"] == seconds and d["samples"] == steps
    assert d["compression"] == 1 and d["step_s"] == D(".0002") and d["relative_tolerance"] == TOL
    assert d["policy_change_s"] == [10, 20]
    assert d["parameters"]["budget"] == D("6.738416227606914")
    assert d["parameters"]["penalty_weight"] == D(1)
    assert set(tuple(r["name"][1]) for r in d["catalog"] if r["name"][0] == "original") == set(
        product(range(3), repeat=3))
    assert {r["name"][1] for r in d["catalog"] if r["name"][0] == "Peng"} == set(d["peng_settings"])
    completed = [r for r in d["catalog"] if r["completed"]]
    original = [r for r in completed if r["name"][0] == "original"]
    assert len(completed) == d["total_completed"] and len(original) == d["original_completed"]
    fixed = min(filter(valid_signs, original), key=rms_key)
    rebased = min(filter(valid_signs, completed), key=rms_key)
    assert fixed["policy"] == d["original_reference_policy"]
    assert rebased["policy"] == d["pooled_reference_policy"]
    for row in completed:
        assert sum(p["steps"] for p in row["service"].values()) == steps
        assert row["terminal"]["pass_terminal"]
        assert len(row["RF_per_device"]) == 30 and max(row["RF_per_device"]) == row["RF_max"]
        assert row["budget_pass"] == (row["RF_max"] <= d["parameters"]["budget"])
        assert row["service_matched"] == service_match(row, fixed)
    verify_comparison(original, fixed, d["original"], d["parameters"])
    verify_comparison(completed, fixed, d["pooled_fixed_reference"], d["parameters"])
    verify_comparison(completed, rebased, d["pooled_rebased_reference"], d["parameters"])
    for row in d["independent_rf_checks"].values():
        match, *_ = [x for x in completed if x["actions_sha256"] == row["actions_sha256"]]
        assert row["terminal_RF"] == match["RF_max"]
        assert abs(row["batch_RF"]-row["terminal_RF"]) <= D("2e-10")*row["terminal_RF"]+D("1e-12")
    print(d["duty"], "PASS", len(completed), "(",
          d["original"]["decision"], "/", d["pooled_fixed_reference"]["decision"], ")")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    for result in args.results:
        verify(result)
