"""Independently reconstruct service matching and hard-budget rankings."""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal as D
import json
from pathlib import Path


parser = ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
ROOT, OUT = args.archive, args.output
PHASES = ("traction", "regeneration", "idle")
ZERO = D("0")
SERVICE_TOL = D("0.005")
RMS_SLACK = D("0.05")
RMS_MAX = D("92.4")


def read(path):
    return json.loads((ROOT / path).read_bytes(), parse_float=D)


def p2(row):
    assert row["terminal"]["pass_terminal"]
    return dict(source="P2", setting=row["policy"], digest=row["actions_sha256"],
                duty_rms_A=row["rms_A"], peak_bound_C=row["peak_bound_C"],
                phase_rms_A=[row["service"][s]["rms_A"] for s in PHASES],
                work_J=[row["service"][s]["work_J"] for s in PHASES[:2]],
                rf=max(row["RF_per_device"]))


def peng(row):
    assert row["terminal_pass"] and row["replay_steps"] == 150_000
    assert row["replay_failure_code"] == 0
    return dict(source="Peng", setting=[row["ratio"], row["window_samples"], row["epsilon_J"]],
                digest=row["digest"], duty_rms_A=row["rms_A"],
                peak_bound_C=row["peak_bound_C"], phase_rms_A=row["phase_rms_A"],
                work_J=row["signed_work_J"], rf=max(row["rf_per_device"]))


def rank(row):
    return row["duty_rms_A"], row["peak_bound_C"]


def right_work_sign(row):
    return row["work_J"][0] > ZERO > row["work_J"][1]


def select_ref(rows):
    return min(filter(right_work_sign, rows), key=rank)


def margins(candidate, ref, rms_slack=RMS_SLACK):
    phase = [min(RMS_MAX, (1 + SERVICE_TOL) * x + rms_slack) - y
             for x, y in zip(ref["phase_rms_A"], candidate["phase_rms_A"])]
    work = [SERVICE_TOL - abs(x - y) / abs(x)
            for x, y in zip(ref["work_J"], candidate["work_J"])]
    return phase, work


def is_matched(candidate, ref, rms_slack=RMS_SLACK):
    phase, work = margins(candidate, ref, rms_slack)
    return right_work_sign(candidate) and min(phase + work) >= ZERO


def summary(name, library, ref, budget, rms_slack=RMS_SLACK):
    matches = [r for r in library if is_matched(r, ref, rms_slack)]
    within = [r for r in matches if r["rf"] <= budget]
    priority = rank(min(within, key=rank))
    tied = [r for r in within if rank(r) == priority]
    assert len({r["digest"] for r in tied}) == 1, "Ranking depends on the tie rule"
    return dict(name=name, ref=ref, entries=len(library),
                unique_entries=len({r["digest"] for r in library}),
                matched=Counter(r["source"] for r in matches),
                matched_unique=len({r["digest"] for r in matches}),
                within=Counter(r["source"] for r in within),
                within_unique=len({r["digest"] for r in within}),
                minimum_budget_for_any_matched_sequence=min(r["rf"] for r in matches),
                hard_selection=tied[0], equivalent_entries=len(tied),
                best_eligible_tracking_by_source={
                    s: min((r for r in within if r["source"] == s), key=rank, default=None)
                    for s in ("P2", "Peng")
                })


base = read("output/research/P2_MissionRF_BoundaryScan_20261120/results.json")
case = base["full"]["brake_+200bp"]
expanded = read("expanded_results.json")
comp = read("peng-benchmark.json")
audit = read("peng-audit.json")
budget = base["freeze"]["budget"]
assert budget == comp["budget"]
c27 = [p2(r) for r in case["catalog"]]
c64 = [p2(r) for r in expanded["catalogue"]]
guarded = [r for r in comp["runs"] if r["ratio"] > 0 and r["shared_guards"]]
ports = [peng(r) for r in guarded if r.get("terminal_pass")]
old = p2(case["controllers"]["hard_thermal"])
old_hard = p2(case["controllers"]["hard_RF"])
assert select_ref(c27) == old and select_ref(c64) == old
published = peng(next(r for r in comp["runs"] if r["label"] == "published_ratio"))
best_charge = peng(audit["lowest_charge"])
best_rms = peng(audit["lowest_tracking_error"])

pool = [
    summary("original_27", c27, old, budget),
    summary("expanded_64", c64, old, budget),
    summary("27+completed_positive_Peng_fixed", c27 + ports, old, budget),
    summary("64+completed_positive_Peng_fixed", c64 + ports, old, budget),
    summary("27+completed_positive_Peng_rebased", c27 + ports, select_ref(c27 + ports), budget),
    summary("64+completed_positive_Peng_rebased", c64 + ports, select_ref(c64 + ports), budget),
]
assert all(r["hard_selection"]["digest"] == best_rms["digest"] for r in pool[2:])
assert all(r["ref"]["digest"] == old["digest"] for r in pool)
assert pool[0]["hard_selection"] == old_hard
assert pool[0]["matched"]["P2"] == 15 and pool[0]["within"]["P2"] == 9
assert pool[1]["matched"]["P2"] == 26 and pool[1]["within"]["P2"] == 14
assert pool[2]["matched"]["Peng"] == pool[2]["within"]["Peng"] == 8
assert not is_matched(published, old)
stopped = sum(r["generated_steps"] < 150_000 for r in guarded)
counts = dict(tested=len(guarded), generation_stopped=stopped,
              replay_or_terminal_failed=len(guarded)-stopped-len(ports),
              completed=len(ports),
              completed_unmatched=len(ports)-pool[2]["matched"]["Peng"],
              matched=pool[2]["matched"]["Peng"],
              matched_within_budget=pool[2]["within"]["Peng"])
assert tuple(counts.values()) == (36, 7, 0, 29, 21, 8, 8)

comparisons = {}
for name, row in (("p2_hard", old_hard), ("peng_best_rms", best_rms),
                  ("peng_best_charge", best_charge), ("published", published)):
    ip, wp = margins(row, old)
    comparisons[name] = dict(row=row, rms_headroom_A=ip, work_headroom_percentage_points=[100 * v for v in wp],
                             work_relative_errors_percent=[
                                 100 * abs(x - y) / abs(x) for x, y in zip(old["work_J"], row["work_J"])
                             ], passes_service=is_matched(row, old), budget_headroom=budget-row["rf"])

result = dict(budget=budget, sweep_settings=len(comp["runs"]), guarded_positive_sweep=counts,
              pools=pool, phase_order=PHASES, comparisons=comparisons,
              alternatives_ordered_by_RMS=sorted(ports, key=rank)[:4],
              sensitivity_without_additive_rms_slack=[
                  summary("27+Peng", c27 + ports, old, budget, ZERO),
                  summary("64+Peng", c64 + ports, old, budget, ZERO)
              ])
OUT.write_text(json.dumps(result, default=float, indent=2) + "\n",
               encoding="utf-8", newline="\n")
for item in pool:
    print(item["name"], item["entries"], item["unique_entries"],
          dict(item["matched"]), dict(item["within"]), item["within_unique"],
          item["ref"]["source"], item["hard_selection"]["source"], item["hard_selection"]["duty_rms_A"],
          item["hard_selection"]["rf"], item["minimum_budget_for_any_matched_sequence"])
for key, result in comparisons.items():
    print(key, [round(v, 8) for v in result["rms_headroom_A"]],
          [round(v, 8) for v in result["work_relative_errors_percent"]],
          round(result["budget_headroom"], 8))
for item in json.loads(OUT.read_bytes())["sensitivity_without_additive_rms_slack"]:
    print("no_slack", item["name"], item["matched"], item["hard_selection"]["setting"])
