"""Run the Peng energy-balance comparator on the pinned P2 inverter model."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


CASE = "brake_+200bp"
KERNEL_SHA256 = "83ecf07334a1e7834296794feb7168ff4486cf0be8f722cf81098202e218d0a1"
SWEEP_WINDOWS = (10, 50, 500)
SWEEP_RATIOS = (1e-7, 1e-5, 1e-4, .001, .003, .01, .03, .1, .25, .5)
EPSILON_J = .01


def add_ete(source):
    """Keep the original kernel fixed and extend only its action objective."""
    edits = (
        ("@njit(cache=True)", "@njit(cache=False)", 2),
        ("forced_actions=np.empty(0,dtype=np.int64)):",
         "forced_actions=np.empty(0,dtype=np.int64), ete_ratio=0.,"
         " ete_window=50, ete_epsilon=.01, common_electrical_cost=True):", 1),
        ("    for k in range(N):",
         "    ete_history = np.zeros((ete_window, 3))\n"
         "    ete_sum = np.zeros(3)\n"
         "    for k in range(N):\n"
         "        n_history = min(k, ete_window)\n"
         "        ete_target = ete_sum / max(n_history, 1)\n"
         "        ete_slot = k % ete_window", 1),
        ("            base_costs[si]=cost",
         "            base_costs[si] = cost if common_electrical_cost else err/(462.*462.)", 1),
        ("            if active_damage:\n"
         "                pk,te=advance_thermal",
         "            if ete_ratio > 0.:\n"
         "                ete_cost = 0.\n"
         "                for ph in range(3):\n"
         "                    target = max(0., ete_target[ph])\n"
         "                    for j in range(4):\n"
         "                        device = 10 * ph + j\n"
         "                        loss = cond[device] * dt + energy[device]\n"
         "                        ete_cost += ((loss - target)/(target + ete_epsilon))**2\n"
         "                cost += ete_ratio * ete_cost\n"
         "            if active_damage:\n"
         "                pk,te=advance_thermal", 1),
        ("        peaks,temps=advance_thermal",
         "        if ete_ratio > 0.:\n"
         "            for ph in range(3):\n"
         "                mean_loss = 0.\n"
         "                for j in range(4):\n"
         "                    device = 10 * ph + j\n"
         "                    mean_loss += (cond[device] * dt + energy[device]) / 4.\n"
         "                ete_sum[ph] += mean_loss - ete_history[ete_slot, ph]\n"
         "                ete_history[ete_slot, ph] = mean_loss\n"
         "            if ete_slot == ete_window - 1:\n"
         "                for ph in range(3):\n"
         "                    ete_sum[ph] = np.sum(ete_history[:, ph])\n"
         "        peaks,temps=advance_thermal", 1),
    )
    for old, new, count in edits:
        if source.count(old) != count:
            raise ValueError(f"Unexpected change in original kernel near {old!r}")
        source = source.replace(old, new)
    ns = {"__name__": "peng_ete_kernel"}
    exec(compile(source, "<pinned P2 kernel with Peng objective>", "exec"), ns)
    return ns["simulate_recorded"]


def initialize(archive):
    global BENCH
    engine = archive / "DeCuong_4Bai/P2_sim"
    sys.path.insert(0, str(engine))
    import mission_rf_budget as model
    from mission_rf_boundary_scan import scan_profiles
    from mission_rf_fixed_validation import regimes_for
    from stored_manager import cooldown_damage, terminal_check

    source = (engine / "core_recorded.py").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(source).hexdigest() == KERNEL_SHA256
    kernel = add_ete(source.decode("utf-8"))
    report = json.loads((archive / "output/research/P2_MissionRF_BoundaryScan_20261120/results.json").read_bytes())
    profile, _ = scan_profiles()[CASE]
    assert model.array_digest(profile) == report["profiles"][CASE]["profile_sha256"]
    phases, tables = regimes_for(profile), model.model()
    action_archive = archive / f"output/research/P2_MissionRF_BoundaryScan_20261120/{CASE}_actions.npz"
    with np.load(action_archive, allow_pickle=False) as data:
        thermal = data["thermal"]
    assert model.array_digest(thermal) == report["full"][CASE]["controllers"]["hard_thermal"]["actions_sha256"]
    steps, failure, reference_service, *_ = model.verify_replay(profile, phases, thermal, *tables)
    assert steps == model.N and failure == 0
    BENCH = (model, profile, phases, tables, kernel, cooldown_damage,
             terminal_check, reference_service, report)


def assess(setting, audit=False):
    model, profile, phases, tables, kernel, cooldown, terminal_check, reference_service, report = BENCH
    label, ratio, window, epsilon, shared_guards = setting
    row = dict(label=label, ratio=ratio, window_samples=window, epsilon_J=epsilon,
               shared_guards=shared_guards)
    metrics, _, _, _, _, _, actions = kernel(
        profile, np.zeros((1, 3)), *tables, trace_stride=model.N, lookahead=shared_guards,
        horizon=5, ete_ratio=ratio, ete_window=window, ete_epsilon=epsilon,
        common_electrical_cost=shared_guards,
    )
    steps = int(metrics[12])
    row.update(generated_steps=steps, failure_code=int(metrics[14]))
    if steps != model.N or metrics[14]:
        return row
    actions = actions.astype(np.uint8)
    row["idle_handoff_changed_last_action"] = bool(actions[-1] != model.IDLE_VECTOR)
    actions[-1] = model.IDLE_VECTOR
    steps, failure, service, limits, settled, snap, _, _ = model.verify_replay(
        profile, phases, actions, *tables,
    )
    row.update(replay_steps=int(steps), replay_failure_code=int(failure))
    if steps != model.N or failure:
        return row
    terminal = terminal_check(snap, *tables[:2])
    row["terminal_pass"] = bool(terminal["pass_terminal"])
    if not row["terminal_pass"]:
        return row
    dose = model.FACTOR * cooldown(snap)
    plan = model.Plan((0, 0, 0), actions, service, limits, model.FACTOR * settled, dose, terminal)
    anchor = model.Plan((0, 0, 0), actions, reference_service, limits, plan.settled, dose, terminal)
    rms = np.sqrt(service[:, 1] / service[:, 0])
    ref_rms = np.sqrt(reference_service[:, 1] / reference_service[:, 0])
    row.update(
        digest=model.array_digest(actions), tracking_mse_A2=float(plan.mse),
        rms_A=float(np.sqrt(plan.mse)), phase_rms_A=rms.tolist(),
        phase_rms_cap_A=np.minimum(92.4, 1.005 * ref_rms + .05).tolist(),
        signed_work_J=service[:2, 2].tolist(),
        work_relative_error=(np.abs(service[:2, 2] - reference_service[:2, 2]) /
                             np.abs(reference_service[:2, 2])).tolist(),
        service_pass=model.common_service(plan, anchor, .005, .005),
        peak_bound_C=float(limits[0]), rf_max=plan.worst_damage,
        rf_per_device=dose.tolist(), rf_sum=float(dose.sum()),
        budget_pass=plan.feasible(report["freeze"]["budget"]),
    )
    if audit:
        reserve = plan.damage - plan.settled
        increments = np.diff(plan.settled, axis=0)
        assert row["service_pass"] and row["budget_pass"]
        assert np.all(reserve >= 0.) and np.all(increments >= 0.)
        assert np.all(plan.settled + reserve <= report["freeze"]["budget"])
        np.testing.assert_allclose(reserve[:-1], increments + reserve[1:],
                                   rtol=2e-13, atol=2e-13)
        row["minimum_device_budget_margin"] = report["freeze"]["budget"] - plan.worst_damage
        batch = model.crosscheck_selected(
            [plan], profile, phases, *tables,
        )[0]
        row["independent_batch_counter"] = {
            "chips": batch["chips"],
            "maximum_absolute_delta": batch["maximum_absolute_delta"],
        }
    return row


def audit_selections(report):
    eligible = [
        row for row in report["runs"]
        if row["ratio"] > 0 and row.get("service_pass") and row.get("budget_pass")
    ]
    rank = lambda row: (row["rms_A"], row["peak_bound_C"], row["ratio"], row["window_samples"])
    selections = (
        ("lowest_charge", min(eligible, key=lambda row: (row["rf_max"], rank(row)))),
        ("lowest_tracking_error", min(eligible, key=rank)),
    )
    audit = {}
    for name, original in selections:
        row = assess(tuple(original[k] for k in
                           ("label", "ratio", "window_samples", "epsilon_J", "shared_guards")),
                     audit=True)
        assert all(row[k] == value for k, value in original.items())
        audit[name] = row
    hard = report["reference"]["hard_RF"]
    audit["pooled_selects_peng"] = bool(
        audit["lowest_tracking_error"]["rms_A"] < hard["rms_A"]
    )
    return audit


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--audit-from", type=Path)
    args = p.parse_args()
    initialize(args.archive.resolve())
    if args.audit_from:
        report = json.loads(args.audit_from.read_bytes())
        assert report["case"] == CASE and report["kernel_sha256"] == KERNEL_SHA256
        assert report["budget"] == BENCH[-1]["freeze"]["budget"]
        args.output.write_text(json.dumps(audit_selections(report), indent=2) + "\n",
                               encoding="utf-8", newline="\n")
        return
    primary = ("published_ratio", .25, 50, EPSILON_J, True)
    no_ete = ("zero_ete", 0., 50, EPSILON_J, True)
    raw = ("single_step_no_extra_cost", .25, 50, EPSILON_J, False)
    grid = [
        ("grid", ratio, window, EPSILON_J, True)
        for window, ratio in product(SWEEP_WINDOWS, SWEEP_RATIOS)
        if (window, ratio) != (50, .25)
    ]
    sensitivity = [("epsilon_check", ratio, 50, epsilon, True)
                   for ratio, epsilon in product((.0001, .01, .25), (.001, .05))]
    settings = [no_ete, primary, raw] + ([] if args.smoke else grid + sensitivity)
    if args.workers == 1:
        rows = list(map(assess, settings))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.archive.resolve(),)) as pool:
            rows = list(pool.map(assess, settings))
    report = BENCH[-1]
    archived = report["full"][CASE]
    original = next(p for p in archived["catalog"] if p["policy"] == [0, 0, 0])
    assert rows[0]["digest"] == original["actions_sha256"]
    np.testing.assert_allclose(rows[0]["rf_per_device"], original["RF_per_device"],
                               rtol=2e-13, atol=2e-13)
    matched = [x for x in rows if x["ratio"] > 0 and x.get("service_pass")]
    altered = [x for x in matched if x["digest"] != rows[0]["digest"]]
    best = min(matched, key=lambda x: (x["rf_max"], x["rms_A"]), default=None)
    best_altered = min(altered, key=lambda x: (x["rf_max"], x["rms_A"]), default=None)
    answer = dict(case=CASE, budget=report["freeze"]["budget"], kernel_sha256=KERNEL_SHA256,
                  reference=archived["controllers"], tested=len(rows),
                  matched_positive_weight=len(matched), matched_altered=len(altered),
                  best_matched=best, best_matched_altered=best_altered, runs=rows)
    args.output.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    for row in rows:
        print(row["label"], row["ratio"], row["window_samples"], row["epsilon_J"],
              row["generated_steps"], row.get("service_pass"), row.get("rf_max"), flush=True)


if __name__ == "__main__":
    main()
