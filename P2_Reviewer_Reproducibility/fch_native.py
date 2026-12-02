"""Replay two preselected FCH2Rail segments without compressing source time."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


DUTIES = {"native194": (0, 194), "heldout220": (662, 882)}
PENG = {
    "weight_ratio_025": (.25, 50, .01),
    "lowest_matched_RF": (.0001, 50, .01),
    "lowest_matched_error": (1e-7, 10, .01),
}
SERVICE = .005


def initialize(archive, duty):
    global active
    module = archive / "DeCuong_4Bai/P2_sim"
    sys.path.insert(0, str(module))
    sys.path.insert(0, str(archive))
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    import mission_rf_fixed_validation as frozen
    from mission_rf_public_rail import SOURCE_NAME
    from peng_ete_benchmark import add_ete, KERNEL_SHA256

    source = archive / "P2_PublicRail_FCH2Rail_20261122" / SOURCE_NAME
    source_sha = sha256(source.read_bytes()).hexdigest()
    archived = json.loads((source.parent / "results.json").read_bytes())
    assert source_sha == archived["input_trajectory_sha256"]
    original = np.loadtxt(source, delimiter=",", skiprows=1)
    first, last = DUTIES[duty]
    segment = original[(original[:, 0] >= first) & (original[:, 0] <= last)]
    time, distance, speed, power = segment.T
    assert np.array_equal(time, np.arange(first, last + 1))
    assert len(segment) == last - first + 1
    assert (speed[0], speed[-1], power[0], power[-1]) == (0., 0., 0., 0.)

    steps = round((last - first) / b.DT)
    native_time = np.arange(steps) * b.DT
    wheel = np.interp(native_time, time - first, power)
    speed_ratio = np.interp(native_time, time - first, speed) / np.max(speed)
    pulling = wheel >= 0.
    idle = (wheel == 0.) & (speed_ratio == 0.)
    peak = np.where(pulling, 462 * wheel / np.max(power), 360 * wheel / np.min(power))
    modulation = np.where(idle, 0., .30 + np.where(pulling, .65, .40) * speed_ratio)
    pf = np.where(idle, 1., np.where(pulling, .95, -.90))
    profile = np.column_stack((peak, modulation, pf, 10. + 140. * speed_ratio))
    phases = np.where(idle, 2, np.where(pulling, 0, 1)).astype(np.int64)
    assert phases[-1] == 2 and np.all(np.bincount(phases, minlength=3) > 0)
    assert np.all(profile[:, 0] >= 0.) and np.max(profile[:, 0]) <= 462. + 1e-12
    if duty == "native194":
        # The previous mapping with compression factor exactly one is the same input.
        np.testing.assert_array_equal(profile, duration.fch_profile(source, steps))
    freeze = frozen.load_freeze(frozen.DEFAULT_REFERENCE)[0]
    assert freeze == archived["parameters"]
    newest = json.loads((archive / "peng-benchmark.json").read_bytes())
    published = next(x for x in newest["runs"] if x["label"] == "published_ratio")
    audited = json.loads((archive / "peng-audit.json").read_bytes())
    archived_settings = (published, audited["lowest_charge"], audited["lowest_tracking_error"])
    assert list(PENG.values()) == [
        (r["ratio"], r["window_samples"], r["epsilon_J"]) for r in archived_settings
    ]
    kernel = (module / "core_recorded.py").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(kernel).hexdigest() == KERNEL_SHA256
    metadata = dict(source_seconds=[first, last], duration_s=last-first,
                    samples=steps, step_s=b.DT, compression=1,
                    source_sha256=source_sha, distance_m=float(distance[-1]-distance[0]),
                    wheel_power_range_W=[float(power.min()), float(power.max())],
                    max_source_speed_m_s=float(speed.max()),
                    phase_seconds={key: float(np.count_nonzero(phases == i)*b.DT)
                                   for i, key in enumerate(b.REGIMES)},
                    profile_sha256=b.array_digest(profile))
    active = (b, duration, frozen, profile, phases, b.model(), freeze,
              add_ete(kernel.decode("utf-8")), metadata)


def generate(task):
    b, duration, _, profile, phases, tables, _, kernel, _ = active
    family, key = task
    if family == "original":
        return duration.timed_candidate((key, profile, phases, tables))

    length = len(profile)
    ratio, window, epsilon = PENG[key]
    metrics, counts, _, _, _, _, raw = kernel(
        profile, np.zeros((1, 3)), *tables, trace_stride=length, lookahead=True, horizon=5,
        ete_ratio=ratio, ete_window=window, ete_epsilon=epsilon, common_electrical_cost=True)
    if int(metrics[12]) != length or metrics[14]:
        return dict(reason="planner_incomplete", steps=int(metrics[12]),
                    planner_failure_code=int(metrics[14]))
    actions = raw.astype(np.uint8)
    n, fail, service, limits, settled, snap, damage, _ = b.replay(
        profile, phases, actions, *tables, b.DT, length, False)
    if n != length or fail:
        raise RuntimeError(f"Peng forced replay disagrees for {key}: {n}, {fail}")
    np.testing.assert_allclose(damage, counts, rtol=2e-10, atol=1e-12)
    np.testing.assert_allclose([service[:, 1].sum(), service[:, 2].sum()],
                               metrics[[0, 9]], rtol=2e-10, atol=1e-7)
    if actions[-1] != b.IDLE_VECTOR:
        actions[-1] = b.IDLE_VECTOR
        n, fail, service, limits, settled, snap, _, _ = b.replay(
            profile, phases, actions, *tables, b.DT, length, False)
        if n != length or fail:
            return dict(reason="terminal_000_transition", steps=int(n),
                        replay_failure_code=int(fail))
    terminal = duration.terminal_check(snap, *tables[:2])
    if not terminal["pass_terminal"] or np.sqrt(service[:, 1].sum()/length) > 92.4:
        return dict(reason="terminal_or_service", steps=length, terminal=terminal)
    return duration.DurationPlan((8, tuple(PENG).index(key)), actions, service, limits,
                                 b.FACTOR*settled, b.FACTOR*duration.cooldown_damage(snap), terminal)


def assess_pool(available, reference, freeze):
    b, _, _, _, _, _, _, _, _ = active
    budget = freeze["budget"]
    matched = [(name, plan) for name, plan in available
               if b.common_service(plan, reference, SERVICE, SERVICE)]
    within = [(name, plan) for name, plan in matched if plan.feasible(budget)]
    thermal = min(matched, key=lambda x:b.tracking_key(x[1]), default=None)
    hard = min(within, key=lambda x:b.tracking_key(x[1]), default=None)
    soft = min(matched, key=lambda x:(
        x[1].mse/freeze["soft_MSE_reference_A2"] +
        freeze["penalty_weight"]*x[1].worst_damage/freeze["soft_RF_reference"],
        *b.tracking_key(x[1])), default=None)

    def row(selection):
        if selection is None:
            return None
        name, plan = selection
        return dict(name=name, **b.summarize_plan(plan, budget, reference))

    return dict(matched=len(matched), within_budget=len(within),
                distinct_matched=len({b.array_digest(p.actions) for _, p in matched}),
                distinct_within=len({b.array_digest(p.actions) for _, p in within}),
                minimum_matched_RF=min((p.worst_damage for _, p in matched), default=None),
                minimum_completed_RF=min((p.worst_damage for _, p in available), default=None),
                decision="refuse" if hard is None else
                ("retain" if np.array_equal(hard[1].actions, thermal[1].actions) else "change"),
                thermal=row(thermal), soft=row(soft), hard=row(hard)), [thermal, soft, hard]


def independent_rf(plan):
    b, duration, _, profile, phases, tables, _, _, _ = active
    steps = len(profile)
    n, failed, _, _, ledger, snap, _, history = b.replay(
        profile, phases, plan.actions, *tables, b.DT, b.BLOCK_STEPS, True)
    assert n == steps and not failed
    assert duration.terminal_check(snap, *tables[:2])["pass_terminal"]
    # Verify the limiting device using the separate full-record counter.
    j = int(np.argmax(plan.damage))
    value = b.FACTOR*b.reference(np.append(history[:, j], 40.), 4.8)/40.**4.8
    np.testing.assert_allclose(value, plan.damage[j], rtol=2e-10, atol=1e-12)
    # Check the fixed continuation through both predeclared handoff boundaries.
    charges = b.FACTOR*np.vstack((ledger[:3], snap[12]))
    reserve = plan.damage - charges
    assert np.all(reserve >= -1e-12) and np.all(np.diff(charges, axis=0) >= -1e-12)
    np.testing.assert_allclose(reserve[:-1], np.diff(charges, axis=0) + reserve[1:],
                               rtol=2e-13, atol=2e-13)
    return dict(actions_sha256=b.array_digest(plan.actions), device=j+1, batch_RF=float(value),
                terminal_RF=float(plan.damage[j]), difference=abs(float(value-plan.damage[j])),
                boundary_seconds=[0, 10, 20, steps*b.DT])


def run(archive, name, workers, output):
    initialize(archive, name)
    b, _, _, _, _, _, freeze, _, metadata = active
    tasks = [("original", p) for p in product(range(len(b.WEIGHTS)), repeat=b.BLOCKS)]
    tasks.extend(("Peng", key) for key in PENG)
    seen = {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(archive, name)) as pool:
        futures = {pool.submit(generate, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            seen[task] = result = future.result()
            status = result["reason"] if isinstance(result, dict) else f"RF={result.worst_damage:.5f}"
            print(name, f"{len(seen)}/{len(tasks)}", task, status,
                  f"{perf_counter()-start:.0f}s", flush=True)
    complete = [(key, seen[key]) for key in tasks if not isinstance(seen[key], dict)]
    originals = [(key, plan) for key, plan in complete if key[0] == "original"]
    reference = min((p for _, p in originals if p.service[0, 2] > 0 > p.service[1, 2]),
                    key=b.tracking_key)
    original, selections = assess_pool(originals, reference, freeze)
    pooled, combined = assess_pool(complete, reference, freeze)
    best_complete = min((p for _, p in complete if p.service[0, 2] > 0 > p.service[1, 2]),
                        key=b.tracking_key)
    rebased, _ = assess_pool(complete, best_complete, freeze)

    distinctive = {}
    for selection in (selections[0], selections[-1], combined[-1]):
        if selection is not None:
            key, plan = selection
            distinctive.setdefault(b.array_digest(plan.actions), (key, plan))
    if all(sel is None for sel in (selections[-1], combined[-1])) and combined[1] is not None:
        key, plan = combined[1]
        distinctive.setdefault(b.array_digest(plan.actions), (key, plan))
    checks = {str(key): independent_rf(plan) for key, plan in distinctive.values()}
    budget = freeze["budget"]
    rows = []
    for key in tasks:
        item = seen[key]
        if isinstance(item, dict):
            rows.append(dict(name=key, completed=False, **item))
        else:
            rows.append(dict(name=key, completed=True,
                             service_matched=b.common_service(item, reference, SERVICE, SERVICE),
                             **b.summarize_plan(item, budget, reference)))
    data = dict(duty=name, **metadata, parameters=freeze, policy_change_s=[10, 20],
                original_weights=b.WEIGHTS, peng_settings=PENG, relative_tolerance=SERVICE,
                original=original, pooled_fixed_reference=pooled, pooled_rebased_reference=rebased,
                total_completed=len(complete), original_completed=len(originals),
                original_reference_policy=reference.policy, pooled_reference_policy=best_complete.policy,
                catalog=rows, independent_rf_checks=checks)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    print(name, "original / pooled:", original["decision"], pooled["decision"],
          "completed", len(complete), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("duty", choices=DUTIES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.archive.resolve(), args.duty, args.workers, args.output.resolve())
