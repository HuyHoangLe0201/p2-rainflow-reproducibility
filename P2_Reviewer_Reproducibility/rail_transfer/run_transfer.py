"""Calibrate a numerical RF allowance on one traversal and transfer it to another."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


LOCK = "164775f3d45faa5352c7055bb373ad193c80f72ee4e3d3d6edcb1ab9f7498e61"


def fingerprint(data):
    return sha256(data).hexdigest()


def save_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


def source_array(source, spec, key):
    path, = source.glob(f"*_{key}.csv")
    assert fingerprint(path.read_bytes()) == spec["source_sha256"][key]
    return np.loadtxt(path, delimiter=",", skiprows=1)


def load_profile(source, spec, window):
    raw = source_array(source, spec, "simulated_trajectory")
    pull_v, pull_f = source_array(source, spec, "characteristic_traction_curve").T
    brake_v, brake_f = source_array(source, spec, "characteristic_maximal_electrical_breaking_curve").T
    first, last = spec["intervals_s"][window]
    time, distance, speed, power = raw[(raw[:, 0] >= first) & (raw[:, 0] <= last)].T
    assert np.array_equal(time, np.arange(first, last + 1))
    assert power[0] == speed[0] == 0 and np.all(speed[-60:] == 0) and np.all(power[-60:] == 0)
    assert last - first == 248 and distance[-1] - distance[0] == 4255

    dt = spec["dt_s"]
    steps = round((last - first) / dt)
    grid = np.arange(steps) * dt
    v = np.interp(grid, time - first, speed)
    p = np.interp(grid, time - first, power)
    pulling = p >= 0
    idle = (p == 0) & (v == 0)
    assert v.max() * 3.6 <= min(pull_v[-1], brake_v[-1])
    force = np.where(pulling, np.interp(v * 3.6, pull_v, pull_f),
                     np.interp(v * 3.6, brake_v, brake_f))
    allocated = np.minimum(np.abs(p), v * force)
    speed_abs = np.minimum(v / spec["speed_reference_m_s"], 1.)
    mt0, mt1 = spec["traction_modulation"]
    mb0, mb1 = spec["braking_modulation"]
    m = np.where(pulling, mt0 + mt1 * speed_abs, mb0 + mb1 * speed_abs)
    pf = np.where(pulling, spec["traction_power_factor"], spec["braking_power_factor"])
    assert spec["mechanical_electrical_efficiency"] == 1.
    phase_voltage = m * spec["link_voltage_V"] / np.sqrt(3.)
    group_power = allocated / spec["equivalent_three_phase_groups"]
    current = 2 * group_power / (3 * phase_voltage * np.abs(pf))
    np.testing.assert_allclose(1.5 * phase_voltage * current * np.abs(pf),
                               group_power, rtol=1e-14, atol=1e-10)
    f0, f1 = spec["electrical_frequency_Hz"]
    profile = np.column_stack((current, np.where(idle, 0., m), np.where(idle, 1., pf),
                               f0 + f1 * speed_abs))
    phases = np.where(idle, 2, np.where(pulling, 0, 1)).astype(np.int64)
    assert np.all(current >= 0.) and np.max(current) < 600.
    phase_metadata = {}
    for j, name in enumerate(("traction", "regeneration", "idle")):
        mask = phases == j
        phase_metadata[name] = dict(steps=int(mask.sum()),
                                    wheel_abs_MJ=float(np.sum(np.abs(p[mask])) * dt / 1e6),
                                    electrical_abs_MJ=float(np.sum(allocated[mask]) * dt / 1e6),
                                    demand_clipped_steps=int(np.count_nonzero(allocated[mask] < np.abs(p[mask]))),
                                    crest_A=float(current[mask].max()))
    metadata = dict(source_s=[first, last], source_time_preserved=True, steps=steps, step_s=dt,
                    distance_m=float(distance[-1] - distance[0]), phases=phase_metadata,
                    profile_sha256=fingerprint(profile.tobytes()))
    return profile, phases, metadata


def setup(archive, source, protocol_path, window):
    global CONTEXT
    protocol_bytes = protocol_path.read_bytes()
    assert fingerprint(protocol_bytes) == LOCK
    spec = json.loads(protocol_bytes)
    ranges = spec["intervals_s"]
    assert ranges["development"][1] < ranges["holdout"][0]
    module = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(archive), str(module), str(archive / "locked_rail")]
    import fch_native as native
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    import run_locked_rail as locked
    from peng_ete_benchmark import KERNEL_SHA256, add_ete
    from stored_manager import Certificate, StoredManager

    assert b.DT == spec["dt_s"] and spec["link_voltage_V"] == 1800.
    assert native.SERVICE == spec["service"]["relative"] and spec["service"]["phase_rms_additive_A"] == .05
    assert spec["service"]["rms_cap_A"] == 92.4 and spec["cold_start_C"] == 40.
    assert spec["peng"] == {name: list(setting) for name, setting in native.PENG.items()}
    duration.WEIGHTS = tuple(tuple(values) for values in spec["weights"])
    assert duration.WEIGHTS[:3] == b.WEIGHTS
    boundary_a, boundary_b = spec["boundaries_s"]
    assert spec["boundaries_s"] == spec["dropout_s"] == [60, 120]
    simulate_recorded = duration.simulate_recorded
    repeats = (boundary_a // 10, (boundary_b - boundary_a) // 10, 1)

    def expanded_weights(profile_in, weights, *tables, **options):
        return simulate_recorded(profile_in, np.repeat(weights, repeats, axis=0), *tables, **options)

    duration.simulate_recorded = expanded_weights
    kernel = (module / "core_recorded.py").read_bytes().replace(b"\r\n", b"\n")
    assert fingerprint(kernel) == KERNEL_SHA256
    profile, phases, metadata = load_profile(source, spec, window)
    model_files = [module / name for name in ("core.py", "core_recorded.py", "run_campaign.py",
                                              "viability_helpers.py", "mission_rf_replay.py",
                                              "stored_manager.py", "mission_rf_glm_followup.py")]
    model_files += [archive / "locked_rail/run_locked_rail.py", archive / "peng_ete_benchmark.py",
                    Path(__file__).resolve()]
    metadata["model_sha256"] = fingerprint(protocol_bytes + b"".join(
        path.read_bytes().replace(b"\r\n", b"\n") for path in model_files))
    constants = dict(penalty_weight=1., soft_MSE_reference_A2=958.01509303036,
                     soft_RF_reference=6.908540936915)
    native.active = (b, duration, None, profile, phases, b.model(), constants,
                     add_ete(kernel.decode("utf-8")), metadata)
    locked.context = native, b, duration, Certificate, StoredManager, spec
    CONTEXT = native, b, locked, spec


def generate(task):
    return CONTEXT[0].generate(task)


def catalogue_tasks(peng):
    triples = [(k, k, k) for k in range(6)]
    for a, b in permutations(range(3), 2):
        triples.extend([(a, b, b), (a, a, b)])
    assert len(set(triples)) == 18
    return [("original", triple) for triple in triples] + [("Peng", name) for name in peng]


def calibration_budget(dev_rows):
    from verify_native import rms_key, service_match, valid_signs

    records = json.loads(json.dumps(dev_rows, allow_nan=False), parse_float=Decimal)
    screened = [row for row in records if row["completed"]]
    reference = min((r for r in screened if r["name"][0] == "original" and valid_signs(r)), key=rms_key)
    matched = [row for row in screened if service_match(row, reference)]
    thermal = min(matched, key=rms_key)
    low = float(min(row["RF_max"] for row in matched))
    high = float(thermal["RF_max"])
    return low + (high - low) / 2, low, high


def load_budget(path, development_path):
    document = json.loads(path.read_bytes())
    assert document["protocol_sha256"] == LOCK
    source = development_path.read_bytes()
    assert fingerprint(source) == document["development_sha256"]
    result = json.loads(source)
    assert result["window"] == "development" and result["protocol_sha256"] == LOCK
    budget, low, high = calibration_budget(result["catalogue"])
    assert (budget, low, high) == (document["budget"], document["D_min"], document["D_thermal"])
    return document


def execute(archive, source, protocol, window, out, workers, budget_path=None, development=None):
    setup(archive, source, protocol, window)
    native, b, locked, spec = CONTEXT
    _, _, _, _, _, _, freeze, _, metadata = native.active
    if window == "holdout":
        budget_document = load_budget(budget_path, development)
        freeze["budget"] = budget_document["budget"]
        spec["budget_per_device"] = freeze["budget"]

    tasks = catalogue_tasks(native.PENG)
    completed = {}
    start = perf_counter()
    print(window, metadata["source_s"], "profile", metadata["profile_sha256"], flush=True)
    if window == "holdout":
        print("Unchanged development budget:", freeze["budget"], flush=True)
    with ProcessPoolExecutor(workers, initializer=setup,
                             initargs=(archive, source, protocol, window)) as pool:
        futures = {pool.submit(generate, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            plan = completed[task] = future.result()
            status = plan["reason"] if isinstance(plan, dict) else "screened"
            print(f"{len(completed)}/{len(tasks)} {task}: {status} ({perf_counter()-start:.0f} s)",
                  flush=True)
    screened = [(task, completed[task]) for task in tasks if not isinstance(completed[task], dict)]
    original = [(task, plan) for task, plan in screened if task[0] == "original"]
    reference_task, reference = min(
        ((task, plan) for task, plan in original if plan.service[0, 2] > 0 > plan.service[1, 2]),
        key=lambda item: b.tracking_key(item[1]))
    matched = [(task, plan) for task, plan in screened if b.common_service(plan, reference, .005, .005)]
    if window == "development":
        lower = min(plan.worst_damage for _, plan in matched)
        upper = min(matched, key=lambda item: b.tracking_key(item[1]))[1].worst_damage
        freeze["budget"] = lower + (upper - lower) / 2
    summary_orig, _ = native.assess_pool(original, reference, freeze)
    summary_pool, (thermal_row, _, hard_row) = native.assess_pool(screened, reference, freeze)

    records = []
    for task in tasks:
        plan = completed[task]
        if isinstance(plan, dict):
            records.append(dict(name=task, completed=False, **plan))
        else:
            records.append(dict(name=task, completed=True,
                                service_matched=b.common_service(plan, reference, .005, .005),
                                **b.summarize_plan(plan, freeze["budget"], reference)))
    out.mkdir(exist_ok=False)
    result = dict(window=window, protocol_sha256=LOCK, **metadata,
                  attempted=len(tasks), screened=len(screened), frozen_parameters=freeze,
                  fixed_reference=reference_task, original=summary_orig, pooled=summary_pool,
                  catalogue=records)
    if window == "holdout":
        thermal = thermal_row[1]
        hard = hard_row[1] if hard_row else None
        dropout, executed = locked.dropout_test(hard, thermal, reference, metadata)
        result.update(development_budget=budget_document, dropout=dropout)
        result["thermal_replay"] = locked.check_replay(thermal, thermal.actions, reference,
                                                      require_budget=False)
        np.savez_compressed(out / "witness_actions.npz", thermal=thermal.actions,
                            **({"executed": executed} if executed is not None else {}))
    result_path = out / "result.json"
    save_json(result_path, result)
    if window == "development":
        rebudget, low, high = calibration_budget(result["catalogue"])
        assert rebudget == freeze["budget"]
        save_json(out / "budget_lock.json", dict(protocol_sha256=LOCK, budget=rebudget,
                                               D_min=low, D_thermal=high,
                                               development_sha256=fingerprint(result_path.read_bytes())))
    print(window, summary_pool["decision"], freeze["budget"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("window", choices=("development", "holdout"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=Path)
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    if args.window == "holdout" and (args.budget is None or args.development is None):
        parser.error("holdout requires --budget and --development")
    execute(args.archive.resolve(), args.source.resolve(), args.protocol.resolve(), args.window,
            args.output.resolve(), args.workers, args.budget, args.development)
