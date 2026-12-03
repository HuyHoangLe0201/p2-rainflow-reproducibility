"""Replay the locked E464 braking case using the common-prefix benchmark."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(__file__).resolve().parent
LOCK = "c00df6456edb1bde0b28ffa2e08c638131b559aeeb8052e96cb8d0885a59b88e"


def initialize(archive):
    global replay
    payload = (SOURCE / "protocol.json").read_bytes()
    assert sha256(payload).hexdigest() == LOCK
    spec = json.loads(payload)
    trace = SOURCE / "e464-fig4-trace.csv"
    assert sha256(trace.read_bytes()).hexdigest() == spec["trace_sha256"]
    t, line, brake, resistor = np.loadtxt(trace, delimiter=",", skiprows=1).T
    assert t[0] == 0 and t[-1] == spec["source_clock_s"]
    np.testing.assert_allclose(np.diff(t), .1)
    published = -np.trapezoid(brake,t)/3600
    decomposed = -np.trapezoid(line-resistor,t)/3600
    energy_error = abs(decomposed/published-1)
    rmse_fraction = np.sqrt(np.mean((brake-line+resistor)**2)) / -min(brake)
    assert energy_error <= spec["energy_fraction_limit"]
    assert rmse_fraction <= spec["normalized_power_rmse_limit"]

    core = archive / "DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(p) for p in (archive, core, archive/"madrid_holdout", archive/"locked_rail", archive/"rail_transfer")]
    import run_holdout as replay
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded
    from run_transfer import load_budget

    transfer = archive/"rail_transfer"
    saved = load_budget(transfer/"development/budget_lock.json", transfer/"development/result.json")
    assert saved["budget"] == spec["budget"] and saved["development_sha256"] == spec["development_sha256"]
    duration.WEIGHTS = tuple(tuple(w) for w in json.loads((transfer/"transfer_protocol.json").read_bytes())["weights"])
    assert b.BLOCK_STEPS*b.DT == spec["commit_s"] == spec["missing_s"] - spec["commit_s"] == 10
    duration.simulate_recorded = simulate_recorded

    end = spec["source_clock_s"]
    time = np.arange(round((end+spec["rest_s"])/b.DT))*b.DT
    braking = time < end
    taper = np.clip(time/spec["end_taper_s"],0,1)*np.clip((end-time)/spec["end_taper_s"],0,1)
    power = -np.minimum(np.interp(time,t,brake,right=0),0)*1000*taper
    phase_voltage = spec["modulation"]*spec["dc_V"]/np.sqrt(3)
    W_per_A = 1.5*phase_voltage*abs(spec["power_factor"])
    groups = int(np.ceil((-1000*brake.min())/(W_per_A*spec["reference_crest_cap_A"])))
    amplitudes = power/(groups*W_per_A)
    profile = np.column_stack((amplitudes, braking*spec["modulation"],
                               np.where(braking,spec["power_factor"],1.),
                               np.where(braking,spec["frequency_Hz"],spec["rest_frequency_Hz"])))
    spec["recorded_s"] = end
    replay.b, replay.duration, replay.spec = b, duration, spec
    replay.model, replay.profile = b.model(), profile
    replay.phases = np.where(braking,1,2).astype(np.int64)
    replay.simulator = simulate_recorded
    replay.meta = dict(protocol_sha256=LOCK, trace_sha256=spec["trace_sha256"],
                       profile_sha256=b.array_digest(profile), dt_s=b.DT, steps=len(profile),
                       benchmark_groups=groups, peak_reference_A=float(amplitudes.max()),
                       red_integral_kWh=float(published), balance_integral_kWh=float(decomposed),
                       normalized_power_rmse=float(rmse_fraction), relative_energy_error=float(energy_error),
                       tapered_reference_kWh=float(power.sum()*b.DT/3.6e6))


def evaluate(policy):
    return replay.candidate(policy)


def main(archive, output, workers):
    initialize(archive)
    spec, b = replay.spec, replay.b
    budget = spec["budget"]
    options = [(0,j,k) for j,k in product(range(6),repeat=2)]
    print("Frozen and electrical check passed", replay.meta, "B", budget, flush=True)
    rows = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(archive,)) as pool:
        for setting, (plan, rest) in zip(options, pool.map(evaluate, options)):
            rows.append((setting,plan,rest))
            print(f"{len(rows)}/{len(options)} {setting}", flush=True)

    ready = [(plan,rest) for _,plan,rest in rows if not isinstance(plan,dict)]
    prefix = round(spec["commit_s"]/b.DT)
    assert len({b.array_digest(r.actions[:prefix]) for r,_ in ready}) == 1
    screened = [p for p,rest in ready if p.service[1,2] < 0 and rest <= spec["rest_max_sampled_phase_abs_current_A"]]
    thermal = min(screened,key=b.tracking_key)
    matched = [p for p in screened if replay.service_match(p,thermal)]
    within = [p for p in matched if p.feasible(budget)]
    lowest = min(matched,key=b.backup_key)
    hard = min(within,key=b.tracking_key,default=None)
    soft = min(matched,key=lambda p:(p.mse/958.01509303036 + p.worst_damage/6.908540936915,*b.tracking_key(p)))
    picks = {key:p for key,p in (("thermal",thermal),("minimum",lowest),("soft",soft),("hard",hard)) if p is not None}
    decision = "refuse" if hard is None else "retain" if np.array_equal(hard.actions,thermal.actions) else "change"

    cached = {}
    bounded = {}
    for key,p in picks.items():
        digest = b.array_digest(p.actions)
        if digest not in cached:
            cached[digest] = replay.enclosure(p.actions)
        bounded[key] = cached[digest]
    records = [dict(completed=False,**p) if isinstance(p,dict) else
               dict(completed=True,rest_peak_A=rest,service_matched=any(p is q for q in matched),**replay.summary(p,thermal))
               for _,p,rest in rows]
    data = dict(**replay.meta, budget=budget, attempted=len(options), screened=len(ready), matched=len(matched),
                distinct_matched=len({b.array_digest(p.actions) for p in matched}), within=len(within),
                distinct_within=len({b.array_digest(p.actions) for p in within}), decision=decision,
                picks={key:replay.summary(p,thermal) for key,p in picks.items()}, arithmetic=bounded, catalogue=records)
    output.mkdir(exist_ok=False)
    with (output/"result.json").open("w", encoding="utf-8",newline="\n") as fd:
        json.dump(data,fd,indent=2,allow_nan=False)
        fd.write("\n")
    np.savez_compressed(output/"witness_actions.npz", **{key:p.actions for key,p in picks.items()})
    print(decision, f"{len(within)}/{len(matched)}", bounded, flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args=parser.parse_args()
    main(args.archive.resolve(),args.output.resolve(),args.workers)
