"""Run a locked EMU current-envelope duty using the existing 36-policy engine."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(__file__).resolve().parent
LOCK = "c1aea8a8fcf622cbf0784d0daddba970b7f51114facdf32b9dcba357e2f2bd40"


def initialize(archive):
    global engine
    protocol = (SOURCE/"protocol.json").read_bytes()
    assert sha256(protocol).hexdigest() == LOCK
    spec = json.loads(protocol)
    development = (archive/"e464/replay/result.json").read_bytes()
    assert sha256(development).hexdigest() == spec["development_sha256"]
    report = json.loads(development)
    minimum, thermal = (report["picks"][name]["RF_max"] for name in ("minimum","thermal"))
    assert minimum == min(row["RF_max"] for row in report["catalogue"] if row["service_matched"])
    budget = minimum + (thermal-minimum)/2
    lock = json.loads((SOURCE/"budget-lock.json").read_bytes())
    assert lock == dict(protocol_sha256=LOCK,development_sha256=spec["development_sha256"],
                        development_minimum=minimum,development_thermal=thermal,budget=budget)
    spec["budget"] = budget
    trace = SOURCE/"yu-fig3e-current.csv"
    assert sha256(trace.read_bytes()).hexdigest() == spec["trace_sha256"]
    t, lower, upper = np.loadtxt(trace, delimiter=",", skiprows=1).T
    assert [t[0],t[-1]] == spec["source_window_s"]
    np.testing.assert_allclose(np.diff(t),spec["sample_dt_s"])
    active = lower > spec["red_check_threshold_A"]
    paired = active & np.isfinite(upper)
    coverage = paired.sum()/active.sum()
    check_rms_A = np.sqrt(np.mean((lower[paired]-upper[paired])**2))
    check_fraction = check_rms_A/np.sqrt(np.mean(upper[paired]**2))
    assert coverage >= spec["red_check_coverage_min"] and check_fraction <= spec["red_check_error_max"]

    core = archive/"DeCuong_4Bai/P2_sim"
    sys.path[:0] = [str(path) for path in (archive, core, archive/"e464", archive/"madrid_holdout", archive/"locked_rail")]
    import run_e464 as engine
    import run_holdout as replay
    import mission_rf_budget as b
    import mission_rf_glm_followup as duration
    from core_recorded import simulate_recorded

    end = t[-1]-t[0]
    times = np.arange(round((end+spec["rest_s"])/b.DT))*b.DT
    assert b.BLOCK_STEPS*b.DT == 10
    left,right = spec["decisions_s"]
    assert 0 < left < right < end and left%10 == right%10 == 0

    def expand_weights(profile,weights,*tables,**settings):
        expanded = np.repeat(weights,(left//10,(right-left)//10,1),axis=0)
        return simulate_recorded(profile,expanded,*tables,**settings)

    duration.simulate_recorded = expand_weights
    transfer = archive/"rail_transfer/transfer_protocol.json"
    duration.WEIGHTS = tuple(tuple(w) for w in json.loads(transfer.read_bytes())["weights"])
    envelope = np.interp(times,t-t[0],lower,right=0.)
    envelope = np.where(envelope < spec["digitization_floor_A"],0.,envelope)
    taper = np.clip(times/spec["end_taper_s"],0,1)*np.clip((end-times)/spec["end_taper_s"],0,1)
    crest = envelope*taper/np.sqrt(2)
    modulation = spec["modulation"]*np.minimum(crest/spec["modulation_ramp_A"],1.)
    braking = times < end
    profile = np.column_stack((crest,modulation,np.where(braking,spec["power_factor"],1.),
                               np.where(braking,spec["frequency_Hz"],spec["rest_frequency_Hz"])))
    spec["commit_s"] = left
    spec["recorded_s"] = end
    replay.b,replay.duration,replay.spec = b,duration,spec
    replay.model,replay.profile = b.model(),profile
    replay.phases = np.where(braking,1,2).astype(np.int64)
    replay.simulator = simulate_recorded
    replay.meta = dict(protocol_sha256=LOCK, trace_sha256=spec["trace_sha256"],
                       development_budget=lock,dt_s=b.DT,steps=len(profile),decisions_s=spec["decisions_s"],
                       profile_sha256=b.array_digest(profile), source_window_s=spec["source_window_s"],
                       crest_A=float(crest.max()), paired_samples=int(paired.sum()), active_samples=int(active.sum()),
                       envelope_comparison_rms_A=float(check_rms_A), envelope_comparison_rms_relative=float(check_fraction),
                       envelope_mean_bias_A=float(np.mean(lower[paired]-upper[paired])))
    engine.replay = replay


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    archive = args.archive.resolve()
    initialize(archive)
    engine.initialize = initialize
    engine.main(archive,args.output.resolve(),args.workers)
