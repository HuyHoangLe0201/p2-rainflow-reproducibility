"""Reconstruct the model DC exchange for the archived E464 witnesses."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import run_e464 as case


def audit(archive, results):
    case.initialize(archive)
    replay = case.replay
    from core import STATES

    out, cached = {}, {}
    with np.load(results/"witness_actions.npz",allow_pickle=False) as traces:
        for key in traces.files:
            sequence = traces[key]
            digest = replay.b.array_digest(sequence)
            if digest not in cached:
                metrics, _, trace, _, _, _, _ = replay.simulator(
                    replay.profile, np.zeros((1,3)), *replay.model, trace_stride=1,
                    forced_actions=sequence.astype(np.int64))
                assert len(trace) == len(sequence) and metrics[12] == len(sequence) and not metrics[14]
                post = trace[:,1:4]
                midpoint = (post + np.vstack((np.zeros((1,3)),post[:-1]))) / 2
                neutral = np.r_[0.,trace[:-1,7]]
                levels = STATES[sequence]
                poles = (replay.spec["dc_V"]/2)*levels + .5*neutral[:,None]*np.abs(levels)
                bridge = np.einsum("ij,ij->",poles,midpoint)*replay.b.DT
                energy = float(-(bridge+metrics[8])*replay.meta["benchmark_groups"]/3.6e6)
                cached[digest] = dict(model_dc_kWh=energy, actions_sha256=digest,
                                      relative_to_tapered=energy/replay.meta["tapered_reference_kWh"]-1,
                                      relative_to_red_trace=energy/replay.meta["red_integral_kWh"]-1)
            out[key] = cached[digest]
    return out


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(audit(args.archive.resolve(),args.results.resolve()),indent=2)+"\n",
                           encoding="utf-8",newline="\n")
