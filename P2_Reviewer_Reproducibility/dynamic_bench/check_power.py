"""Compare forced model motor-port energy with the published motor-power curve."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_dynamic as drive


def compare(archive, trace_path, result_path):
    drive.initialize(archive,trace_path)
    spec,base,_,simulate,profile,phases,model,meta = drive.ctx
    from core import PATH, STATES

    result = json.loads((result_path/"result.json").read_bytes())
    assert result["profile_sha256"]==meta["profile_sha256"]
    lut = model[0]
    nominal_phase_voltage = spec["rated_model_modulation"]*spec["dc_V"]/np.sqrt(3.)
    scale = (1.5*nominal_phase_voltage*spec["active_pf_magnitude"]*spec["rated_model_crest_A"]
             /(1000*spec["bench_motor_rating_kW"]))
    cache = {}
    comparison = {}
    with np.load(result_path/"actions.npz",allow_pickle=False) as witness:
        for name in ("thermal","hard","soft"):
            if name not in result["picks"]:
                continue
            sequence = witness[name]
            digest = base.array_digest(sequence)
            assert digest==result["picks"][name]["actions_sha256"]
            if digest not in cache:
                metrics,_,trace,_,_,_,_ = simulate(
                    profile,np.zeros((1,3)),*model,trace_stride=1,forced_actions=sequence.astype(np.int64))
                assert len(trace)==len(profile) and metrics[12]==len(profile) and not metrics[14]
                post = trace[:,1:4]
                previous = np.vstack((np.zeros((1,3)),post[:-1]))
                midpoint = (post+previous)/2
                neutral_old = np.r_[0.,trace[:-1,7]]
                levels = STATES[sequence]
                ideal = (spec["dc_V"]/2)*levels + .5*neutral_old[:,None]*np.abs(levels)
                magnitude = np.minimum(1200,(np.abs(previous)+.5).astype(np.int64))
                paths = PATH[(previous<0).astype(np.int64),levels+1]
                drops = lut[(paths>=4).astype(np.int64),magnitude[:,:,None]].sum(axis=2)
                phase_voltage = ideal - np.where(previous>=0,drops,-drops)
                phase_voltage -= phase_voltage.mean(axis=1,keepdims=True)
                ac_power = np.einsum("ij,ij->i",phase_voltage,midpoint)
                values = {}
                for index, phase in enumerate(drive.PHASES):
                    modeled_Wh = float(ac_power[phases==index].sum()*base.DT/(3600*scale))
                    measured_Wh = meta["measured_electrical_check"][phase]["motor_AC_Wh"]
                    values[phase] = dict(model_motor_AC_Wh=modeled_Wh,reported_motor_AC_Wh=measured_Wh,
                                         relative_to_reported=(modeled_Wh-measured_Wh)/abs(measured_Wh))
                cache[digest] = dict(actions_sha256=digest,values=values)
            comparison[name]=cache[digest]
    return dict(bench_to_benchmark_nominal_power_gain=float(scale),comparison=comparison)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("trace",type=Path)
    parser.add_argument("result_directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    audit=compare(args.archive.resolve(),args.trace.resolve(),args.result_directory.resolve())
    args.output.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8",newline="\n")
