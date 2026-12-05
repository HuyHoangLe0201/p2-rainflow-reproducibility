"""Observe frozen actions on the archived replay, including the selected Peng setting."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

work = Path(sys.argv[2]).resolve()
archive = Path(sys.argv[1]).resolve()
local = archive/'joint_schedule/replay'
engine = archive / 'DeCuong_4Bai/P2_sim'
sys.path[:0] = list(map(str, (archive, engine, archive/'phase_current')))
import peng_ete_benchmark as peng
import run_phase_pair as pair
from stored_manager import cooldown_damage, terminal_check

def read(p):
    return json.loads(p.read_bytes())

raw = (engine/'mission_rf_replay.py').read_bytes()
assert hashlib.sha256(raw).hexdigest() == read(archive/'figures/mission_curves.json')['replay_source_sha256']
src = raw.decode()
for old, new in [
    ('@numba.njit(cache=True)', '@numba.njit(cache=False)'),
    ('    voltage_delta, phase =', '    trace=np.zeros((len(profile),3))\n    voltage_delta, phase ='),
    ('        completed = k + 1','        trace[k,0]=predicted[0]\n        trace[k,1]=reference[0]\n        trace[k,2]=np.max(settled)\n        completed = k + 1'),
    ('4.8), history)', '4.8), history, trace)')]:
    assert src.count(old) == 1
    src=src.replace(old,new)
ns={}
exec(compile(src,'<observed frozen replay>','exec'),ns)

def capture(name,profile,stage,tables,b,actions,record,start,synth):
    key = 'digest' if 'digest' in record else ('actions_sha256' if synth else 'action_sha256')
    assert b.array_digest(actions) == record[key]
    n,failure,service,_,_,snap,_,_,v=ns['replay'](profile,stage,actions,*tables,b.DT,b.BLOCK_STEPS,False)
    assert n==len(profile) and not failure and terminal_check(snap,*tables[:2])['pass_terminal']
    terminal=b.FACTOR*cooldown_damage(snap)
    wanted=next(record[k] for k in ['RF_per_device','rf_per_device','RF_devices'] if k in record)
    np.testing.assert_allclose(terminal,wanted,rtol=2e-13,atol=2e-13)
    np.testing.assert_allclose(np.sqrt(service[:,1].sum()/n),record['rms_A' if synth else 'whole_RMS_A'],rtol=2e-13)
    i=round(start/b.DT)
    period=1/profile[i,3]
    idx=np.arange(i-1,i+round(period/b.DT))
    step=round(.1/b.DT)
    charge=b.FACTOR*v[step-1::step,2]
    assert np.all(np.diff(charge)>=0)
    print(name,'period',period,'terminal',max(terminal),'final settled',charge[-1],flush=True)
    return dict(t=((idx+1)*b.DT).tolist(),ref=v[idx,1].tolist(),current=v[idx,0].tolist(),
                t_rf=(np.arange(len(charge)+1)*step*b.DT).tolist(),rf=np.r_[0,charge].tolist(),
                terminal=max(terminal),digest=record[key])

peng.initialize(archive)
b,profile,stages,tables,kernel,_,_,_,report=peng.BENCH
rows=report['full'][peng.CASE]['controllers']
out={}
with np.load(archive/f'output/research/P2_MissionRF_BoundaryScan_20261120/{peng.CASE}_actions.npz') as w:
    for key,label in [('thermal','hard_thermal'),('soft','soft_RF'),('hard','hard_RF')]:
        out[key]=capture(key,profile,stages,tables,b,w[key],rows[label],24.,True)
        np.testing.assert_allclose(out[key]['rf'],read(archive/'figures/mission_curves.json')['selectors'][label]['settled_charge'],rtol=2e-13)
winner=read(archive/'peng-audit.json')['lowest_tracking_error']
metrics,*_,actions=kernel(profile,np.zeros((1,3)),*tables,trace_stride=b.N,lookahead=True,horizon=5,
                         ete_ratio=winner['ratio'],ete_window=winner['window_samples'],ete_epsilon=winner['epsilon_J'],common_electrical_cost=True)
assert metrics[12]==b.N and metrics[14]==0
actions=actions.astype(np.uint8)
actions[-1]=b.IDLE_VECTOR
out['peng']=capture('peng',profile,stages,tables,b,actions,winner,24.,True)
def save(key,data,budget):
    assert all(row['t']==data['hard']['t'] and row['ref']==data['hard']['ref'] for row in data.values())
    (work/(key+'.json')).write_text(json.dumps(dict(budget=budget,curves=data),allow_nan=False))
save('synthetic',out,report['freeze']['budget'])
previous=archive/'phase_current/replay'
pair.initialise(archive,'holdout',previous/'development/result.json',previous/'budget-lock.json')
_,_,_,profile,stages,tables,_,b,_,_=pair.context
result=read(local/'result.json')
out={}
with np.load(local/'witness_actions.npz') as w:
    for key,row in result['primary']['picks'].items():
        out[key]=capture(key,profile,stages,tables,b,w['primary_'+key],row,25.,False)
save('steady',out,result['budget'])

