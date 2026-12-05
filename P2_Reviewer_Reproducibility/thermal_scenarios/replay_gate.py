"""Re-evaluate the frozen original service-matched catalogue."""
import hashlib,json,sys
from decimal import Decimal
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
sys.path[:0]=[str(root),str(root/'DeCuong_4Bai/P2_sim')]
import mission_rf_budget as b
from mission_rf_boundary_scan import scan_profiles
from mission_rf_fixed_validation import regimes_for
from rf_enclosure import enclose,decimal_bound

def read(path):return json.loads(path.read_bytes())

folder=root/'output/research/P2_MissionRF_BoundaryScan_20261120'
arch=read(folder/'results.json')
case=arch['full']['brake_+200bp']
B=Decimal(str(arch['freeze']['budget']))
p,_=scan_profiles()['brake_+200bp']
phases=regimes_for(p)
tables=b.model()
assert b.array_digest(p)==arch['profiles']['brake_+200bp']['profile_sha256']
anchor_row=case['controllers']['hard_thermal']
def service_matched(r):
    a,t=r['service'],anchor_row['service']
    return all(a[k]['steps']==t[k]['steps'] and a[k]['rms_A']<=min(92.4,1.005*t[k]['rms_A']+.05)
               for k in ['traction','regeneration','idle']) and a['traction']['work_J']>0>a['regeneration']['work_J'] and all(
               abs(a[k]['work_J']-t[k]['work_J'])<=.005*abs(t[k]['work_J']) for k in ['traction','regeneration'])
rows=[r for r in case['catalog'] if service_matched(r)]
unique={}
for r in sorted(rows,key=lambda r:(r['rms_A'],r['peak_bound_C'],r['policy'])):unique.setdefault(r['actions_sha256'],r)
assert len(rows)==15 and len(unique)==5
with np.load(folder/'brake_+200bp_actions.npz') as a:
    actions={b.array_digest(a[k]):a[k] for k in a.files}
cases=read(root/'rf_enclosure_results.json')['cases']
names=('nominal_hard','all_fast','all_slow','mixed_R','mixed_reversed_R')
spec={k:{'tau':cases[k]['local_tau_factors'],'R':cases[k]['local_R_factor']} for k in names}
assert all(v['modulation_factor_10_to_20_s']==1 for k,v in cases.items() if k in names)
protocol=dict(budget=str(B),service='frozen nominal thermal reference, primary 0.5% plus 0.05 A, signed work tolerance 0.5%',scenarios=spec,
              rules='same actions in every scenario; survive replay, terminal and service guards; compare worst per-device outward terminal interval to budget',
              candidates=list(unique),source=hashlib.sha256((folder/'results.json').read_bytes()).hexdigest())
out.mkdir(exist_ok=False,parents=True)
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
def model_plan(action,rs,ts):
    n,mask,service,limits,settled,snap,_,history=b.verify_replay(p,phases,action,tables[0],rs,ts,record_rf=True)
    terminal=b.terminal_check(snap,tables[0],rs)
    plan=None
    if n==b.N and not mask and terminal['pass_terminal']:
        charge=b.FACTOR*b.cooldown_damage(snap)
        plan=b.Plan((),action,service,limits,b.FACTOR*settled,charge,terminal)
    return plan,history,n,mask
anchor,_,_,_=model_plan(actions[anchor_row['actions_sha256']],*tables[1:])
records=[]
for r in unique.values():
    dg=r['actions_sha256']
    if dg in actions:action=actions[dg]
    else:
        plan=b.simulate_plan(tuple(r['policy']),p,phases,*tables)
        action=plan.actions
        assert b.array_digest(action)==dg
    record=dict(digest=dg,policy=r['policy'],rms_A=r['rms_A'],checks={})
    for name, factors in spec.items():
        plan,history,n,mask=model_plan(action,tables[1]*factors['R'],tables[2]*np.array(factors['tau']))
        info=dict(steps=n,mask=mask,service=False)
        if plan is not None:
            if name=='nominal_hard':
                np.testing.assert_allclose(plan.damage,r['RF_per_device'],rtol=2e-13,atol=2e-13)
            bounds,_=enclose(history)
            info.update(service=bool(b.common_service(plan,anchor,.005,.005)),peak_C=float(plan.limits[0]),
                        charge=plan.damage.tolist(),lower=[decimal_bound(lo,False) for lo,hi in bounds],
                        upper=[decimal_bound(hi,True) for lo,hi in bounds])
        record['checks'][name]=info
        print(r['policy'],name,info['service'],max(map(Decimal, info['upper'])) if 'upper' in info else '-',flush=True)
    if all(info['service'] for info in record['checks'].values()):
        record['common_upper']=[str(max(Decimal(row['upper'][j]) for row in record['checks'].values())) for j in range(30)]
        record['common_lower']=[str(max(Decimal(row['lower'][j]) for row in record['checks'].values())) for j in range(30)]
    records.append(record)
(out/'result.json').write_text(json.dumps(records,indent=2))
