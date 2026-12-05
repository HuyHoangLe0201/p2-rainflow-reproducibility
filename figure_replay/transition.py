from pathlib import Path
import json,sys,numpy as np
archive=Path(sys.argv[1]).resolve();base=archive/'DeCuong_4Bai/P2_sim';sys.path.insert(0,str(base))
from mission_rf_budget import DT,model
from mission_rf_boundary_scan import scan_profiles
from mission_rf_fixed_validation import regimes_for
from core import SHIFT,STATES
from viability_helpers import assess_vector
source=(base/'mission_rf_replay.py').read_text().replace('@numba.njit(cache=True)','@numba.njit(cache=False)').replace('block_steps, record_rf):','block_steps, record_rf, width):').replace('(50, 12)','(width, 12)').replace('k % 50','k % width')
ns={};exec(source,ns)
p=scan_profiles()['brake_+200bp'][0];g=regimes_for(p);tables=model();start=round(26.6036/DT)
archive_actions=np.load(archive/'output/research/P2_MissionRF_BoundaryScan_20261120/brake_+200bp_actions.npz')
rows=[]
for name in ('thermal','hard'):
 for ratio in (1,2):
  a=np.repeat(archive_actions[name],ratio); prof=np.repeat(p,ratio,axis=0);phases=np.repeat(g,ratio); dt=DT/ratio;w=50*ratio;k0=start*ratio
  n,f,_,_,_,snap,*_=ns['replay'](prof[:k0],phases[:k0],a[:k0],*tables,dt,k0,False,w)
  assert n==k0 and not f
  cur,old,edges,total,U,MU=snap[:6];delta,phase=snap[-1][:2]
  for k in range(k0,(start+2)*ratio):
   slot=k%w;avail=total-edges[slot]
   mask,cur,delta,e,phase,_,err=assess_vector(a[k],cur,delta,phase,old,avail,prof[k],U,MU,*tables,dt,.15,.2,1.1,150.,277.2,90.,0.)
   assert mask == (16 if ratio==2 and k==2*(start+1) else 0), (name,k,mask)
   old=STATES[a[k]];edges[slot]=e;total=avail+e;ref=prof[k,0]*np.sin(phase+SHIFT)
   rows.append(dict(schedule=name,us=round(dt*1e6),t=round((k+1)*dt,5),ref=ref.tolist(),current=cur.tolist(),maxerr=err,mask=mask))
   print(name,ratio,(k+1)*dt,np.round(ref,1),np.round(cur,1),mask,flush=True)
Path(sys.argv[2]).write_text(json.dumps(rows,indent=2))
