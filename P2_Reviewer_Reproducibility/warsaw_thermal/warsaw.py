"""Lock and evaluate the Warsaw two-level SiC case-temperature benchmark."""

from argparse import ArgumentParser
from hashlib import md5, sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.optimize import nnls
from scipy.signal import lfilter


HERE = Path(__file__).resolve().parent
MODULES = ("U1","U2","V1","V2","W1","W2")


def digest(data):
    return sha256(data).hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def read_input(path,spec):
    raw = path.read_bytes()
    assert md5(raw).hexdigest()==spec["raw_md5"]
    with ZipFile(BytesIO(raw)) as z:
        csv = z.read("Mission profile/fr06final.csv").decode("utf-8-sig")
        book = load_workbook(BytesIO(z.read("Mission profile/fr06final_temperature.xlsx")),read_only=True,data_only=True)
        data = list(book.active.values)
        rawfig = loadmat(BytesIO(z.read("Mission profile/speed_torq.fig")),simplify_cells=True)["hgS_070000"]
        hallbook = load_workbook(BytesIO(z.read("Mission profile/Mereni_hala_final.xlsx")),
                                 read_only=True,data_only=True)
        hall = np.array([(row[0],row[1],row[9]) for row in hallbook.active.iter_rows(
            min_row=6,max_row=30631,min_col=4,max_col=13,values_only=True)],dtype=float)

    header = csv.splitlines()[0].split(";")
    def col(name):
        return header.index("0x301:"+name)-1

    controller = np.loadtxt(BytesIO(csv.encode()),delimiter=";",skiprows=1,usecols=range(1,len(header)))
    clocks = [line.split(";")[0] for line in csv.splitlines()[1:]]
    seconds = np.array([3600*int(t[:2])+60*int(t[3:5])+int(t[6:8]) for t in clocks])
    electrical_time = seconds-seconds[0]
    np.testing.assert_array_equal(electrical_time,np.arange(len(controller)))
    labels = data[0]
    temperatures = np.array([row[1:32] for row in data[1:]],dtype=float)
    span = (data[-1][0]-data[1][0]).total_seconds()
    thermal_time = (np.arange(len(temperatures))-38)*span/len(temperatures)

    def interpolate(selected):
        index = [j-1 for j in selected]
        average = np.mean(temperatures[:,index],axis=1)
        assert np.all(np.isfinite(average))
        return np.interp(electrical_time,thermal_time,average)

    module = np.column_stack([interpolate([j for j,name in enumerate(labels) if name and
                                           str(name).split(" - ")[-1].startswith(key+"T")])
                              for key in MODULES])
    coolant = interpolate([25,27])
    speed = controller[:,col("rpm_mech")]
    torque = controller[:,col("torque")]
    voltage = controller[:,[col(f"U{phase}_ef") for phase in "abc"]]
    current = controller[:,[col(f"I{phase}_ef") for phase in "abc"]]
    bus = controller[:,col("u_dc")]
    is_moving = np.abs(speed)>spec["active_rpm"]
    departures = np.flatnonzero(is_moving & ~np.r_[False,is_moving[:-1]])
    assert len(departures)==6
    boundaries = np.r_[departures[-2:]-10,len(electrical_time)-1]
    active = is_moving | (np.abs(torque)>spec["active_torque_Nm"])
    shaft = torque*speed*np.pi/30
    return dict(temp=module,coolant=coolant,bus=bus,voltage=voltage,current=current,speed=speed,active=active,
                shaft=shaft,bounds=boundaries,departures=departures,speed_figure=rawfig,hall=hall)


def score(trace,spec,rainflow):
    scale,power = spec["temperature_normalization_K"],spec["exponent"]
    return np.array([sum(n*(r/scale)**power for r,_,n,_,_ in rainflow.extract_cycles(channel))
                     for channel in trace.T])


def empirical(r,f):
    rmse = np.sqrt(np.mean((r-f)**2,axis=0))
    pe = f.max(axis=0)-r.max(axis=0)
    return dict(RMSE_C=rmse.tolist(),peak_residual_C=pe.tolist(),
                worst_RMSE_C=float(rmse.max()),worst_abs_peak_residual_C=float(np.max(np.abs(pe))))


def layer(input_signal,tau):
    a = np.exp(-1/tau)
    return lfilter([0,1-a],[1,-a],input_signal,axis=0)


def energy_inputs(data,switch_fraction=1.):
    measured = data["current"]/1000*data["active"][:,None]
    return measured**2, measured*(data["bus"][:,None]/1500)*switch_fraction


def regress(data,spec):
    stop = data["bounds"][0]
    squared,switched = energy_inputs(data)
    y = data["temp"][:stop]-data["coolant"][:stop,None]
    normalized_t = np.arange(stop)
    branches = {tau:(layer(squared[:stop],tau),layer(switched[:stop],tau)) for tau in
                set(spec["thermal_fast_tau_grid_s"]+spec["thermal_slow_tau_grid_s"])}
    best = None
    for f,s in product(spec["thermal_fast_tau_grid_s"],spec["thermal_slow_tau_grid_s"]):
        if f>=s:
            continue
        weights, residual = [],0.
        for module in range(len(MODULES)):
            col=module//2
            inputs=np.column_stack([b[:,col] for b in branches[f]+branches[s]]+
                                  [np.ones(stop),np.exp(-normalized_t/s)])
            gains,error=nnls(inputs,y[:,module])
            weights.append(gains)
            residual+=error**2
        fit=(residual,f,s,np.array(weights))
        if best is None or fit[:3]<best[:3]:
            best=fit
    error,f,s,coeff=best
    return dict(fast_s=f,slow_s=s,coefficients=coeff.tolist(),development_RMSE_C=np.sqrt(error/y.size))


def predict(data,fitted,switch_fraction=1.,initialize_at=None):
    squared,switched=energy_inputs(data,switch_fraction)
    f,s=fitted["fast_s"],fitted["slow_s"]
    t=np.arange(len(squared))
    columns=[layer(x,tau)[:,np.repeat(np.arange(3),2)] for tau in (f,s) for x in (squared,switched)]
    gains=np.array(fitted["coefficients"])
    case = data["coolant"][:,None]+gains[:,4]+np.exp(-t[:,None]/s)*gains[:,5]
    for k,col in enumerate(columns):
        case+=col*gains[:,k]
    if initialize_at is not None:
        bias=data["temp"][initialize_at]-case[initialize_at]
        case[initialize_at:]+=np.exp(-(t[initialize_at:]-initialize_at)[:,None]/s)*bias
    return case


def chart_lines(node):
    if isinstance(node,dict):
        if "XData" in node and "YData" in node:
            yield node
        for item in node.values():
            yield from chart_lines(item)
    if isinstance(node,list):
        for item in node:
            yield from chart_lines(item)


def compare_electrical(data,spec):
    wtime=np.arange(len(data["speed"]))
    ref=np.abs(data["speed"])
    s=next(row for row in chart_lines(data["speed_figure"]) if row.get("DisplayName")=="speed[rpm]")
    x,y=map(np.asarray,(s["XData"],s["YData"]))
    hall=data["hall"]
    assert len(hall)==len(x) and np.all(np.isfinite(hall))
    np.testing.assert_allclose(hall[:,2],y,rtol=1e-11,atol=1e-9)
    train=(wtime>=30)&(wtime<=data["bounds"][0]-30)
    shifts=np.arange(-30,30.01,.1)
    delta=min(shifts,key=lambda offset:np.mean((np.interp(wtime[train]+offset,x,np.abs(y))-ref[train])**2))
    evaluation=(wtime>=data["bounds"][1])&(wtime+delta<=x[-1])&(wtime+delta>=x[0])
    spd=np.interp(wtime[evaluation]+delta,x,np.abs(y))
    voltage=data["bus"][evaluation]
    channels={}
    for index,key in enumerate(("PS51-20U1:XU04","PS51-20U1:XU24")):
        u=np.interp(wtime[evaluation]+delta,x,hall[:,index])
        channels[key]=float(np.sqrt(np.mean((u-voltage)**2)))
    speed_rms=float(np.sqrt(np.mean((spd-ref[evaluation])**2)))
    check=spec["electrical_check"]
    return dict(clock_offset_s=float(delta),compared_samples=int(np.count_nonzero(evaluation)),
                speed_RMSE_rpm=speed_rms,bus_RMSE_V=channels,
                passes=bool(channels and speed_rms<=check["speed_RMSE_rpm"] and max(channels.values())<=check["dc_RMSE_V"]))


def pwm_metrics(data):
    theta = np.arange(48)*2*np.pi/48
    phase = theta[None,:,None]+np.array([0.,-2*np.pi/3,2*np.pi/3])
    voltage,current=data["voltage"],data["current"]
    apparent=np.sum(voltage*current,axis=1)
    pf=np.clip(np.divide(data["shaft"],apparent,out=np.zeros_like(apparent),where=apparent>1.),-1,1)
    v=np.sqrt(2)*voltage[:,None,:]*np.sin(phase+np.arccos(pf)[:,None,None])
    i=np.sqrt(2)*current[:,None,:]*np.sin(phase)
    v=np.where(data["active"][:,None,None],v,0.)
    bus=data["bus"][:,None,None]
    min_v,max_v=v.min(axis=2,keepdims=True),v.max(axis=2,keepdims=True)
    assert np.max((max_v-min_v)/bus)<=1
    centered=-(max_v+min_v)/2
    at_min=np.take_along_axis(np.abs(i),v.argmin(axis=2)[:,:,None],axis=2)
    at_max=np.take_along_axis(np.abs(i),v.argmax(axis=2)[:,:,None],axis=2)
    clamped=np.where(at_max>=at_min,bus/2-max_v,-bus/2-min_v)

    def ripple(common):
        duty=np.clip(.5+(v+common)/bus,0,1)
        achieved=bus*(duty-duty.mean(axis=2,keepdims=True))
        requested=v-v.mean(axis=2,keepdims=True)
        np.testing.assert_allclose(achieved,requested,rtol=1e-12,atol=5e-12)
        duration_3d=np.zeros_like(duty[:,:,:1])
        turn=(1-duty)/2
        events=np.sort(np.concatenate([duration_3d,turn,1-turn,1+duration_3d],axis=2),axis=2)
        widths=np.diff(events,axis=2)
        midpoint=(events[:,:,1:]+events[:,:,:-1])/2
        states=((midpoint[:,:,:,None]>=turn[:,:,None,:])&
                (midpoint[:,:,:,None]<=1-turn[:,:,None,:])).astype(float)
        slopes=bus[:,:,:,None]*(states-states.mean(axis=3,keepdims=True))-requested[:,:,None,:]
        integrated=np.concatenate([np.zeros_like(slopes[:,:,:1,:]),
                                   np.cumsum(slopes*widths[:,:,:,None],axis=2)],axis=2)
        integrated-=np.sum((integrated[:,:,1:,:]+integrated[:,:,:-1,:])*widths[:,:,:,None]/2,axis=2,keepdims=True)
        a,b=integrated[:,:,:-1,:],integrated[:,:,1:,:]
        square=np.sum((a*a+a*b+b*b)*widths[:,:,:,None]/3,axis=2).mean(axis=1)
        switched=(np.abs(i)*((duty>1e-12)&(duty<1-1e-12))).sum(axis=1)
        reference=np.abs(i).sum(axis=1)
        factor=np.divide(switched,reference,out=np.ones_like(reference),where=reference>0)
        return square,factor

    q0,_=ripple(centered)
    q1,switching_fraction=ripple(clamped)
    return q0,q1,switching_fraction


def fit_lock(raw,output,spec,rf):
    a,b,c=map(int,raw["bounds"])
    fitted=regress(raw,spec)
    training=raw["temp"][:b+1]
    budget=score(raw["temp"][a:b+1],spec,rf)
    assert np.all(budget>0)
    locked=dict(protocol_sha256=digest((HERE/"warsaw_protocol.json").read_bytes()),
                source_bounds_s=[a,b,c],fit=fitted,budget=budget.tolist(),
                case_temperature_screen_C=(training.max(axis=0)+spec["peak_case_allowance_K"]).tolist(),
                reference_initial_C=raw["temp"][b].tolist())
    dump(output,locked)
    print(json.dumps(locked,indent=2))


def evaluate(raw,locked,spec,rf,output):
    from stored_manager import Certificate,StoredManager

    a,b,c=locked["source_bounds_s"]
    assert [a,b,c]==raw["bounds"].tolist()
    np.testing.assert_array_equal(raw["temp"][b],locked["reference_initial_C"])
    q0,q1,clamped_switching=pwm_metrics(raw)
    fr=spec["clamped_carrier_fractions"]
    budget=np.array(locked["budget"])
    ceiling=np.array(locked["case_temperature_screen_C"])
    fit=locked["fit"]
    start=spec["commit_s"]
    second=spec["missing_s"]
    size=c-b+1
    power=raw["shaft"][b:c+1]
    threshold=spec["service_power_threshold_W"]
    phase_masks=(power>threshold,power<-threshold)
    work=np.array([power[m].sum() for m in phase_masks])

    def candidate(policy):
        action=np.repeat(policy,(start,second-start,size-second))
        mixture=np.array(fr)[action][:,None]
        factor=np.ones_like(raw["current"])
        factor[b:c+1]+=mixture*(clamped_switching[b:c+1]-1)
        temp=predict(raw,fit,factor,initialize_at=b)[b:c+1]
        charge=score(temp,spec,rf)
        var=(1-mixture)*q0[b:c+1]+mixture*q1[b:c+1]
        rms=np.array([np.sqrt(var[mask].mean()) for mask in phase_masks])
        peak=temp.max(axis=0)
        row=dict(policy=list(policy),rms_proxy=rms.tolist(),mse=float(var.mean()),shaft_work_J=work.tolist(),
                 charge=charge.tolist(),max_budget_ratio=float(np.max(charge/budget)),
                 peak_case_C=peak.tolist(),within_peak=bool(np.all(peak<=ceiling)),
                 within_budget=bool(np.all(charge<=budget)),hash=digest(action.astype(np.int64).tobytes()))
        return row,action,temp

    trials=[candidate((0,i,j)) for i,j in product(range(len(fr)),repeat=2)]
    viable=[x for x in trials if x[0]["within_peak"]]
    def tracking(entry):
        return entry[0]["mse"],max(entry[0]["peak_case_C"]),entry[0]["policy"]
    thermal=min(viable,key=tracking,default=None)
    matched=[]
    for row,action,temp in trials:
        feasible=False
        if thermal is not None and row["within_peak"]:
            tau=spec["relative_service_tolerance"]
            feasible=bool(np.all(np.asarray(row["rms_proxy"])<=(1+tau)*np.array(thermal[0]["rms_proxy"]))
                          and np.all(np.abs(np.asarray(row["shaft_work_J"])-work)<=tau*np.abs(work)))
        row["service_matched"]=feasible
        if feasible:
            matched.append((row,action,temp))
    passing=[x for x in matched if x[0]["within_budget"]]
    qref=float(q0[a:b].mean())
    soft=min(matched,key=lambda e:(e[0]["mse"]/qref+e[0]["max_budget_ratio"],*tracking(e)),default=None)
    hard=min(passing,key=tracking,default=None)
    chosen={k:v for k,v in (("thermal",thermal),("soft",soft),("hard",hard)) if v is not None}
    witness={k:v[1] for k,v in chosen.items()}

    profile_hash=digest(np.column_stack([raw[k] for k in ("voltage","current","bus","coolant","shaft")])[b:c+1].tobytes())
    model_hash=digest(json.dumps(locked,sort_keys=True).encode())

    def cert(entry,label,valid=True):
        return Certificate(entry[1],profile_hash,model_hash,valid,label)
    outage=dict(status="refused_initialization",executed_steps=0,distinct_update=False)
    if hard is None:
        if thermal is not None:
            try:
                StoredManager(cert(thermal,"no backup",False))
            except ValueError:
                pass
            else:
                raise AssertionError("Admitted uncertified plan")
    else:
        alternate=min((x for x in passing if np.any(x[1][start:second]!=hard[1][start:second])),
                      key=lambda x:x[0]["max_budget_ratio"],default=None)
        saved=cert(hard,"selected")
        manager=StoredManager(cert(alternate,"initial") if alternate is not None else saved)
        actions=[]
        for k in range(size):
            if k==start:
                if alternate is not None:
                    assert manager.replace(saved)
                else:
                    assert not manager.replace(None)
            if k==second:
                assert not manager.replace(None)
                assert manager.events[-1]["backup_after"]==saved.digest()
            actions.append(manager.next_action())
        np.testing.assert_array_equal(actions,hard[1])
        recalc=candidate(tuple(actions[k] for k in (0,start,second)))
        np.testing.assert_array_equal(recalc[2],hard[2])
        assert hard[0]["within_peak"] and hard[0]["within_budget"] and hard[0]["service_matched"]
        witness["executed"]=np.asarray(actions)
        outage=dict(status="completed",distinct_update=alternate is not None,executed_steps=len(actions),
                    events=manager.events,max_budget_ratio=hard[0]["max_budget_ratio"])
        if alternate is not None:
            witness["initial"]=alternate[1]
            outage["initial_policy"]=alternate[0]["policy"]
            outage["first_difference_step"]=int(np.flatnonzero(alternate[1]!=hard[1])[0])

    baseline_ref=predict(raw,fit,initialize_at=a)[a:b+1]
    baseline_held=trials[0][2]
    checks=dict(reference=empirical(raw["temp"][a:b+1],baseline_ref),
                holdout=empirical(raw["temp"][b:c+1],baseline_held))
    tol=spec["thermal_check"]
    for check in checks.values():
        check["passes"]=check["worst_RMSE_C"]<=tol["maximum_module_rmse_C"] and check["worst_abs_peak_residual_C"]<=tol["maximum_module_absolute_peak_residual_C"]
    checks["holdout"]["measured_charge"]=score(raw["temp"][b:c+1],spec,rf).tolist()
    checks["holdout"]["modeled_centered_charge"]=score(baseline_held,spec,rf).tolist()
    result=dict(locked=locked,attempted=len(trials),case_peak_pass=len(viable),service_matched=len(matched),within_budget=len(passing),
                decision=("refuse" if hard is None else "retain" if hard[0]["hash"]==thermal[0]["hash"] else "change"),
                selected={k:v[0] for k,v in chosen.items()},dropout=outage,thermal_check=checks,
                electrical_check=compare_electrical(raw,spec),catalogue=[x[0] for x in trials])
    output.mkdir(exist_ok=False)
    dump(output/"result.json",result)
    np.savez_compressed(output/"actions.npz",**witness)
    print(json.dumps({k:result[k] for k in ("decision","service_matched","within_budget","thermal_check","electrical_check","dropout")},indent=2))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("raw",type=Path)
    parser.add_argument("lock",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    sys.path[:0]=[str(args.archive.resolve()/"DeCuong_4Bai/P2_sim"/p) for p in ("vendor",".")]
    import rainflow
    spec=json.loads((HERE/"warsaw_protocol.json").read_bytes())
    raw=read_input(args.raw,spec)
    if args.output is None:
        if args.lock.exists():
            raise FileExistsError(args.lock)
        fit_lock(raw,args.lock,spec,rainflow)
    else:
        locked=json.loads(args.lock.read_bytes())
        assert locked["protocol_sha256"]==digest((HERE/"warsaw_protocol.json").read_bytes())
        evaluate(raw,locked,spec,rainflow,args.output)
