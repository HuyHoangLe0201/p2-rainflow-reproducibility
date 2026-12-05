from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
root=Path(__file__).resolve().parents[1]/'P2_Reviewer_Reproducibility'
out=Path(sys.argv[1])
expected=json.loads(Path(__file__).with_name('hashes.json').read_bytes())
figs={}
w=[]
def node(x,y,msg,opt=''):
    w.append(rf'\node[{opt}] at ({x:.3f},{y:.3f}) {{{msg}}};')
def path(points,opt):
    w.append(r'\draw['+opt+'] '+' -- '.join(f'({x:.3f},{y:.3f})' for x,y in points)+';')
def seg(x,y,X,Y,opt='rule'):path([(x,y),(X,Y)],opt)
def rect(x,y,X,Y,opt):
    w.append(rf'\path[{opt}] ({x:.3f},{y:.3f}) rectangle ({X:.3f},{Y:.3f});')
colors={'hard':'blue','thermal':'rust','soft':'green','peng':'violet','ref':'black'}
names={'hard':'Hard RF','thermal':'Thermal limit','soft':'Soft RF','peng':'Peng (adapted)','ref':'Reference'}
def mark(x,y,k,r=.88,outline=False):
    c=colors.get(k,k);opt='fill=white,draw='+c if outline else 'fill='+c+',draw=white'
    if k in ('hard','gray','black','blue'):
        shape=f'({x:.3f},{y:.3f}) circle[radius={r:.3f}mm]'
    else:
        vertices={'thermal':[(0,1.25),(-1,-.8),(1,-.8)],'soft':[(-.85,-.85),(.85,-.85),(.85,.85),(-.85,.85)],'peng':[(0,1.2),(.95,0),(0,-1.2),(-.95,0)]}[k]
        shape=' -- '.join(f'({x+a*r:.3f},{y+b*r:.3f})' for a,b in vertices)+' -- cycle'
    w.append(r'\path['+opt+',line width=.45pt] '+shape+';')
def pen(k):return colors[k]+','+{'hard':'line width=1pt','thermal':'line width=.85pt,dashed','soft':'line width=.8pt,dash pattern=on 3pt off 1pt on .6pt off 1pt','peng':'line width=1pt,densely dotted','ref':'line width=.95pt,dash pattern=on 4pt off 1.8pt'}[k]
def head(x,y,t):node(x,y,t,'anchor=west,font=\\sffamily\\small\\bfseries')
def legend(keys,y,xs):
    for k,x in zip(keys,xs):
        seg(x,y,x+6,y,pen(k))
        if k!='ref':mark(x+3,y,k,.75)
        node(x+7.3,y,names[k],'anchor=west')
def finish(tag,h,cap):
    begin=r'''\begin{figure}[pos=!htbp]
\centering
\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize,line cap=round,line join=round,every node/.style={inner sep=.45pt},rule/.style={black!42,line width=.45pt},grid/.style={black!14,line width=.35pt}]
\definecolor{blue}{HTML}{145980}\definecolor{rust}{HTML}{A64D2B}\definecolor{green}{HTML}{167255}\definecolor{violet}{HTML}{724694}
'''
    f=begin+rf'\path[use as bounding box] (0,0) rectangle (154,{h});'+'\n'+'\n'.join(w)+'\n\\end{tikzpicture}\n\\caption{'+cap+'}\\label{fig:'+tag+'}\n\\end{figure}'
    assert hashlib.sha256(f.encode()).hexdigest()==expected[tag], tag
    figs[tag]=f
    (out/f'figure-{len(figs)}.tex').write_text(f,encoding='utf8')
    w.clear()
# One shared temperature state; two distinct memories, two cycle ranges.

head(2,39,'History A');head(84,39,'History B')
for off,peak in [(0,2),(82,1)]:
 x=lambda v:off+10+v
 for y in [0,1,2]:
    seg(x(0),10+10*y,x(57),10+10*y,'grid');node(x(-2),10+10*y,str(y),'anchor=east')
 rect(x(33),10,x(54),33,'fill=black!4')
 pts=[(x(0),10)]+([(x(17),30)] if peak==2 else [])+[(x(33),20)]
 path(pts,'black,line width=1.2pt');path([(x(33),20),(x(54),10)],'black,dashed,line width=.95pt')
 for xx,y in pts+[(x(54),10)]:mark(xx,y,'black',.82)
 seg(x(59),10,x(59),10+10*peak,'<->,black');node(x(60),10+5*peak,str(peak),'anchor=west')
 node(x(33),6,'decision');node(x(54),6,'end')
node(1,21,'Rise (a.u.)','rotate=90')
finish('memory',43,'Pending temperature reversals at a schedule change. The solid trace is the executed history and the dashed trace is the common cooldown. Vertical arrows measure the terminal cycle ranges directly on the temperature scale. Both histories have the same current temperature and zero settled charge at the decision.')
# Closed-loop signal diagram: only the certified continuation drives the inverter.
def box(x,y,X,Y,title,sub):
 rect(x,y,X,Y,'fill=black!3,draw=black!65,line width=.65pt')
 node((x+X)/2,(y+Y)/2+2,title,'font=\\sffamily\\small\\bfseries')
 node((x+X)/2,(y+Y)/2-3.4,sub)
box(1,25,39,40,'Schedule generator','candidate continuation')
box(56,25,99,40,'Supervisor','prefix, domain and budget')
box(118,25,153,40,'Inverter model','one switching block')
box(56,3,99,17,'Backup memory','certified continuation')
seg(39,32.5,56,32.5,'->,black,thick');node(47.5,36,'proposal')
seg(99,32.5,118,32.5,'->,black,thick');node(108.5,36,'applied')
seg(70,25,70,17,'->,black');seg(88,17,88,25,'->,black')
node(67,21,'store','anchor=east');node(90,21,'read','anchor=west')
path([(136,40),(136,50),(77.5,50),(77.5,40)],'->,black')
node(106,53,'State, executed prefix and settled charge')
finish('backup-replacement',57,'Signal flow at a block boundary. A valid proposal replaces the stored backup. If the proposal fails a check or is missing, the supervisor takes the next block from backup memory. The executed actions determine the state and rainflow history returned to the next decision.')

def curves(case):
    d=json.loads((out/(case+'.json')).read_bytes());c=d['curves']
    syn=case=='synthetic';keys=['thermal','soft','hard']+(['peng'] if syn else [])
    ref=np.array(c['hard']['ref'][:51]);tt=np.array(c['hard']['t'][:51]);start=tt[0]
    arr=[np.array(c[k]['current'][:51]) for k in keys]
    spread=np.mean([abs(a-b) for a,b in itertools.combinations([ref]+arr,2)],axis=0)
    j=int(np.argmax([spread[i:i+11].mean() for i in range(41)]))
    H=19+len(keys)*16
    head(2,H+2,'(a) Phase-A tracking');head(81,H+2,'Enlarged error');head(123,H+2,'(b) Rainflow')
    seg(35,H+2,40,H+2,pen('ref'));node(41,H+2,'reference','anchor=west')
    low,high=(-480,480) if syn else (-550,-40)
    for n,(k,vals) in enumerate(zip(keys,arr)):
        y=H-17-16*n;Y=lambda v:y+13*(v-low)/(high-low);E=lambda v:y+6.5+v*.060
        node(1,y+6.5,names[k].replace(' (adapted)',''),'anchor=west')
        rect(24+j*.96,y,24+(j+10)*.96,y+13,'fill=black!6')
        seg(24,y,72,y,'grid');seg(81,E(0),110,E(0),'black!50,dashed')
        path([(24+.96*i,Y(v)) for i,v in enumerate(vals)],colors[k]+',line width=.83pt')
        path([(24+.96*i,Y(v)) for i,v in enumerate(ref)],'black,dashed,line width=.58pt')
        path([(81+2.9*i,E(vals[j+i]-ref[j+i])) for i in range(11)],colors[k]+',line width=.84pt')
        if n==0:
            for v in ([-400,400] if syn else [-500,-100]):node(23,Y(v),str(v),'anchor=east,font=\\sffamily\\scriptsize')
            for v in [-100,100]:node(80,E(v),str(v),'anchor=east,font=\\sffamily\\scriptsize')
        row=c[k];T=row['t_rf'][-1];rf=np.array(row['rf'])/d['budget'];R=lambda v:y+v*10.5
        if n==0:
            for value in [0,1]:node(121,R(value),str(int(100*value)),r'anchor=east,font=\sffamily\scriptsize')
        seg(122,R(1),153,R(1),'black!65,dashed')
        path([(122+23*t/T,R(v)) for t,v in zip(row['t_rf'],rf)],colors[k]+',line width=.85pt')
        seg(147,y,147,y+13,'black!32,densely dotted')
        mark(151,R(row['terminal']/d['budget']),k,1.05)
    for x,label in [(24,'0'),(48,'5'),(72,'10'),(81,f'{j*.2:.1f}'),(110,f'{(j+10)*.2:.1f}'),(122,'0'),(145,f'{T:g}'),(152,'Final')]:node(x,13,label)
    node(48,7,f'ms from {start:g} s');node(96,7,'ms');node(134,7,'Mission time (s)')
    node(48,H-2.5,'Current (A)');node(96,H-2.5,'Current minus ref. (A)');node(138,H-2.5,r'\% of budget')
    cap=('Synthetic braking duty. The Peng row uses the adapted pooled selection. ' if syn else 'Steady motoring replay under the fitted and scaled bench command. The library was refined on this record. ')
    cap+='Each row shows one selected schedule against the same command. The central strip enlarges the shaded 2~ms interval of greatest mean pairwise separation. Scales are shared down each column. The right column compares settled device charge with the budget; the separate symbol includes final cooldown and open-cycle settlement.'
    finish('mission-curves' if syn else 'phase-service-map',H+4,cap)
curves('synthetic')
# Scatter with explicit eligible area and true budget-to-tracking response.
read=lambda p:json.loads(p.read_bytes())
sweep=read(root/'peng-benchmark.json'); ref=sweep['reference']['hard_thermal']
expanded=read(root/'expanded_results.json')['catalogue']

ph=['traction','regeneration','idle']
baseE=[ref['service'][p]['rms_A'] for p in ph]; baseW=[ref['service'][p]['work_J'] for p in ph[:2]]
def matched(es,ws):
 return all(e<=min(92.4,1.005*b+.05) for e,b in zip(es,baseE)) and ws[0]>0>ws[1] and all(abs(w-b)<=.005*abs(b) for w,b in zip(ws,baseW))
def row(dig,err,peak,vec,source):
 assert len(vec)==30
 return dict(id=dig,rms=err,peak=peak,total=sum(vec),rf=max(vec),source=source,devices=vec)
synth=[]
for p in expanded:
 if matched([p['service'][k]['rms_A'] for k in ph],[p['service'][k]['work_J'] for k in ph[:2]]):
  assert p['terminal']['pass_terminal']
  synth.append(row(p['actions_sha256'],p['rms_A'],p['peak_bound_C'],p['RF_per_device'],'Original family'))
for p in sweep['runs']:
 if p['ratio']>0 and p['shared_guards'] and p.get('terminal_pass') and matched(p['phase_rms_A'],p['signed_work_J']):
  assert p['service_pass'] and p['replay_steps']==150000
  synth.append(row(p['digest'],p['rms_A'],p['peak_bound_C'],p['rf_per_device'],'Peng'))
B=sweep['budget']
rank=sorted({p['id']:p for p in synth}.values(),key=lambda p:p['rms'])
assert len(rank)==20 and sum(r['rf']<=B for r in rank)==14
assert [p['source'] for p in rank[:3]]==['Original family','Peng','Original family']
assert rank[0]['rf']>B and all(r['rf']<=B for r in rank[1:3])
ref=sweep['reference'];assert rank[0]['id']==ref['hard_thermal']['actions_sha256'] and rank[2]['id']==ref['hard_RF']['actions_sha256']

# The selected sequence is the leftmost marker in the admissible region.
X=lambda ma:18+1.55*ma
Y=lambda margin:14+101*(margin+.229)
left,right=18,147
bottom,top=14,61
zero=Y(0)
rect(left,bottom,right,zero,'fill=blue!6')
for tick in [0,20,40,60,80]:
    x=X(tick)
    seg(x,bottom,x,top,'grid')
    node(x,10,str(tick))
for tick in [-.2,-.1,0,.1,.2]:
    y=Y(tick)
    seg(left,y,right,y,'black!65,dashed' if tick==0 else 'grid')
    node(16,y,f'{tick:.1f}' if tick else '0','anchor=east')
seg(left,bottom,right,bottom)
node(83,4,'Extra RMS current error relative to the best tracker (mA)')
node(1,38,'Terminal charge minus budget','rotate=90')
node(145,zero+1.2,'Budget limit','anchor=south east')
node(145,zero-1.2,'Admissible','anchor=north east')
def xrank(row):return X(1000*(row['rms']-rank[0]['rms']))
def yrank(row):return Y(row['rf']-B)
for row in rank[3:]:
    mark(xrank(row),yrank(row),'peng' if row['source']=='Peng' else 'black',.87,True)
x0,y0=xrank(rank[0]),yrank(rank[0])
mark(x0,y0,'thermal',1.17)
node(x0+3,y0+1.2,'Best tracker: rejected','anchor=south west')
x1,y1=xrank(rank[1]),yrank(rank[1])
x2,y2=xrank(rank[2]),yrank(rank[2])
mark(x1,y1,'peng',1.48)
mark(x2,y2,'hard',1.05)
path([(x1-1,y1+1),(x1-4,26),(x1-4,32)],'violet,line width=.5pt')
node(x1-5,33,r'\textbf{Peng selected}','anchor=south west,text=violet')
path([(x2+.5,y2-1),(x2+4,16.5),(x2+16,16.5)],'blue,line width=.5pt')
node(x2+17,16.5,'Original hard-budget selection','anchor=west,text=blue')
mark(40,65,'black',.87,True);node(42,65,'Original generator','anchor=west')
mark(87,65,'peng',.95,True);node(89,65,'Adapted Peng','anchor=west')
finish('poolmap',69,'Schedule selection in the pooled benchmark. Each marker denotes a distinct service-matched sequence. The zero line separates the 14 budget-admissible sequences from the 6 rejected sequences. Moving left improves tracking. The selected Peng schedule is the leftmost point in the shaded region.')

# Headroom after the componentwise worst of both declared outcomes.
data=read(root/'followup_20261126/two_outcomes/results.json')
C=np.array(data['initial_settled_RF']);V=np.array(data['V_per_device']);total=C+V
np.testing.assert_allclose(total,np.maximum(*[o['RF'] for o in data['outcomes']]))
margin=data['budget']-total
assert margin.argmin()==29 and np.all(margin>0)
np.testing.assert_allclose(margin.min(),data['minimum_device_margin'])
devs=[r'$T_1$',r'$T_2$',r'$T_3$',r'$T_4$',r'$D_1$',r'$D_2$',r'$D_3$',r'$D_4$',r'$D_{cU}$',r'$D_{cL}$']
positions=[20,66,112]
Y=lambda j:61-5*j
rect(6,Y(9)-2.5,149,Y(9)+2.5,'fill=blue!7')
for j,label in enumerate(devs):node(15,Y(j),label,'anchor=east')
for phase,left in enumerate(positions):
    X=lambda value:left+value*5.8
    head(left,68,'Phase '+'ABC'[phase])
    for tick in [0,2,4,6]:
        x=X(tick)
        seg(x,13,x,63,'black!60' if tick==0 else 'grid')
        node(x,9,str(tick))
    for j,m in enumerate(margin[phase*10:phase*10+10]):
        y=Y(j);critical=(phase==2 and j==9)
        seg(left,y,X(m),y,'blue,line width=1pt' if critical else 'black!40,line width=.55pt')
        mark(X(m),y,'hard' if critical else 'black',1.07 if critical else .76,not critical)
        if critical:node(X(m)+2.3,y,r'\textbf{0.1487}','anchor=west,text=blue')
node(84,3,'Budget remaining after the worst outcome (charge units)')
finish('common',72,'Budget remaining with one common backup. For every device the margin is its budget minus the settled charge and the larger remaining charge across the two prescribed outcomes. Zero marks budget exhaustion. The lower clamping diode in phase C has the smallest margin. $T$ denotes a transistor, $D$ an associated diode, and $D_{cU}$ and $D_{cL}$ the upper and lower clamping diodes.')
curves('steady')
data=json.loads((out/'transition.json').read_bytes())
ticks=[26.6037,26.6038,26.6039,26.6040];x=[14,54,94,134]
Y=lambda v:12+.085*v
head(2,62,'Phase-C current at brake release')
legend(['ref','thermal','hard'],62,[68,95,127])
rect(54,Y(277.2),134,Y(450),'fill=black!7')
for v in [0,200,400]:
    seg(14,Y(v),134,Y(v),'grid');node(12,Y(v),str(v),'anchor=east')
node(4,31,'Current (A)','rotate=90')
seg(54,12,54,Y(450),'black!55,densely dotted');seg(134,12,134,Y(450),'black!55,densely dotted')
seg(54,Y(277.2),134,Y(277.2),'black,dashed')
node(55,Y(277.2)+1,'Limit 277.2 A','anchor=south west')
node(93,Y(435),'Above tracking limit')
for k in ['thermal','hard']:
    rows=[next(r for r in data if r['schedule']==k and r['us']==100 and r['t']==t) for t in ticks]
    for i,r in enumerate(rows):
        assert i<2 or abs(r['current'][2]-r['maxerr'])<1e-7
    vals=[r['current'][2] for r in rows]
    path(list(zip(x[:3],map(Y,vals[:3]))),colors[k]+(',dashed' if k=='thermal' else '')+',line width=.85pt')
    seg(x[2],Y(vals[2]),x[3],Y(vals[3]),colors[k]+',densely dotted,line width=.78pt')
    for i,v in enumerate(vals):mark(x[i],Y(v),k,1.13,outline=(i==3))
    node(96 if k=='thermal' else 93,Y(vals[2])+(1.1 if k=='thermal' else -1.3),f'{vals[2]:.1f}',('anchor=south west' if k=='thermal' else 'anchor=north east'))
    node(136,Y(vals[-1]),f'{vals[-1]:.1f}','anchor=west')
refs=[r['ref'][2] for r in rows]
path([(14,Y(refs[0])),(54,Y(refs[1])),(54,Y(0)),(134,Y(0))],pen('ref'))
for xx,t in zip(x,[-100,0,100,200]):node(xx,8,str(t))
node(54,53,'Release');node(94,53,'Half-step');node(134,53,'Next boundary')
node(77,2,r'Time from brake release ($\mu$s)')
finish('sampling',66,'Why the 100~$\\mu$s check fails. At release the phase-C command drops to zero while both simulated currents remain positive. At the half-step both exceed the upper tracking limit. Phase C gives the largest absolute phase error at both post-release samples. Dotted segments lead to diagnostic endpoint samples (open markers). Lines guide the eye between samples.')

assert list(figs)==list(expected)
pages=[f.replace('[pos=!htbp]','[p]') for f in figs.values()]
tex=r'\documentclass[10pt]{article}\usepackage[a4paper,margin=21mm]{geometry}\usepackage{tikz}\usepackage{amsmath}\begin{document}'+'\n'
tex+=('\n'+r'\clearpage'+'\n').join(pages)+'\n'+r'\end{document}'
(out/'seven_figures.tex').write_text(tex,encoding='utf8')
print('All seven figure sources match the verified benchmark.')
