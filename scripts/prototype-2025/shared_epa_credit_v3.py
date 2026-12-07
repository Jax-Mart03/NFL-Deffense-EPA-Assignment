"""
Shared EPA credit v3 - fixes the Team bucket from v2 (run shared_epa_credit_v2.py first; it writes v2_state.pkl).

Step 1  Snap-weighted allocation: every piece of EPA that nobody was credited for is handed to that team's players in the
        relevant position group, weighted by their defensive snaps in that game.
Step 2  Participation allocation: the same pieces are handed to the defenders actually on the field for that play
        (nflverse participation data), equal weight within the position group.
Group split for each piece type is the empirical split of the credited pieces of that type (league-wide); run pieces go to the
layer they belong to (DL layer, LB layer, DB layer).
Then: split-half reliability for every version, and empirical-Bayes shrinkage toward position averages.
"""
import pandas as pd, numpy as np, pickle, warnings, glob
warnings.filterwarnings('ignore')
import os
WORK=os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()   # everything is read from / written to the script's folder
DATA=os.path.join(WORK,'nflverse_data'); os.makedirs(DATA,exist_ok=True)
def _download(url,dest):
    """urllib with certifi certificates if available (fixes the macOS python.org SSL error); falls back to curl, which uses the system certificates"""
    import ssl, shutil, urllib.request, subprocess
    try:
        try:
            import certifi; ctx=ssl.create_default_context(cafile=certifi.where())
        except ImportError: ctx=ssl.create_default_context()
        with urllib.request.urlopen(url,context=ctx) as r, open(dest,'wb') as f: shutil.copyfileobj(r,f)
    except Exception as e:
        print('  python download failed (',type(e).__name__,') - trying curl')
        subprocess.run(['curl','-L','--fail','-o',dest,url],check=True)
def get(fname,url):
    """download an nflverse file once and cache it next to the script"""
    path=os.path.join(DATA,fname)
    if not os.path.exists(path):
        print('downloading',fname,'...'); _download(url,path+'.part'); os.replace(path+'.part',path)   # atomic: a failed download never leaves a half file
    return path
SEASON=2025
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
STATE=os.path.join(WORK,'v2_state.pkl')
if not os.path.exists(STATE):                       # run v2 first if it has not been run yet (any file in this folder with 'v2' in its name)
    import runpy
    v2=[f for f in glob.glob(os.path.join(WORK,'*.py')) if 'v2' in os.path.basename(f).lower()]
    if not v2: raise SystemExit('Put the v2 script in the same folder as this one (or run it first); it creates v2_state.pkl.')
    print('running',os.path.basename(v2[0]),'first (takes a few minutes)...'); runpy.run_path(v2[0],run_name='v2_inline')
st=pickle.load(open(STATE,'rb'))
C,UN,L,d,POS,NGS,NAME,PFR,edge=[st[k] for k in ['C','UN','L','d','POS','NGS','NAME','PFR','edge']]
pool=st['pool']; MIN_SNAPS=100
sn=pd.read_csv(get(f'snap_counts_{SEASON}.csv',BASE+f'snap_counts/snap_counts_{SEASON}.csv'))
part=pd.read_csv(get(f'participation_{SEASON}.csv',BASE+f'pbp_participation/pbp_participation_{SEASON}.csv'),low_memory=False,usecols=['nflverse_game_id','play_id','defense_players'])
DLpos={'DE','DT','NT','DL'}; LBpos={'OLB','ILB','MLB','LB'}
def pgroup(pid):
    pos=POS.get(pid)
    if pos is None: return None
    if NGS.get(pid)=='EDGE' or pid in edge: return 'DL'
    if pos in DLpos: return 'DL'
    if pos in LBpos: return 'LB'
    if pos=='CB': return 'CB'
    if pos in('S','FS','SS','DB','SAF'): return 'S'
    return None

# ---- group shares per piece type (empirical, from credited pieces) ----
sh={}
for pt,g in C.groupby('ptype'):
    a=g.assign(a=g.credit.abs()).groupby('pg').a.sum(); sh[pt]=(a/a.sum()).to_dict()
dbs=sh['runTk2']; z=dbs.get('CB',0)+dbs.get('S',0)
fixed={'runDL':{'DL':1.0},'runLB':{'LB':1.0},'runTk0':{'DL':1.0},'runTk1':{'LB':1.0},'runTk2':{'CB':dbs.get('CB',0)/z,'S':dbs.get('S',0)/z}}
GS={pt:(fixed[pt] if pt in fixed else sh[pt]) for pt in UN.ptype.unique()}
print({k:{g:round(v,2) for g,v in x.items()} for k,x in GS.items()})

# ---- rosters from snap counts ----
sn=sn[sn.game_type=='REG'].copy(); inv={v:k for k,v in PFR.items() if isinstance(v,str)}
sn['pid']=sn.pfr_player_id.map(inv); sn=sn[sn.pid.notna()&(sn.defense_snaps>0)].copy(); sn['pg']=sn.pid.map(pgroup); sn=sn[sn.pg.notna()]
sn['week']=sn.game_id.str.split('_').str[1].astype(int)
roster={k:g for k,g in sn.groupby(['game_id','team'])}
print('UN team codes missing from roster:',len(set(zip(UN.game,UN.team))-set(roster.keys())))

# ---- step 1: snap-weighted ----
agg=UN.groupby(['game','team','ptype']).amt.sum().reset_index()
r1=[]; left1=0.0
for rw in agg.itertuples(index=False):
    ro=roster.get((rw.game,rw.team))
    for pgp,share in GS[rw.ptype].items():
        amt=rw.amt*share
        m=ro[ro.pg==pgp] if ro is not None else None
        if m is None or len(m)==0 or m.defense_snaps.sum()<=0: left1+=amt; continue
        for pid,w in zip(m.pid,m.defense_snaps): r1.append((pid,rw.game,amt*w/m.defense_snaps.sum(),rw.ptype))
C1=pd.DataFrame(r1,columns=['pid','game','credit','ptype'])

# ---- step 2: participation ----
on={}
need=set(zip(UN.game,UN.play))
for g,p,dp in zip(part.nflverse_game_id,part.play_id,part.defense_players):
    if (g,p) in need and isinstance(dp,str): on[(g,p)]=[(x,pgroup(x)) for x in dp.split(';')]
r2=[]; left2=0.0; nopart=0
for rw in UN.itertuples(index=False):
    pl_=on.get((rw.game,rw.play))
    if pl_ is None: nopart+=1
    for pgp,share in GS[rw.ptype].items():
        amt=rw.amt*share
        m=[x for x,gx in pl_ if gx==pgp] if pl_ else []
        if not m:
            # fall back to the snap-weighted allocation for that game when the play has no participation row
            ro=roster.get((rw.game,rw.team)); mm=ro[ro.pg==pgp] if ro is not None else None
            if mm is None or len(mm)==0: left2+=amt; continue
            for pid,w in zip(mm.pid,mm.defense_snaps): r2.append((pid,rw.game,amt*w/mm.defense_snaps.sum(),rw.ptype))
            continue
        for pid in m: r2.append((pid,rw.game,amt/len(m),rw.ptype))
C2=pd.DataFrame(r2,columns=['pid','game','credit','ptype'])
print('plays without participation row:',nopart,'of',len(UN))
V={'v2 credited only':C[['pid','game','credit']],
   'v3a + snap-weighted':pd.concat([C[['pid','game','credit']],C1[['pid','game','credit']]]),
   'v3b + on-field (participation)':pd.concat([C[['pid','game','credit']],C2[['pid','game','credit']]])}
left={'v2 credited only':pool-C.credit.sum(),'v3a + snap-weighted':left1,'v3b + on-field (participation)':left2}
for k,v in V.items(): print(f'{k:34s} players {v.credit.sum():9.1f}  team bucket {left[k]:9.1f}  check {pool-v.credit.sum()-left[k]:.6f}')

# ---- reliability ----
pgm=sn[['pid','game_id','week','team','pg','defense_snaps']].rename(columns={'game_id':'game'})
cnt=L.assign(n=L.solo+L.ast+L.tfl+L.sack+L.qb_hit+L.pd+L.int_).groupby(['pid','game']).n.sum().rename('credit').reset_index()
def reliability(cred,label,minsnap=150):
    x=pgm.merge(cred.groupby(['pid','game']).credit.sum().reset_index(),on=['pid','game'],how='left').fillna({'credit':0})
    x['half']=np.where(x.week%2==1,'odd','even')
    h=x.groupby(['pid','pg','half']).agg(c=('credit','sum'),s=('defense_snaps','sum')).unstack('half')
    h.columns=[f'{a}_{b}' for a,b in h.columns]; h=h.reset_index().dropna()
    h=h[(h.s_odd>=minsnap)&(h.s_even>=minsnap)].copy()
    h['ro']=100*h.c_odd/h.s_odd; h['re']=100*h.c_even/h.s_even
    tm=x.groupby('pid').apply(lambda g:g.groupby('team').defense_snaps.sum().idxmax()).rename('team'); h=h.merge(tm,on='pid')
    rows=[]
    for g_,e in h.groupby('pg'):
        r=np.corrcoef(e.ro,e.re)[0,1]
        e=e.copy(); e['ro']-=e.groupby('team').ro.transform('mean'); e['re']-=e.groupby('team').re.transform('mean')
        cnts=h[h.pg==g_].groupby('team').size(); keep=h[h.pg==g_].team.map(cnts)>=2
        ee=e[keep.values]; rw=np.corrcoef(ee.ro,ee.re)[0,1] if len(ee)>5 else np.nan
        rows.append((label,g_,len(e),r,2*r/(1+r),rw,2*rw/(1+rw)))
    return rows
rel=[]
for k,v in V.items(): rel+=reliability(v,k)
rel+=reliability(cnt,'Plain event count (tackles+sacks+hits+PD+INT)')
R=pd.DataFrame(rel,columns=['Version','Pos Group','Players','Split-half r','Spearman-Brown','Within-team r','Within-team SB'])
pd.set_option('display.width',200); print(R.round(2).to_string())
pickle.dump(dict(V=V,left=left,R=R,GS=GS,pgm=pgm,pool=pool,C1=C1,C2=C2),open(os.path.join(WORK,'v3_state.pkl'),'wb'))

# =====================================================================================
# Step 4: ridge adjusted plus-minus (RAPM) on participation data - no credit bucket, effects estimated directly
# =====================================================================================
from scipy import sparse
from sklearn.linear_model import Ridge
dd=d[d.epa.notna()].copy()
pm=dict(zip(zip(part.nflverse_game_id,part.play_id),part.defense_players))
dd['dp']=[pm.get((g,p)) for g,p in zip(dd.game_id,dd.play_id)]; dd=dd[dd.dp.apply(lambda x:isinstance(x,str))].reset_index(drop=True)
dd['wk']=dd.game_id.str.split('_').str[1].astype(int)
pids=sorted({x for s_ in dd.dp for x in s_.split(';')}); ix={p:i for i,p in enumerate(pids)}
rows,colsx=[],[]
for i,s_ in enumerate(dd.dp):
    for x in s_.split(';'): rows.append(i); colsx.append(ix[x])
X=sparse.csr_matrix((np.ones(len(rows)),(rows,colsx)),shape=(len(dd),len(pids)))
# context + offense-team controls (OLS), then ridge on the residual
cx=np.c_[(dd.play_type=='pass'),(dd.down==2),(dd.down==3),(dd.down==4),dd.ydstogo.clip(upper=20)/10,dd.yardline_100/50,dd.shotgun.fillna(0),pd.get_dummies(dd.posteam).values].astype(float)
A=np.c_[np.ones(len(dd)),cx]; bb,*_=np.linalg.lstsq(A,dd.y.values,rcond=None); dd['yr']=dd.y.values-A@bb
def fit(mask,alpha):
    m=Ridge(alpha=alpha,fit_intercept=True,solver='sparse_cg',max_iter=2000).fit(X[mask],dd.yr.values[mask]); return m
odd=(dd.wk%2==1).values
best=None
for a in [800,1600,3200,6400,12800,25600]:
    pr1=fit(odd,a).predict(X[~odd]); pr2=fit(~odd,a).predict(X[odd])
    r2=1-((dd.yr.values[~odd]-pr1)**2).sum()/((dd.yr.values[~odd]-dd.yr.values[odd].mean())**2).sum()
    r2b=1-((dd.yr.values[odd]-pr2)**2).sum()/((dd.yr.values[odd]-dd.yr.values[~odd].mean())**2).sum()
    print('alpha',a,'out-of-sample R2',round((r2+r2b)/2*100,3),'%')
    if best is None or (r2+r2b)/2>best[1]: best=(a,(r2+r2b)/2)
ALPHA=best[0]; print('chosen alpha',ALPHA)
co_odd=pd.Series(fit(odd,ALPHA).coef_,index=pids); co_even=pd.Series(fit(~odd,ALPHA).coef_,index=pids); co_all=pd.Series(fit(np.ones(len(dd),bool),ALPHA).coef_,index=pids)
# reliability of RAPM across halves (same qualification rule as before)
hh=pgm.assign(half=np.where(pgm.week%2==1,'odd','even')).groupby(['pid','pg','half']).defense_snaps.sum().unstack('half').reset_index().dropna()
hh=hh[(hh.odd>=150)&(hh.even>=150)].copy(); hh['ro']=co_odd.reindex(hh.pid).values*100; hh['re']=co_even.reindex(hh.pid).values*100
tm=pgm.groupby('pid').apply(lambda g:g.groupby('team').defense_snaps.sum().idxmax()).rename('team'); hh=hh.merge(tm,on='pid')
rr=[]
for g_,e in hh.groupby('pg'):
    r=np.corrcoef(e.ro,e.re)[0,1]; e=e.copy(); e['ro']-=e.groupby('team').ro.transform('mean'); e['re']-=e.groupby('team').re.transform('mean')
    k=hh[hh.pg==g_].team.map(hh[hh.pg==g_].groupby('team').size())>=2; ee=e[k.values]; rw=np.corrcoef(ee.ro,ee.re)[0,1]
    rr.append(('RAPM (ridge, participation)',g_,len(e),r,2*r/(1+r),rw,2*rw/(1+rw)))
R4=pd.DataFrame(rr,columns=R.columns); print(R4.round(2).to_string())
R=pd.concat([R,R4],ignore_index=True)
nplays=pd.Series(np.asarray(X.sum(axis=0)).ravel(),index=pids)
pickle.dump(dict(V=V,left=left,R=R,GS=GS,pgm=pgm,pool=pool,co_all=co_all,nplays=nplays,ALPHA=ALPHA),open(os.path.join(WORK,'v3_state.pkl'),'wb'))

# =====================================================================================
# Shrinkage toward position average + workbook
# =====================================================================================
def eb(cred,minsnap=MIN_SNAPS):
    x=pgm.merge(cred.groupby(['pid','game']).credit.sum().reset_index(),on=['pid','game'],how='left').fillna({'credit':0})
    rows=[]
    for pid,g in x.groupby('pid'):
        S=g.defense_snaps.sum()
        if S<minsnap or len(g)<3: continue
        r=g.credit.sum()/S; res=g.credit-r*g.defense_snaps; G=len(g)
        rows.append((pid,g.pg.iloc[0],S,r*100,(G/(G-1))*(res**2).sum()/S**2*1e4))
    E=pd.DataFrame(rows,columns=['pid','pg','snaps','x','v']); par={}
    for g_,e in E.groupby('pg'):
        w=1/e.v; mu=(w*e.x).sum()/w.sum(); Q=(w*(e.x-mu)**2).sum(); k=len(e)
        t2=max(0.0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); w2=1/(e.v+t2); par[g_]=((w2*e.x).sum()/w2.sum(),t2)
    E['mu']=E.pg.map(lambda g:par[g][0]); E['t2']=E.pg.map(lambda g:par[g][1]); E['B']=E.t2/(E.t2+E.v)
    E['dev']=E.B*(E.x-E.mu); E['sd']=np.sqrt(E.B*E.v); E['lo']=E.dev-1.2816*E.sd; E['hi']=E.dev+1.2816*E.sd; E['tot']=E.dev*E.snaps/100
    return E.set_index('pid'),par
E2,par2=eb(V['v2 credited only']); E3,par3=eb(V['v3b + on-field (participation)'])
snp=pgm.groupby('pid').agg(snaps=('defense_snaps','sum'),pg=('pg','first'),team=('team',lambda s:s.mode().iloc[0]))
def per100(cred): return (cred.groupby('pid').credit.sum()/snp.snaps*100).reindex(snp.index).fillna(0)
cntp=(cnt.groupby('pid').credit.sum()/snp.snaps*100).reindex(snp.index).fillna(0)
P=snp.copy(); P['Player']=[NAME.get(p,p) for p in P.index]; P['Pos']=[POS.get(p) for p in P.index]
P=P[P.snaps>=MIN_SNAPS]
P['Credit/100 (credited only)']=per100(V['v2 credited only']); P['Credit/100 (+snap-weighted)']=per100(V['v3a + snap-weighted']); P['Credit/100 (+on-field)']=per100(V['v3b + on-field (participation)'])
P['Plain events/100']=cntp
P['v2 EPA over pos avg (shrunk)']=E2.tot.reindex(P.index); P['v3 EPA over pos avg (shrunk)']=E3.tot.reindex(P.index)
P['v3 vs pos avg /100 (shrunk)']=E3.dev.reindex(P.index); P['80% Low']=E3.lo.reindex(P.index); P['80% High']=E3.hi.reindex(P.index); P['Shrink weight (B)']=E3.B.reindex(P.index)
P['RAPM /100 snaps']=co_all.reindex(P.index)*100; P['RAPM total EPA']=co_all.reindex(P.index)*nplays.reindex(P.index)
P=P.rename(columns={'snaps':'Def Snaps','pg':'Pos Group','team':'Team'})
P=P[['Player','Team','Pos','Pos Group','Def Snaps','Plain events/100','Credit/100 (credited only)','Credit/100 (+snap-weighted)','Credit/100 (+on-field)','v2 EPA over pos avg (shrunk)','v3 EPA over pos avg (shrunk)','v3 vs pos avg /100 (shrunk)','80% Low','80% High','Shrink weight (B)','RAPM /100 snaps','RAPM total EPA']]
P=P.sort_values('v3 EPA over pos avg (shrunk)',ascending=False,na_position='last')
P.to_pickle(os.path.join(WORK,'P3.pkl'))
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as CL
hf=Font(name='Arial',size=10,bold=True,color='FFFFFF'); hfill=PatternFill('solid',fgColor='1F3864'); bf=Font(name='Arial',size=10)
wb=Workbook(); ws=wb.active; ws.title='Player Value'
ws.append(list(P.columns))
for c in ws[1]: c.font=hf; c.fill=hfill; c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
ws.row_dimensions[1].height=54
for row in P.itertuples(index=False): ws.append([None if (isinstance(v,float) and np.isnan(v)) else (float(v) if isinstance(v,np.floating) else (int(v) if isinstance(v,np.integer) else v)) for v in row])
for j,cn in enumerate(P.columns,1):
    ws.column_dimensions[CL(j)].width=22 if cn=='Player' else 13
    for r in range(2,ws.max_row+1):
        c=ws.cell(r,j); c.font=bf
        if cn=='Def Snaps': c.number_format='#,##0'
        elif j>5: c.number_format='0.00'
ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
def sheet(name,df,notes=None,fmt='0.00'):
    s=wb.create_sheet(name); s.append(list(df.columns))
    for c in s[1]: c.font=hf; c.fill=hfill; c.alignment=Alignment(horizontal='center',wrap_text=True)
    for row in df.itertuples(index=False): s.append([float(v) if isinstance(v,(np.floating,float)) else (int(v) if isinstance(v,np.integer) else v) for v in row])
    for r in s.iter_rows(min_row=2):
        for c in r:
            c.font=bf
            if isinstance(c.value,float): c.number_format=fmt
    for j in range(1,len(df.columns)+1): s.column_dimensions[CL(j)].width=46 if j==1 else 16
    s.row_dimensions[1].height=32; return s
cons=pd.DataFrame([(k,pool,V[k].credit.sum(),left[k],pool-V[k].credit.sum()-left[k]) for k in V],columns=['Version','Pool (def-view EPA)','Credited to players','Team bucket','Check (pool - players - team)'])
sheet('Conservation',cons,fmt='0.0')
sheet('Reliability',R.round(3),fmt='0.00')
nt=wb.create_sheet('Notes')
notes=[('Shared EPA credit v3 - Team bucket allocation and reliability test',''),
('What was done','Step 1: leftover (uncredited) EPA pieces from v2 were allocated to the team\'s players in the relevant position group, weighted by game snaps. Step 2: the same pieces were allocated to the defenders on the field for that play (nflverse participation). Step 4: a ridge plus-minus model (RAPM) on the same participation data, with context and offense-team controls. Step 3 (target-defender assignment) needs charting/tracking data that is not in these files.'),
('Group split of each piece','Empirical share of credited pieces of that type league-wide (e.g. pass-rush leftover: DL 79%, LB 13%, S 5%, CB 3%). Run pieces go to the layer they belong to (DL, LB or DB layer). These shares are an assumption: they describe who tends to be credited, not who was responsible on the uncredited plays.'),
('Conservation','Players + Team bucket = pool in every version. The v3 bucket is about 0 by construction, so the EPA is accounted for but the allocated part is a shared estimate, not individual evidence.'),
('Reliability test','Odd-week vs even-week credit per 100 snaps, players with 150+ snaps in each half; Spearman-Brown projects to a full season. Within-team version removes the team-by-position mean in each half to strip out team quality. Results are on the Reliability tab.'),
('Reading the result','Allocating the Team bucket did not make player credit meaningfully more reliable. For CB and S a plain count of tackles, sacks, hits, PD and INT per 100 snaps was more reliable than any EPA-credit version. DL is similar across methods. LB credit is somewhat better than plain counts. RAPM explains very little play-level EPA out of sample and its within-team reliability is low, so it is a cross-check rather than a replacement.'),
('Recommendation','Use the shrunk credit values for DL and LB. For CB and S, lean on the shrinkage intervals and treat ranks as rough; consider blending with event rates. Reliability is not validity: a stable number can still measure the wrong thing, so the next test is year-over-year and against an outside benchmark.')]
for r,(a,b) in enumerate(notes,1):
    nt.cell(r,1,a).font=Font(name='Arial',size=12 if r==1 else 10,bold=True); nt.cell(r,1).alignment=Alignment(vertical='top')
    if b: c=nt.cell(r,2,b); c.font=bf; c.alignment=Alignment(wrap_text=True,vertical='top')
nt.column_dimensions['A'].width=28; nt.column_dimensions['B'].width=120
wb.save(os.path.join(WORK,'League_Player_Value_2025_v3.xlsx')); print('saved',len(P))
print(R.round(2).to_string())
