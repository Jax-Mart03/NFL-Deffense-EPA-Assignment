"""
Pass-rush value for EDGE and interior DL (IDL) - multi-season metric, validity tests and contract screen.
Default seasons 2021-2025, regular season, nflverse data (+ Over The Cap contracts through nflverse).

What it does
 1. Metric: pass-rush value = sack credit x w_sack + non-sack QB-hit credit x w_hit, per 100 PASS-RUSH SNAPS (dropbacks the player was on the field for,
    from nflverse participation). The two weights are league-average EPA values estimated by regression with down/distance/field-position/shotgun controls.
    Shrunk toward the EDGE / IDL group mean with empirical Bayes (variance from game-level data).
 2. Stability: year-over-year and split-half reliability, same-team vs changed-team, against the unweighted sacks+hits per pass snap baseline.
 3. Validity: does last year's player value predict next year's TEAM pass-rush results once the roster has changed?
    (lineup strength = next-season pass-snap-weighted average of each DL player's PRIOR-season shrunk value; compared with the team's own prior-season result)
 4. Contract screen: joins cap hit by season (Over The Cap via nflverse), flags rookie deals, fits a veteran pay line (cap % vs value) per group,
    and lists value above / below that line for 2025.
Usage:  python3 shared_epa_credit_passrush.py            (2021-2025)
        python3 shared_epa_credit_passrush.py 2023 2024 2025
Needs:  pip install pandas numpy openpyxl pyarrow     (pyarrow reads the contracts file)
Run it in the same folder as the earlier scripts to reuse the downloaded nflverse_data folder.
Output: Pass_Rush_Value_EDGE_IDL.xlsx and pass_rush_player_seasons.csv
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
SEASONS=[int(a) for a in sys.argv[1:]] or [2021,2022,2023,2024,2025]
MIN_PASS=150; YOY_PASS=300; HALF_PASS=100; SCREEN_YEAR=SEASONS[-1]
WORK=os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA=os.path.join(WORK,'nflverse_data'); CACHE=os.path.join(WORK,'cache'); os.makedirs(DATA,exist_ok=True); os.makedirs(CACHE,exist_ok=True)
def _download(url,dest):
    import ssl, shutil, urllib.request, subprocess
    try:
        try:
            import certifi; ctx=ssl.create_default_context(cafile=certifi.where())
        except ImportError: ctx=ssl.create_default_context()
        with urllib.request.urlopen(url,context=ctx) as r, open(dest,'wb') as f: shutil.copyfileobj(r,f)
    except Exception as e:
        print('  python download failed (',type(e).__name__,') - trying curl'); subprocess.run(['curl','-L','--fail','-o',dest,url],check=True)
def get(fname,url):
    path=os.path.join(DATA,fname)
    if not os.path.exists(path): print('downloading',fname,'...'); _download(url,path+'.part'); os.replace(path+'.part',path)
    return path

# ---------------- players and contracts ----------------
pl=pd.read_csv(get('players.csv',BASE+'players/players.csv'),usecols=['gsis_id','display_name','position','ngs_position'])
POS=dict(zip(pl.gsis_id,pl.position)); NGS=dict(zip(pl.gsis_id,pl.ngs_position)); NAME=dict(zip(pl.gsis_id,pl.display_name))
try: con=pd.read_parquet(get('historical_contracts.parquet',BASE+'contracts/historical_contracts.parquet'))
except ImportError: raise SystemExit('The contracts file is parquet: run   pip install pyarrow   and try again.')
con=con[con.gsis_id.notna()].sort_values('year_signed'); LAST=con.groupby('gsis_id').tail(1).set_index('gsis_id')
OTCPOS=LAST.position.to_dict(); DRAFT=LAST.draft_year.to_dict()
CAP={}; CTYPES={}
for gid,row in LAST.iterrows():
    sh=row['season_history']; ch=row['contract_history']
    CAP[gid]={int(x['year']):(x['cap_number'],x['cap_percent']) for x in (sh if sh is not None else []) if x.get('year') and str(x['year']).isdigit()}
    CTYPES[gid]=[(x.get('year_signed'),x.get('yrs'),x.get('contract_type'),x.get('apy')) for x in (ch if ch is not None else [])]
def contract_info(gid,season):
    """contract covering the season (latest signed): (type, APY in $M). APY is used as the price because the season cap hit is a partial-year number for in-season moves."""
    best=None
    for ys,yrs,ct,apy in CTYPES.get(gid,[]):
        if ys is None or pd.isna(ys): continue
        yrs=3 if (yrs is None or pd.isna(yrs)) else yrs
        if ys<=season<ys+yrs and (best is None or ys>=best[0]): best=(ys,ct,apy)
    return (best[1],best[2]) if best else (None,None)
_caps={}
for gid,d_ in CAP.items():
    for y,(cn,cp) in d_.items():
        if cp and cp>0.02 and cn and cn>0: _caps.setdefault(y,[]).append(cn/cp)
LEAGUE_CAP={y:float(np.median(v)) for y,v in _caps.items()}      # league cap in $M implied by the cap % column
def dl_group(pid):
    o=OTCPOS.get(pid)
    if o=='ED': return 'EDGE'
    if o=='IDL': return 'IDL'
    n=NGS.get(pid); p=POS.get(pid)
    if n=='EDGE': return 'EDGE'
    if n=='INTERIOR_LINE': return 'IDL'
    if p=='DE': return 'EDGE'
    if p in('DT','NT','DL'): return 'IDL'
    return None

# ---------------- per season ----------------
def process_season(season):
    cache_path=os.path.join(CACHE,f'passrush_{season}.pkl')
    if os.path.exists(cache_path): print(season,'(cached)'); return pickle.load(open(cache_path,'rb'))
    print(f'=== {season}: loading')
    pbp=pd.read_csv(get(f'pbp_{season}.csv.gz',BASE+f'pbp/play_by_play_{season}.csv.gz'),low_memory=False)
    part=pd.read_csv(get(f'participation_{season}.csv',BASE+f'pbp_participation/pbp_participation_{season}.csv'),low_memory=False,usecols=['nflverse_game_id','play_id','defense_players'])
    P=pbp[(pbp.season_type=='REG')&(pbp.play_type=='pass')&pbp.epa.notna()].copy().reset_index(drop=True); P['y']=-P.epa; del pbp
    # credits: sacks (half sacks 0.5) and QB hits on non-sack plays
    parts=[]
    for c,w in [('sack_player_id',1.0),('half_sack_1_player_id',0.5),('half_sack_2_player_id',0.5)]:
        x=P[['game_id',c]].dropna(); x.columns=['game','pid']; x['sack_e']=w; x['hit_e']=0.0; parts.append(x)
    for c in ['qb_hit_1_player_id','qb_hit_2_player_id']:
        x=P.loc[P.sack!=1,['game_id',c]].dropna(); x.columns=['game','pid']; x['sack_e']=0.0; x['hit_e']=1.0; parts.append(x)
    cr=pd.concat(parts).groupby(['pid','game'])[['sack_e','hit_e']].sum().reset_index()
    # pass-rush snaps (dropbacks on the field) for DL players, from participation
    on={(g,p):dp for g,p,dp in zip(part.nflverse_game_id,part.play_id,part.defense_players) if isinstance(dp,str)}
    cnt={}; have=0
    for g,p,t in zip(P.game_id,P.play_id,P.defteam):
        dp=on.get((g,p))
        if dp is None: continue
        have+=1
        for x in dp.split(';'):
            if dl_group(x): cnt[(x,g,t)]=cnt.get((x,g,t),0)+1
    S=pd.DataFrame([(a,b,c,n) for (a,b,c),n in cnt.items()],columns=['pid','game','team','pass_snaps'])
    gcs=S.merge(cr,on=['pid','game'],how='left').fillna({'sack_e':0,'hit_e':0}); gcs['group']=gcs.pid.map(dl_group); gcs['week']=gcs.game.str.split('_').str[1].astype(int)
    tm=P.groupby('defteam').agg(dropbacks=('y','size'),sacks=('sack',lambda s:(s==1).sum()),y_sum=('y','sum')).reset_index().rename(columns={'defteam':'team'})
    tm['hits']=P[(P.qb_hit==1)&(P.sack!=1)].groupby('defteam').size().reindex(tm.team).fillna(0).values
    reg=pd.DataFrame(dict(y=P.y,f_sack=(P.sack==1).astype(float),f_hit=((P.qb_hit==1)&(P.sack!=1)).astype(float),c_d2=(P.down==2).astype(float),c_d3=(P.down==3).astype(float),
        c_d4=(P.down==4).astype(float),c_dist=P.ydstogo.clip(upper=20)/10,c_yl=P.yardline_100/50,c_sg=P.shotgun.fillna(0)))
    res=dict(season=season,gcs=gcs,team=tm,reg=reg,coverage=have/len(P)); pickle.dump(res,open(cache_path,'wb'))
    print(f'  done {season}: {len(P)} dropbacks, participation on {have/len(P):.1%}, {gcs.pid.nunique()} DL players'); return res
R=[process_season(s) for s in SEASONS]

# ---------------- weights ----------------
D=pd.concat([r['reg'] for r in R],ignore_index=True); X=np.c_[np.ones(len(D)),D.drop(columns='y').values]; b,*_=np.linalg.lstsq(X,D.y.values,rcond=None)
WS,WH=b[1],b[2]; print(f'pass-rush weights (EPA per event): sack {WS:.3f}, QB hit {WH:.3f}')

# ---------------- shrinkage, reliability ----------------
def eb(cg,minx):
    x=cg.copy(); rows=[]
    for pid,g in x.groupby('pid'):
        S=g.snaps.sum()
        if S<minx or len(g)<3: continue
        r=g.credit.sum()/S; res=g.credit-r*g.snaps; G=len(g); rows.append((pid,g.group.iloc[0],S,r*100,(G/(G-1))*(res**2).sum()/S**2*1e4))
    E=pd.DataFrame(rows,columns=['pid','group','snaps','x','v']); par={}
    # variance floor: sacks/hits are rare, so a player with no events in his games would get variance 0 (infinite weight); floor at half the group's typical variance x snaps
    vbar=E.assign(c=E.v*E.snaps).groupby('group').c.transform('median'); E['v']=np.maximum(E.v,0.5*vbar/E.snaps)
    for g_,e in E.groupby('group'):
        w=1/e.v; mu=(w*e.x).sum()/w.sum(); Q=(w*(e.x-mu)**2).sum(); k=len(e); t2=max(0.0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); w2=1/(e.v+t2); par[g_]=((w2*e.x).sum()/w2.sum(),t2,k)
    E['mu']=E.group.map(lambda g:par[g][0]); E['t2']=E.group.map(lambda g:par[g][1]); E['B']=E.t2/(E.t2+E.v)
    E['dev']=E.B*(E.x-E.mu); E['sd']=np.sqrt(E.B*E.v); E['lo']=E.dev-1.2816*E.sd; E['hi']=E.dev+1.2816*E.sd; E['tot']=E.dev*E.snaps/100
    return E.set_index('pid'),par
def split_half(cg,label):
    x=cg.copy(); x['half']=np.where(x.week%2==1,'odd','even')
    h=x.groupby(['pid','group','half']).agg(c=('credit','sum'),s=('snaps','sum')).unstack('half'); h.columns=[f'{a}_{b}' for a,b in h.columns]
    h=h.reset_index().dropna(); h=h[(h.s_odd>=HALF_PASS)&(h.s_even>=HALF_PASS)].copy(); h['ro']=100*h.c_odd/h.s_odd; h['re']=100*h.c_even/h.s_even; rows=[]
    for g_,e in h.groupby('group'):
        r=np.corrcoef(e.ro,e.re)[0,1]; rows.append((label,g_,len(e),r,2*r/(1+r)))
    return rows
PSs=[]; SHs=[]; PRM=[]; PSN=[]
for r in R:
    g=r['gcs'].rename(columns={'pass_snaps':'snaps'}); g['credit']=WS*g.sack_e+WH*g.hit_e; g['plain']=g.sack_e+g.hit_e
    E,par=eb(g[['pid','group','week','snaps','credit']],MIN_PASS)
    tmz=g.groupby(['pid','team']).snaps.sum().reset_index().sort_values('snaps').groupby('pid').tail(1).set_index('pid').team
    a=g.groupby('pid').agg(snaps=('snaps','sum'),sack=('sack_e','sum'),hit=('hit_e','sum'),val=('credit','sum'),plain=('plain','sum'),group=('group','first')); a['team']=tmz
    a['rush_100']=a.val/a.snaps*100; a['plain_100']=a.plain/a.snaps*100; a['season']=r['season']; a['Player']=[NAME.get(p,p) for p in a.index]
    for c_,n_ in [('dev','dev_100'),('lo','lo80'),('hi','hi80'),('tot','value_total'),('B','shrink_B')]: a[n_]=E[c_].reindex(a.index)
    PSs.append(a[a.snaps>=MIN_PASS].rename_axis('gsis_id').reset_index())
    SHs+=[(r['season'],)+x for x in split_half(g.assign(credit=g.credit)[['pid','group','week','snaps','credit']],'pass-rush value')+split_half(g.assign(credit=g.plain)[['pid','group','week','snaps','credit']],'plain sacks+hits')]
    PRM.append(dict(season=r['season'],**{f'mean_{k}':v[0] for k,v in par.items()},**{f'tau_{k}':v[1]**.5 for k,v in par.items()},**{f'players_{k}':v[2] for k,v in par.items()}))
    PSN.append(g.groupby(['pid','team']).snaps.sum().reset_index().assign(season=r['season']))
PS=pd.concat(PSs,ignore_index=True); SH=pd.DataFrame(SHs,columns=['Season','Metric','Group','Players','Split-half r','Spearman-Brown']); PSN=pd.concat(PSN,ignore_index=True)

# ---------------- year-over-year ----------------
METRICS={'rush_100':'Pass-rush value /100 pass snaps','dev_100':'Shrunk vs group avg /100','plain_100':'Plain sacks+hits /100 (baseline)'}
pairs=[]
for s in SEASONS[:-1]:
    a=PS[PS.season==s]; b=PS[PS.season==s+1]
    if len(a)==0 or len(b)==0: continue
    m=a.merge(b,on='gsis_id',suffixes=('_a','_b')); m=m[(m.snaps_a>=YOY_PASS)&(m.snaps_b>=YOY_PASS)&(m.group_a==m.group_b)].copy(); m['pair']=f'{s}->{s+1}'; m['moved']=m.team_a!=m.team_b; pairs.append(m)
Y=pd.concat(pairs,ignore_index=True)
def corr(x,y,method='pearson'):
    ok=x.notna()&y.notna(); return np.nan if ok.sum()<8 else x[ok].corr(y[ok],method=method)
st=[]
for mk,ml in METRICS.items():
    for grp_ in ['EDGE','IDL','All DL']:
        sub=Y if grp_=='All DL' else Y[Y.group_a==grp_]
        st.append((ml,grp_,'All pairs',len(sub),corr(sub[mk+'_a'],sub[mk+'_b']),corr(sub[mk+'_a'],sub[mk+'_b'],'spearman')))
        for lab,g in [('Same team',sub[~sub.moved]),('Changed team',sub[sub.moved])]: st.append((ml,grp_,lab,len(g),corr(g[mk+'_a'],g[mk+'_b']),np.nan))
        if grp_!='All DL':
            for p in sorted(sub.pair.unique()):
                g=sub[sub.pair==p]; st.append((ml,grp_,p,len(g),corr(g[mk+'_a'],g[mk+'_b']),corr(g[mk+'_a'],g[mk+'_b'],'spearman')))
STAB=pd.DataFrame(st,columns=['Metric','Group','Sample','Players','Pearson r','Spearman rho'])
print(STAB[STAB.Sample.isin(['All pairs','Same team','Changed team'])].round(2).to_string())

# ---------------- team validity ----------------
T=pd.concat([r['team'].assign(season=r['season']) for r in R],ignore_index=True)
T['rush_pts_100']=100*(WS*T.sacks+WH*T.hits)/T.dropbacks; T['epa_db_100']=100*T.y_sum/T.dropbacks; T['sack_hit_rate']=100*(T.sacks+T.hits)/T.dropbacks
meanp=PS.groupby(['season','group']).plain_100.mean()
rows=[]
for s in SEASONS[:-1]:
    prev=PS[PS.season==s].set_index('gsis_id'); cur=PSN[PSN.season==s+1]
    for team,g in cur.groupby('team'):
        w=g.snaps.values; pid=g.pid.values
        dev=np.array([prev.dev_100.get(p,np.nan) for p in pid]); dev0=np.nan_to_num(dev,nan=0.0)
        pl_=np.array([ (prev.plain_100.get(p,np.nan)-meanp.get((s,dl_group(p)),np.nan)) if p in prev.index else np.nan for p in pid]); pl0=np.nan_to_num(pl_,nan=0.0)
        o1=T[(T.season==s)&(T.team==team)]; o2=T[(T.season==s+1)&(T.team==team)]
        if len(o1)==0 or len(o2)==0: continue
        rows.append(dict(season=s+1,team=team,lineup_dev=(w*dev0).sum()/w.sum(),lineup_plain=(w*pl0).sum()/w.sum(),coverage=w[~np.isnan(dev)].sum()/w.sum(),
            prior_epa=o1.epa_db_100.iloc[0],prior_pts=o1.rush_pts_100.iloc[0],prior_rate=o1.sack_hit_rate.iloc[0],out_epa=o2.epa_db_100.iloc[0],out_pts=o2.rush_pts_100.iloc[0],out_rate=o2.sack_hit_rate.iloc[0]))
V=pd.DataFrame(rows)
def r2(Xs,y):
    A=np.c_[np.ones(len(y)),Xs]; b,*_=np.linalg.lstsq(A,y,rcond=None); res=y-A@b; return 1-(res**2).sum()/((y-y.mean())**2).sum(),b
vr=[]
for out,prior,lab in [('out_pts','prior_pts','Team pass-rush points /100 dropbacks'),('out_rate','prior_rate','Team sack+hit rate /100 dropbacks'),('out_epa','prior_epa','Team defense EPA /100 dropbacks (all causes)')]:
    y=V[out].values; n=len(V)
    c_dev=np.corrcoef(V.lineup_dev,y)[0,1]; c_pl=np.corrcoef(V.lineup_plain,y)[0,1]; c_pr=np.corrcoef(V[prior],y)[0,1]
    R_p,_=r2(V[[prior]].values,y); R_pd,_=r2(V[[prior,'lineup_dev']].values,y); R_pp,_=r2(V[[prior,'lineup_plain']].values,y)
    vr.append((lab,n,c_dev,c_pl,c_pr,R_p,R_pd,R_pp))
VAL=pd.DataFrame(vr,columns=['Next-season team outcome','Team-seasons','r: lineup value (prior-yr shrunk)','r: lineup plain sacks+hits (prior-yr)','r: team own prior-yr result','R2: prior result only','R2: prior result + lineup value','R2: prior result + lineup plain'])
print(VAL.round(3).to_string(index=False)); print('mean share of lineup pass snaps with a prior-year value:',round(V.coverage.mean(),2))

# ---------------- contracts ----------------
rows=[]
for _,r_ in PS.iterrows():
    gid=r_.gsis_id; sea=int(r_.season); ct,apy=contract_info(gid,sea); cn=CAP.get(gid,{}).get(sea); cap=LEAGUE_CAP.get(sea)
    if apy is None or pd.isna(apy) or not cap: continue
    dy=DRAFT.get(gid); rookie=(ct=='Drafted') or (ct is None and dy is not None and not pd.isna(dy) and sea<=dy+3)
    rows.append((gid,sea,apy,apy/cap,cap,(cn[0] if cn else np.nan),'Rookie deal' if rookie else 'Veteran deal',ct))
CT=pd.DataFrame(rows,columns=['gsis_id','season','apy_m','apy_pct','league_cap_m','cap_hit_m','deal','contract_type'])
M=PS.merge(CT,on=['gsis_id','season'],how='inner'); M=M[M.apy_pct>0].copy()
mm=[]
for grp_ in ['EDGE','IDL']:
    v=M[(M.group==grp_)&(M.deal=='Veteran deal')&M.value_total.notna()]
    A=np.c_[np.ones(len(v)),v.value_total.values]; b,*_=np.linalg.lstsq(A,v.apy_pct.values,rcond=None); res=v.apy_pct.values-A@b
    mm.append((grp_,len(v),b[0],b[1],1-(res**2).sum()/((v.apy_pct-v.apy_pct.mean())**2).sum())); M.loc[M.group==grp_,'implied_pct']=b[0]+b[1]*M.loc[M.group==grp_,'value_total']
MKT=pd.DataFrame(mm,columns=['Group','Veteran player-seasons','Intercept (APY % of cap at average value)','APY % of cap per +1 EPA of value','R2'])
M['surplus_m']=(M.implied_pct-M.apy_pct)*M.league_cap_m
print(MKT.round(4).to_string(index=False)); print('league cap used ($M):',{k:round(v,1) for k,v in sorted(LEAGUE_CAP.items()) if k in SEASONS})
scr=M[M.season==SCREEN_YEAR].copy(); scr['flag']=np.where((scr.lo80>0)&(scr.surplus_m>0),'Clear value above pay',np.where((scr.hi80<0)&(scr.surplus_m<0),'Clear value below pay',''))
scr=scr.sort_values(['group','deal','surplus_m'],ascending=[True,True,False])

# ---------------- outputs ----------------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as CL
hf=Font(name='Arial',size=10,bold=True,color='FFFFFF'); hfill=PatternFill('solid',fgColor='1F3864'); bf=Font(name='Arial',size=10)
def clean(v):
    if isinstance(v,(np.floating,float)): return None if np.isnan(v) else float(v)
    return int(v) if isinstance(v,np.integer) else v
wb=Workbook(); wb.remove(wb.active)
def sheet(name,df,widths=None,fmt='0.00',freeze=None):
    s=wb.create_sheet(name); s.append(list(df.columns))
    for c in s[1]: c.font=hf; c.fill=hfill; c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    s.row_dimensions[1].height=44
    for row in df.itertuples(index=False): s.append([clean(v) for v in row])
    for j,cn in enumerate(df.columns,1):
        s.column_dimensions[CL(j)].width=(widths or {}).get(cn,13)
        for r in range(2,s.max_row+1):
            c=s.cell(r,j); c.font=bf
            if isinstance(c.value,float): c.number_format=fmt
    if freeze: s.freeze_panes=freeze
    s.auto_filter.ref=s.dimensions
ps_out=M.rename(columns={'season':'Season','team':'Team','group':'Group','snaps':'Pass snaps','plain_100':'Sacks+hits /100 (plain)','rush_100':'Pass-rush value /100','dev_100':'Vs group avg /100 (shrunk)','lo80':'80% Low','hi80':'80% High','value_total':'Value over group avg (shrunk, EPA)','shrink_B':'Shrink weight (B)','apy_m':'APY ($M)','apy_pct':'APY % of cap','deal':'Deal type','surplus_m':'Surplus vs veteran pay line ($M)'})
ps_cols=['Player','Season','Team','Group','Pass snaps','Sacks+hits /100 (plain)','Pass-rush value /100','Vs group avg /100 (shrunk)','80% Low','80% High','Value over group avg (shrunk, EPA)','Shrink weight (B)','APY ($M)','APY % of cap','Deal type','Surplus vs veteran pay line ($M)','gsis_id']
allps=PS.rename(columns={'season':'Season','team':'Team','group':'Group','snaps':'Pass snaps','plain_100':'Sacks+hits /100 (plain)','rush_100':'Pass-rush value /100','dev_100':'Vs group avg /100 (shrunk)','lo80':'80% Low','hi80':'80% High','value_total':'Value over group avg (shrunk, EPA)','shrink_B':'Shrink weight (B)'})
allps=allps.merge(ps_out[['gsis_id','Season','APY ($M)','APY % of cap','Deal type','Surplus vs veteran pay line ($M)']],on=['gsis_id','Season'],how='left')[ps_cols].sort_values(['Season','Value over group avg (shrunk, EPA)'],ascending=[False,False])
allps.to_csv(os.path.join(WORK,'pass_rush_player_seasons.csv'),index=False)
sheet('Player Seasons',allps,{'Player':22,'gsis_id':14,'Deal type':14},freeze='B2')
sheet('Stability',STAB.round(3),{'Metric':34,'Sample':14}); sheet('Split-Half by Season',SH.round(3),{'Metric':20})
sheet('Team Validity',VAL.round(3),{'Next-season team outcome':44},fmt='0.000')
sc=scr.rename(columns={'team':'Team','group':'Group','snaps':'Pass snaps','rush_100':'Pass-rush value /100','dev_100':'Vs group avg /100 (shrunk)','lo80':'80% Low','hi80':'80% High','value_total':'Value over group avg (shrunk, EPA)','apy_m':'APY ($M)','apy_pct':'APY % of cap','cap_hit_m':'Season cap hit ($M, reference)','implied_pct':'Pay-line APY %','deal':'Deal type','surplus_m':'Surplus vs veteran pay line ($M)','flag':'Flag'})
sheet(f'Contract Screen {SCREEN_YEAR}',sc[['Player','Team','Group','Deal type','Pass snaps','Pass-rush value /100','Vs group avg /100 (shrunk)','80% Low','80% High','Value over group avg (shrunk, EPA)','APY ($M)','APY % of cap','Pay-line APY %','Season cap hit ($M, reference)','Surplus vs veteran pay line ($M)','Flag']],{'Player':22,'Flag':24,'Deal type':14},freeze='B2')
sheet('Pay Line',MKT.round(4),{'Group':10},fmt='0.0000'); sheet('Group Parameters',pd.DataFrame(PRM).round(3))
nt=wb.create_sheet('Notes')
notes=[('Pass-rush value, EDGE and IDL',''),
('Metric',f'Sack credit (half sacks = 0.5) x {WS:.2f} + non-sack QB-hit credit x {WH:.2f} (league-average EPA per event, estimated with down/distance/field-position/shotgun controls), per 100 pass-rush snaps = dropbacks the player was on the field for (nflverse participation). Shrunk toward the EDGE or IDL group mean (empirical Bayes).'),
('Groups','EDGE and IDL follow the Over The Cap position labels (ED / IDL) from the contracts file, with nflverse positions as fallback.'),
('Stability','Year-over-year correlation with at least '+str(YOY_PASS)+' pass snaps in both seasons; plain sacks+hits per pass snap is the baseline. Split-half is odd vs even weeks inside a season.'),
('Team Validity','For each team in season t+1: lineup value = pass-snap-weighted average of each DL player\'s PRIOR-season shrunk value (players with no prior value count as average). Compared with the same team\'s own prior-season result as the benchmark; the R2 columns show how much the lineup value adds after the team\'s own prior result.'),
('Pay line','Per group, a linear fit of contract APY as a % of that year\'s league cap on value over group average, using veteran-deal player-seasons (all seasons in the run). APY of the contract covering the season is the price; the season cap hit is a partial-year number for in-season moves, so it is shown for reference only. It is descriptive, not a fair-price estimate: pay is set from past production and a single season of production is noisy. Rookie deals are listed separately because they are priced by draft slot.'),
('Surplus','(pay-line APY % - actual APY %) x that season\'s league cap. Positive = more value than the pay line implies for that cap hit. The Flag column marks only cases where the 80% interval excludes zero in the same direction.'),
('Limits','Credit comes from sacks and QB hits only: pressures, hurries, run defense and double-team effects are not measured. Value is in-season production, not a projection; no aging curves. Contract data are from Over The Cap via nflverse; in-season trades and releases can make a player\'s listed contract differ from what his team paid.')]
for r,(a,b) in enumerate(notes,1):
    nt.cell(r,1,a).font=Font(name='Arial',size=12 if r==1 else 10,bold=True); nt.cell(r,1).alignment=Alignment(vertical='top')
    if b: c=nt.cell(r,2,b); c.font=bf; c.alignment=Alignment(wrap_text=True,vertical='top')
nt.column_dimensions['A'].width=18; nt.column_dimensions['B'].width=120
wb.save(os.path.join(WORK,'Pass_Rush_Value_EDGE_IDL.xlsx')); print('saved Pass_Rush_Value_EDGE_IDL.xlsx and pass_rush_player_seasons.csv',len(allps))
