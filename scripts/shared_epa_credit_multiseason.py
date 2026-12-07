"""
Shared EPA credit - MULTI-SEASON pipeline (default 2021-2025, regular season, nflverse data).

Usage:   python3 shared_epa_credit_multiseason.py                 (all five seasons)
         python3 shared_epa_credit_multiseason.py 2023 2024 2025  (any list of seasons)
Needs:   pip install pandas numpy scipy scikit-learn openpyxl   (scipy/sklearn are not required by this script, kept for the earlier ones)
Output (written next to the script):
         Multi_Season_Player_Value.xlsx   Player Seasons | YoY Stability | Movers vs Stayers | Split-Half by Season | Parameters by Season | Notes
         player_seasons.csv               same player-season table, keyed by gsis_id + season, ready to join to contract data
Per season (cached in ./cache so reruns are fast):
  1. credit pieces  - pass: pressure (learned) / YAC (exact) / coverage (remainder); run: layer-cake learned from the depth of the stop
  2. credit formula - each piece goes to the credited players who took part, by role weight
  3. leftover       - pieces nobody was credited for go to the defenders on the field for that play (participation data;
                      snap-weighted fallback if a play has no participation row)
  4. shrinkage      - credit per 100 snaps shrunk toward the position-group mean (empirical Bayes, ratio-estimator variance)
Across seasons: year-over-year stability by position (the test that decides whether projections make sense),
                movers vs stayers, parameter stability, split-half reliability inside each season.
Simplification to know about: league-level parameters (pressure value, run layer costs) are fit separately for each season, not
out-of-time; the Parameters tab lets you check how much they move.  Position group comes from the current nflverse players table.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
SEASONS=[int(a) for a in sys.argv[1:]] or [2021,2022,2023,2024,2025]
MIN_SNAPS=100; HALF_SNAPS=150; YOY_SNAPS=250
WORK=os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA=os.path.join(WORK,'nflverse_data'); CACHE=os.path.join(WORK,'cache')
os.makedirs(DATA,exist_ok=True); os.makedirs(CACHE,exist_ok=True)

def _download(url,dest):
    """urllib with certifi certificates if available (fixes the macOS python.org SSL error); falls back to curl (system certificates)"""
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
    path=os.path.join(DATA,fname)
    if not os.path.exists(path):
        print('downloading',fname,'...'); _download(url,path+'.part'); os.replace(path+'.part',path)   # atomic
    return path

pl=pd.read_csv(get('players.csv',BASE+'players/players.csv'),usecols=['gsis_id','pfr_id','display_name','position','ngs_position'])
POS={k:('S' if v=='SAF' else v) for k,v in zip(pl.gsis_id,pl.position)}; NGS=dict(zip(pl.gsis_id,pl.ngs_position))
NAME=dict(zip(pl.gsis_id,pl.display_name)); INV={v:k for k,v in zip(pl.gsis_id,pl.pfr_id) if isinstance(v,str)}
DLpos={'DE','DT','NT','DL'}; LBpos={'OLB','ILB','MLB','LB'}
def grp(p):
    if p in DLpos: return 'DL'
    if p in LBpos: return 'LB'
    if p in('CB','S','FS','SS','DB'): return 'DB'
    return None
def pgroup(pid,edge):
    pos=POS.get(pid)
    if pos is None: return None
    if NGS.get(pid)=='EDGE' or pid in edge: return 'DL'
    if pos in DLpos: return 'DL'
    if pos in LBpos: return 'LB'
    if pos=='CB': return 'CB'
    if pos in('S','FS','SS','DB'): return 'S'
    return None

ROLES=[('sack_player','sack',1.0),('half_sack_1_player','sack',0.5),('half_sack_2_player','sack',0.5),
 ('qb_hit_1_player','qb_hit',1),('qb_hit_2_player','qb_hit',1),('tackle_for_loss_1_player','tfl',1),('tackle_for_loss_2_player','tfl',1),
 ('solo_tackle_1_player','solo',1),('solo_tackle_2_player','solo',1),('assist_tackle_1_player','ast',1),('assist_tackle_2_player','ast',1),
 ('assist_tackle_3_player','ast',1),('assist_tackle_4_player','ast',1),('pass_defense_1_player','pd',1),('pass_defense_2_player','pd',1),
 ('interception_player','int_',1),('forced_fumble_player_1_player','ff',1),('fumble_recovery_1_player','fr_',1)]
COLS=['solo','ast','tfl','sack','qb_hit','pd','int_','ff','fr_']
LAYER={'DL':0,'LB':1,'DB':2}

def ols(X,y):
    A=np.c_[np.ones(len(y)),X]; b,*_=np.linalg.lstsq(A,y,rcond=None); return b

def eb(cred_game,pgm,minsnap=MIN_SNAPS):
    """empirical-Bayes shrinkage of credit per 100 snaps toward the position-group mean"""
    x=pgm.merge(cred_game,on=['pid','game'],how='left').fillna({'credit':0}); rows=[]
    for pid,g in x.groupby('pid'):
        S=g.defense_snaps.sum()
        if S<minsnap or len(g)<3: continue
        r=g.credit.sum()/S; res=g.credit-r*g.defense_snaps; G=len(g)
        rows.append((pid,g.pg.iloc[0],S,r*100,(G/(G-1))*(res**2).sum()/S**2*1e4))
    E=pd.DataFrame(rows,columns=['pid','pg','snaps','x','v']); par={}
    for g_,e in E.groupby('pg'):
        w=1/e.v; mu=(w*e.x).sum()/w.sum(); Q=(w*(e.x-mu)**2).sum(); k=len(e)
        t2=max(0.0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); w2=1/(e.v+t2); par[g_]=((w2*e.x).sum()/w2.sum(),t2,k)
    E['mu']=E.pg.map(lambda g:par[g][0]); E['t2']=E.pg.map(lambda g:par[g][1]); E['B']=E.t2/(E.t2+E.v)
    E['dev']=E.B*(E.x-E.mu); E['sd']=np.sqrt(E.B*E.v); E['lo']=E.dev-1.2816*E.sd; E['hi']=E.dev+1.2816*E.sd; E['tot']=E.dev*E.snaps/100
    return E.set_index('pid'),par

def split_half(cred_game,pgm,label):
    x=pgm.merge(cred_game,on=['pid','game'],how='left').fillna({'credit':0}); x['half']=np.where(x.week%2==1,'odd','even')
    h=x.groupby(['pid','pg','half']).agg(c=('credit','sum'),s=('defense_snaps','sum')).unstack('half'); h.columns=[f'{a}_{b}' for a,b in h.columns]
    h=h.reset_index().dropna(); h=h[(h.s_odd>=HALF_SNAPS)&(h.s_even>=HALF_SNAPS)].copy()
    h['ro']=100*h.c_odd/h.s_odd; h['re']=100*h.c_even/h.s_even; rows=[]
    for g_,e in h.groupby('pg'):
        r=np.corrcoef(e.ro,e.re)[0,1]; rows.append((label,g_,len(e),r,2*r/(1+r)))
    return rows

def process_season(season):
    cache_path=os.path.join(CACHE,f'season_{season}.pkl')
    if os.path.exists(cache_path): print(season,'(cached)'); return pickle.load(open(cache_path,'rb'))
    print(f'=== {season}: loading'); 
    pbp=pd.read_csv(get(f'pbp_{season}.csv.gz',BASE+f'pbp/play_by_play_{season}.csv.gz'),low_memory=False)
    sn=pd.read_csv(get(f'snap_counts_{season}.csv',BASE+f'snap_counts/snap_counts_{season}.csv'))
    try: part=pd.read_csv(get(f'participation_{season}.csv',BASE+f'pbp_participation/pbp_participation_{season}.csv'),low_memory=False,usecols=['nflverse_game_id','play_id','defense_players'])
    except Exception as e: print('  no participation data for',season,'- using snap-weighted allocation:',type(e).__name__); part=None
    d=pbp[(pbp.season_type=='REG')&(pbp.play_type.isin(['pass','run']))&pbp.epa.notna()].copy().reset_index(drop=True); d['y']=-d.epa; del pbp
    # ---- credit rows
    rec=[]
    for r in d.itertuples(index=False):
        dd={}
        for c,k,w in ROLES:
            pid=getattr(r,c+'_id',None)
            if isinstance(pid,str):
                if k=='fr_' and getattr(r,'fumble_recovery_1_team',None)!=r.defteam: continue
                dd.setdefault(pid,{}); dd[pid][k]=dd[pid].get(k,0)+w
        for pid,v in dd.items():
            rec.append(dict(game=r.game_id,play=r.play_id,team=r.defteam,pid=pid,pos=POS.get(pid),**{k:v.get(k,0) for k in COLS}))
    L=pd.DataFrame(rec); L['grp']=L.pos.map(grp); L=L[L.grp.notna()].copy()            # drops offense players who tackle after turnovers
    tot=L.groupby('pid')[COLS].sum(); rush=tot.sack+tot.qb_hit
    edge=set(rush[(rush>=10)&(rush/tot.sum(axis=1)>=0.40)].index)
    L.loc[(L.pid.isin(edge)|(L.pid.map(NGS)=='EDGE'))&(L.grp=='LB'),'grp']='DL'
    L['pg']=np.where(L.grp=='DL','DL',np.where(L.grp=='LB','LB',np.where(L.pos=='CB','CB','S')))
    L['w_rush']=L.sack+L.qb_hit; L['w_tkl']=L.solo+0.5*L.ast; L['w_cov']=L.pd+L.int_+L.ff+L.fr_
    # ---- learn parameters
    Pp=d[d.play_type=='pass']; hit=((Pp.qb_hit==1)&(Pp.sack==0)).astype(float); sk=(Pp.sack==1).astype(float)
    ctx=np.c_[(Pp.down==2),(Pp.down==3),(Pp.down==4),Pp.ydstogo.clip(upper=20)/10,Pp.yardline_100/50,Pp.shotgun.fillna(0)].astype(float)
    b=ols(np.c_[sk,hit,ctx],Pp.y.values); BETA_SACK,BETA_HIT=b[1],b[2]
    T=L[(L.solo+L.ast+L.tfl)>0].copy(); T['dep']=T.grp.map(LAYER); lay=T.groupby(['game','play']).dep.max().rename('layer').reset_index()
    dr=d[d.play_type=='run']; R=dr.merge(lay,left_on=['game_id','play_id'],right_on=['game','play'],how='inner')
    gapcols=sorted(set(R.run_gap.fillna('none')))[1:]
    def rctx(df):
        g=pd.get_dummies(df.run_gap.fillna('none')).reindex(columns=gapcols,fill_value=0).astype(float).values
        return np.c_[g,df.qb_scramble.fillna(0),(df.down==2),(df.down==3),(df.down==4),df.ydstogo.clip(upper=20)/10,df.yardline_100/50].astype(float)
    br=ols(np.c_[(R.layer==1),(R.layer==2),rctx(R)].astype(float),R.y.values); B_LB,B_DB=br[1],br[2]; INC_LB,INC_DB=B_LB,B_DB-B_LB; gam=br[3:]
    FITDL=dict(zip(zip(dr.game_id,dr.play_id),br[0]+rctx(dr)@gam))
    print(f'  pressure value: sack {BETA_SACK:.3f} hit {BETA_HIT:.3f} | run layers: LB {B_LB:.3f} DB {B_DB:.3f}')
    # ---- distribute pieces
    Lg={k:g for k,g in L.groupby(['game','play'])}; EMPTY=L.iloc[0:0].copy(); out=[]; UN=[]; pool=0.0
    def split(piece,rows,wcol,ptype,key):
        if piece==0: return
        s_=rows[wcol].sum() if (rows is not None and len(rows)>0) else 0
        if s_<=0: UN.append((key[0],key[1],key[2],ptype,piece)); return
        for pid,pgp,wi in zip(rows.pid,rows.pg,rows[wcol].values):
            if wi>0: out.append((pid,key[0],piece*wi/s_,pgp,ptype))
    for r in d.itertuples(index=False):
        key=(r.game_id,r.play_id,r.defteam); y=r.y; pool+=y; g=Lg.get((key[0],key[1])); g=EMPTY if g is None else g
        if r.play_type=='pass':
            rp=(BETA_SACK if r.sack==1 else 0)+(BETA_HIT if (r.qb_hit==1 and r.sack==0) else 0)
            ap=-r.yac_epa if (r.complete_pass==1 and pd.notna(r.yac_epa)) else 0.0
            cp=y-rp-ap; rr=g[g.w_rush>0]; tt=g[g.w_tkl>0]; cc=g[g.w_cov>0]
            split(rp,rr,'w_rush','rush',key); split(ap,tt,'w_tkl','yac',key)
            if len(cc)>0: split(cp,cc,'w_cov','cov',key)
            elif r.complete_pass==1 and len(tt)>0: split(cp,tt,'w_tkl','cov',key)
            else: split(cp,EMPTY,'w_tkl','cov',key)
        else:
            tk=g[(g.solo+g.ast+g.tfl)>0] if len(g)>0 else g
            k=tk.grp.map(LAYER).max() if len(tk)>0 else 2                       # no tackler (e.g. a long TD run): stop at DB level or beyond
            fit_dl=FITDL[(key[0],key[1])]; fit_k=fit_dl+(B_LB if k==1 else 0)+(B_DB if k==2 else 0)
            dl=tk[tk.grp=='DL']; lb=tk[tk.grp=='LB']; db=tk[tk.grp=='DB']
            split(fit_dl+(INC_LB if k>=1 else 0),dl,'w_tkl','runDL',key)
            if k==2: split(INC_DB,lb,'w_tkl','runLB',key)
            split(y-fit_k,{0:dl,1:lb,2:db}[k],'w_tkl',f'runTk{k}',key)
    C=pd.DataFrame(out,columns=['pid','game','credit','pg','ptype']); UNdf=pd.DataFrame(UN,columns=['game','play','team','ptype','amt'])
    # ---- group shares for leftover pieces (empirical share of credited pieces of the same type)
    sh={}
    for pt,g in C.groupby('ptype'):
        a=g.assign(a=g.credit.abs()).groupby('pg').a.sum(); sh[pt]=(a/a.sum()).to_dict()
    dbs=sh.get('runTk2',{'CB':.5,'S':.5}); z=(dbs.get('CB',0)+dbs.get('S',0)) or 1
    fixed={'runDL':{'DL':1.0},'runLB':{'LB':1.0},'runTk0':{'DL':1.0},'runTk1':{'LB':1.0},'runTk2':{'CB':dbs.get('CB',0)/z,'S':dbs.get('S',0)/z}}
    GS={pt:(fixed[pt] if pt in fixed else sh[pt]) for pt in UNdf.ptype.unique()}
    # ---- rosters / snaps
    sn=sn[sn.game_type=='REG'].copy(); sn['pid']=sn.pfr_player_id.map(INV); sn=sn[sn.pid.notna()&(sn.defense_snaps>0)].copy()
    sn['pg']=sn.pid.map(lambda p:pgroup(p,edge)); sn=sn[sn.pg.notna()]; sn['week']=sn.game_id.str.split('_').str[1].astype(int)
    roster={k:g for k,g in sn.groupby(['game_id','team'])}
    def snapw(game,team,pgp,amt,ptype,res):
        ro=roster.get((game,team)); m=ro[ro.pg==pgp] if ro is not None else None
        if m is None or len(m)==0 or m.defense_snaps.sum()<=0: return amt
        for pid,w in zip(m.pid,m.defense_snaps): res.append((pid,game,amt*w/m.defense_snaps.sum()))
        return 0.0
    r_on=[]; left=0.0
    if part is not None:
        need=set(zip(UNdf.game,UNdf.play)); on={}
        for g_,p_,dp in zip(part.nflverse_game_id,part.play_id,part.defense_players):
            if (g_,p_) in need and isinstance(dp,str): on[(g_,p_)]=[(x,pgroup(x,edge)) for x in dp.split(';')]
    for rw in UNdf.itertuples(index=False):
        pl_=on.get((rw.game,rw.play)) if part is not None else None
        for pgp,share in GS[rw.ptype].items():
            amt=rw.amt*share; m=[x for x,gx in pl_ if gx==pgp] if pl_ else []
            if m:
                for pid in m: r_on.append((pid,rw.game,amt/len(m)))
            else: left+=snapw(rw.game,rw.team,pgp,amt,rw.ptype,r_on)
    C2=pd.DataFrame(r_on,columns=['pid','game','credit'])
    cred_v2=C.groupby(['pid','game']).credit.sum().reset_index()
    cred_v3=pd.concat([C[['pid','game','credit']],C2]).groupby(['pid','game']).credit.sum().reset_index()
    # ---- player-season table
    pgm=sn[['pid','game_id','week','team','pg','defense_snaps']].rename(columns={'game_id':'game'})
    ev=L.assign(n=L.solo+L.ast+L.tfl+L.sack+L.qb_hit+L.pd+L.int_).groupby(['pid','game']).n.sum().rename('credit').reset_index()
    E3,par=eb(cred_v3,pgm); 
    snp=pgm.groupby('pid').agg(snaps=('defense_snaps','sum'),pg=('pg','first'),team=('team',lambda s:s.groupby(s).size().idxmax()))
    # team = team with the most defensive snaps that season
    tm=pgm.groupby(['pid','team']).defense_snaps.sum().reset_index().sort_values('defense_snaps').groupby('pid').tail(1).set_index('pid').team; snp['team']=tm
    def per100(c): return (c.groupby('pid').credit.sum()/snp.snaps*100).reindex(snp.index).fillna(0)
    PS=snp.copy(); PS['season']=season; PS['Player']=[NAME.get(p,p) for p in PS.index]; PS['Pos']=[POS.get(p) for p in PS.index]
    PS['credit_100_credited_only']=per100(cred_v2); PS['credit_100']=per100(cred_v3); PS['events_100']=per100(ev)
    for c_,n_ in [('dev','dev_100'),('lo','lo80'),('hi','hi80'),('tot','epa_over_pos_avg'),('B','shrink_B')]: PS[n_]=E3[c_].reindex(PS.index)
    PS=PS[PS.snaps>=MIN_SNAPS].rename_axis('gsis_id').reset_index()
    SH=split_half(cred_v3,pgm,'credit (v3)')+split_half(ev,pgm,'plain events')
    prm=dict(season=season,sack=BETA_SACK,hit=BETA_HIT,lb_stop=B_LB,db_stop=B_DB,pool=pool,assigned=float(cred_v2.credit.sum()),leftover_unallocated=left,
             **{f'mean_{g}':v[0] for g,v in par.items()},**{f'tau_{g}':v[1]**.5 for g,v in par.items()},**{f'players_{g}':v[2] for g,v in par.items()})
    res=dict(PS=PS,SH=pd.DataFrame([(season,)+r for r in SH],columns=['Season','Metric','Pos Group','Players','Split-half r','Spearman-Brown']),prm=prm)
    pickle.dump(res,open(cache_path,'wb')); print(f'  done {season}: {len(PS)} player-seasons'); return res

R=[process_season(s) for s in SEASONS]
PS=pd.concat([r['PS'] for r in R],ignore_index=True); SH=pd.concat([r['SH'] for r in R],ignore_index=True); PRM=pd.DataFrame([r['prm'] for r in R])

# ---------------- year-over-year stability ----------------
METRICS={'credit_100':'Credit /100 snaps','dev_100':'Shrunk vs pos avg /100','events_100':'Plain events /100 (baseline)'}
pairs=[]
for s in SEASONS[:-1]:
    a=PS[PS.season==s]; b=PS[PS.season==s+1]
    if len(a)==0 or len(b)==0: continue
    m=a.merge(b,on='gsis_id',suffixes=('_a','_b')); m=m[(m.snaps_a>=YOY_SNAPS)&(m.snaps_b>=YOY_SNAPS)&(m.pg_a==m.pg_b)].copy()
    m['pair']=f'{s}->{s+1}'; m['moved']=m.team_a!=m.team_b; pairs.append(m)
Y=pd.concat(pairs,ignore_index=True) if pairs else pd.DataFrame()
def corr(x,y,method='pearson'):
    ok=x.notna()&y.notna()
    return np.nan if ok.sum()<8 else x[ok].corr(y[ok],method=method)
yrows=[]; mrows=[]
if len(Y):
    for mk,ml in METRICS.items():
        for pg_ in ['DL','LB','CB','S']:
            sub=Y[Y.pg_a==pg_]
            for pr,g in [('All pairs',sub)]+[(p,sub[sub.pair==p]) for p in sub.pair.unique()]:
                yrows.append((ml,pg_,pr,len(g),corr(g[mk+'_a'],g[mk+'_b']),corr(g[mk+'_a'],g[mk+'_b'],'spearman')))
            for lab,g in [('Same team',sub[~sub.moved]),('Changed team',sub[sub.moved])]:
                mrows.append((ml,pg_,lab,len(g),corr(g[mk+'_a'],g[mk+'_b'])))
YOY=pd.DataFrame(yrows,columns=['Metric','Pos Group','Season pair','Players','Pearson r','Spearman rho'])
MOV=pd.DataFrame(mrows,columns=['Metric','Pos Group','Group','Players','Pearson r'])
print(YOY[YOY['Season pair']=='All pairs'].round(2).to_string()); print(MOV.round(2).to_string())

# ---------------- write outputs ----------------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as CL
hf=Font(name='Arial',size=10,bold=True,color='FFFFFF'); hfill=PatternFill('solid',fgColor='1F3864'); bf=Font(name='Arial',size=10)
def clean(v):
    if isinstance(v,(np.floating,float)): return None if np.isnan(v) else float(v)
    if isinstance(v,np.integer): return int(v)
    return v
wb=Workbook(); ws0=wb.active; wb.remove(ws0)
def sheet(name,df,widths=None,fmt='0.00',freeze=None):
    s=wb.create_sheet(name); s.append(list(df.columns))
    for c in s[1]: c.font=hf; c.fill=hfill; c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    s.row_dimensions[1].height=42
    for row in df.itertuples(index=False): s.append([clean(v) for v in row])
    for j,cn in enumerate(df.columns,1):
        s.column_dimensions[CL(j)].width=(widths or {}).get(cn,13)
        for r in range(2,s.max_row+1):
            c=s.cell(r,j); c.font=bf
            if isinstance(c.value,float): c.number_format=fmt
    if freeze: s.freeze_panes=freeze
    s.auto_filter.ref=s.dimensions; return s
out=PS.rename(columns={'Player':'Player','team':'Team','pg':'Pos Group','snaps':'Def Snaps','season':'Season','credit_100_credited_only':'Credit/100 (credited only)','credit_100':'Credit/100 (+allocated)',
    'events_100':'Plain events/100','dev_100':'Vs pos avg /100 (shrunk)','lo80':'80% Low','hi80':'80% High','epa_over_pos_avg':'EPA over pos avg (shrunk, total)','shrink_B':'Shrink weight (B)'})
out=out[['Player','Season','Team','Pos','Pos Group','Def Snaps','Plain events/100','Credit/100 (credited only)','Credit/100 (+allocated)','Vs pos avg /100 (shrunk)','80% Low','80% High','EPA over pos avg (shrunk, total)','Shrink weight (B)','gsis_id']]
out=out.sort_values(['Season','EPA over pos avg (shrunk, total)'],ascending=[False,False])
out.to_csv(os.path.join(WORK,'player_seasons.csv'),index=False)
sheet('Player Seasons',out,{'Player':22,'gsis_id':14},freeze='B2')
sheet('YoY Stability',YOY.round(3),{'Metric':30,'Season pair':14})
sheet('Movers vs Stayers',MOV.round(3),{'Metric':30,'Group':16})
sheet('Split-Half by Season',SH.round(3),{'Metric':20})
sheet('Parameters by Season',PRM.round(3))
nt=wb.create_sheet('Notes')
notes=[('Multi-season shared EPA credit',''),
('Seasons',', '.join(map(str,SEASONS))+' regular seasons (nflverse). Each season is processed separately; league-level parameters are fit per season (see Parameters by Season for how much they move).'),
('Value columns','Vs pos avg /100 (shrunk) = credit per 100 defensive snaps above the position-group mean, shrunk toward the mean by an empirical-Bayes random-effects model. EPA over pos avg (shrunk, total) multiplies it by snaps. 80% Low/High is the approximate interval on the per-100 value.'),
('Credit /100','Credited pieces from the credit formula plus leftover pieces allocated to the defenders on the field (participation data), per 100 defensive snaps. Credit/100 (credited only) is the version without the leftover allocation.'),
('YoY Stability','Correlation between a player\'s value in season t and t+1 (both seasons with at least '+str(YOY_SNAPS)+' snaps, same position group). This is the key test for projections. The plain-events row is the baseline to beat.'),
('Movers vs Stayers','Same year-over-year correlation split by whether the player changed teams. A metric that holds up for movers is measuring the player more than his situation. Mover counts are small, so treat those numbers as rough.'),
('Position group','From the current nflverse players table (static), so players who changed positions keep one group. Edge rushers listed as LB are placed in DL using the nflverse EDGE label, with a data rule as fallback.'),
('Limits','Credit is only observed on plays where a defender was credited; leftover pieces are allocated by who was on the field, which is a shared estimate. Coverage players (CB, S) are the least reliable group in the 2025 tests. Not out-of-time for the league-level parameters; no aging curves in this file (needs more seasons).'),
('Contracts','player_seasons.csv is keyed by gsis_id + season so it joins directly to contract data (for example Over The Cap data via nflverse).')]
for r,(a,b) in enumerate(notes,1):
    nt.cell(r,1,a).font=Font(name='Arial',size=12 if r==1 else 10,bold=True); nt.cell(r,1).alignment=Alignment(vertical='top')
    if b: c=nt.cell(r,2,b); c.font=bf; c.alignment=Alignment(wrap_text=True,vertical='top')
nt.column_dimensions['A'].width=22; nt.column_dimensions['B'].width=120
wb.save(os.path.join(WORK,'Multi_Season_Player_Value.xlsx')); print('saved Multi_Season_Player_Value.xlsx and player_seasons.csv',len(out))
