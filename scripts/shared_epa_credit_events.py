"""
Event-weighted defensive value - MULTI-SEASON (default 2021-2025, regular season, nflverse data).

Idea: the play-by-play credit model assigns each play's actual EPA, which is noisy and carries team context. This version values each
EVENT at its league-average EPA (linear weights) and multiplies by how many of those events a player produced:
    sack | QB hit (non-sack) | tackle for loss | pass defended | interception | forced fumble | fumble recovery | stop
    (stop = tackle credit on a play the offense failed, by nflfastR 'success'; solo = 1, assist = 0.5)
Weights are estimated league-wide by regressing defense-view play EPA on event indicators with down / distance / field-position /
shotgun / pass-run controls (all seasons pooled; they are 8 numbers fit on >150k plays, see the Event Weights tab by season too).
Player value = sum(event count x weight), per 100 snaps, shrunk toward the position-group mean (empirical Bayes).
Then the same year-over-year and mover tests as before, against the plain event-count baseline.

Usage:  python3 shared_epa_credit_events.py                 (2021-2025)
        python3 shared_epa_credit_events.py 2023 2024 2025
Run it in the same folder as the earlier scripts to reuse the downloaded nflverse_data folder. Needs pandas, numpy, openpyxl.
Output: Event_Value_Multi_Season.xlsx and player_seasons_events.csv (keyed by gsis_id + season, ready to join to contracts).
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
SEASONS=[int(a) for a in sys.argv[1:]] or [2021,2022,2023,2024,2025]
MIN_SNAPS=100; HALF_SNAPS=150; YOY_SNAPS=250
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
pl=pd.read_csv(get('players.csv',BASE+'players/players.csv'),usecols=['gsis_id','pfr_id','display_name','position','ngs_position'])
POS={k:('S' if v=='SAF' else v) for k,v in zip(pl.gsis_id,pl.position)}; NGS=dict(zip(pl.gsis_id,pl.ngs_position))
NAME=dict(zip(pl.gsis_id,pl.display_name)); INV={v:k for k,v in zip(pl.gsis_id,pl.pfr_id) if isinstance(v,str)}
DLpos={'DE','DT','NT','DL'}; LBpos={'OLB','ILB','MLB','LB'}
def grp(p): return 'DL' if p in DLpos else ('LB' if p in LBpos else ('DB' if p in('CB','S','FS','SS','DB') else None))
def pgroup(pid,edge):
    pos=POS.get(pid)
    if pos is None: return None
    if NGS.get(pid)=='EDGE' or pid in edge: return 'DL'
    return 'DL' if pos in DLpos else ('LB' if pos in LBpos else ('CB' if pos=='CB' else ('S' if pos in('S','FS','SS','DB') else None)))
ROLES=[('sack_player','sack',1.0),('half_sack_1_player','sack',0.5),('half_sack_2_player','sack',0.5),
 ('qb_hit_1_player','qb_hit',1),('qb_hit_2_player','qb_hit',1),('tackle_for_loss_1_player','tfl',1),('tackle_for_loss_2_player','tfl',1),
 ('solo_tackle_1_player','solo',1),('solo_tackle_2_player','solo',1),('assist_tackle_1_player','ast',1),('assist_tackle_2_player','ast',1),
 ('assist_tackle_3_player','ast',1),('assist_tackle_4_player','ast',1),('pass_defense_1_player','pd',1),('pass_defense_2_player','pd',1),
 ('interception_player','int_',1),('forced_fumble_player_1_player','ff',1),('fumble_recovery_1_player','fr_',1)]
COLS=['solo','ast','tfl','sack','qb_hit','pd','int_','ff','fr_']
EV=['sack_e','hit_e','tfl_e','pd_e','int_e','ff_e','fr_e','stop_e']           # event columns (counts)
EVNAME={'sack_e':'Sack','hit_e':'QB hit (non-sack)','tfl_e':'Tackle for loss','pd_e':'Pass defended','int_e':'Interception','ff_e':'Forced fumble','fr_e':'Fumble recovery','stop_e':'Stop (tackle on failed play)'}
PLAYFLAG={'sack_e':'f_sack','hit_e':'f_hit','tfl_e':'f_tfl','pd_e':'f_pd','int_e':'f_int','ff_e':'f_ff','fr_e':'f_fr','stop_e':'f_stop'}

def eb(cred_game,pgm,minsnap=MIN_SNAPS):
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
    h=h.reset_index().dropna(); h=h[(h.s_odd>=HALF_SNAPS)&(h.s_even>=HALF_SNAPS)].copy(); h['ro']=100*h.c_odd/h.s_odd; h['re']=100*h.c_even/h.s_even; rows=[]
    for g_,e in h.groupby('pg'):
        r=np.corrcoef(e.ro,e.re)[0,1]; rows.append((label,g_,len(e),r,2*r/(1+r)))
    return rows

def process_season(season):
    cache_path=os.path.join(CACHE,f'events_{season}.pkl')
    if os.path.exists(cache_path): print(season,'(cached)'); return pickle.load(open(cache_path,'rb'))
    print(f'=== {season}: loading')
    pbp=pd.read_csv(get(f'pbp_{season}.csv.gz',BASE+f'pbp/play_by_play_{season}.csv.gz'),low_memory=False)
    sn=pd.read_csv(get(f'snap_counts_{season}.csv',BASE+f'snap_counts/snap_counts_{season}.csv'))
    d=pbp[(pbp.season_type=='REG')&(pbp.play_type.isin(['pass','run']))&pbp.epa.notna()].copy().reset_index(drop=True); d['y']=-d.epa; del pbp
    rec=[]
    for r in d.itertuples(index=False):
        dd={}
        for c,k,w in ROLES:
            pid=getattr(r,c+'_id',None)
            if isinstance(pid,str):
                if k=='fr_' and getattr(r,'fumble_recovery_1_team',None)!=r.defteam: continue
                dd.setdefault(pid,{}); dd[pid][k]=dd[pid].get(k,0)+w
        for pid,v in dd.items(): rec.append(dict(game=r.game_id,play=r.play_id,team=r.defteam,pid=pid,pos=POS.get(pid),**{k:v.get(k,0) for k in COLS}))
    L=pd.DataFrame(rec); L['grp']=L.pos.map(grp); L=L[L.grp.notna()].copy()            # drops offense players who tackle after turnovers
    tot=L.groupby('pid')[COLS].sum(); rush=tot.sack+tot.qb_hit
    edge=set(rush[(rush>=10)&(rush/tot.sum(axis=1)>=0.40)].index)
    # ---- event counts per credited player-play
    m=L.merge(d[['game_id','play_id','sack','success']].rename(columns={'game_id':'game','play_id':'play'}),on=['game','play'])
    m['sack_e']=m.sack_x; m['hit_e']=np.where(m.sack_y==1,0,m.qb_hit); m['tfl_e']=m.tfl; m['pd_e']=m.pd; m['int_e']=m.int_; m['ff_e']=m.ff; m['fr_e']=m.fr_
    m['stop_e']=np.where((m.success==0)&(m.sack_y!=1),m.solo+0.5*m.ast,0.0)
    # ---- play-level regression frame
    fl=m.groupby(['game','play']).agg(tfl=('tfl_e','sum'),pd_=('pd_e','sum'),ff=('ff_e','sum'),fr=('fr_e','sum'),stop=('stop_e','sum'),tkl=('solo','sum')).reset_index()
    F=d.merge(fl,left_on=['game_id','play_id'],right_on=['game','play'],how='left').fillna({'tfl':0,'pd_':0,'ff':0,'fr':0,'stop':0})
    reg=pd.DataFrame(dict(y=F.y,f_sack=(F.sack==1).astype(float),f_hit=((F.qb_hit==1)&(F.sack!=1)).astype(float),f_tfl=(F.tfl>0).astype(float),f_pd=(F.pd_>0).astype(float),
        f_int=(F.interception==1).astype(float),f_ff=(F.ff>0).astype(float),f_fr=(F.fr>0).astype(float),f_stop=(F.stop>0).astype(float),
        c_pass=(F.play_type=='pass').astype(float),c_d2=(F.down==2).astype(float),c_d3=(F.down==3).astype(float),c_d4=(F.down==4).astype(float),
        c_dist=F.ydstogo.clip(upper=20)/10,c_yl=F.yardline_100/50,c_sg=F.shotgun.fillna(0)))
    # ---- snaps / game-level counts
    sn=sn[sn.game_type=='REG'].copy(); sn['pid']=sn.pfr_player_id.map(INV); sn=sn[sn.pid.notna()&(sn.defense_snaps>0)].copy()
    sn['pg']=sn.pid.map(lambda p:pgroup(p,edge)); sn=sn[sn.pg.notna()]; sn['week']=sn.game_id.str.split('_').str[1].astype(int)
    pgm=sn[['pid','game_id','week','team','pg','defense_snaps']].rename(columns={'game_id':'game'})
    gc=m.groupby(['pid','game'])[EV+['solo','ast','tfl','sack_x','qb_hit','pd','int_']].sum().reset_index().rename(columns={'sack_x':'sack'})
    gc['plain']=gc.solo+gc.ast+gc.tfl+gc.sack+gc.qb_hit+gc.pd+gc.int_
    res=dict(season=season,reg=reg,pgm=pgm,gc=gc); pickle.dump(res,open(cache_path,'wb')); print(f'  done {season}: {len(d)} plays, {len(gc)} player-games'); return res

R=[process_season(s) for s in SEASONS]
# ---------------- event weights (linear weights) ----------------
CT=['c_pass','c_d2','c_d3','c_d4','c_dist','c_yl','c_sg']; FL=list(PLAYFLAG.values())
def fit_weights(frames):
    D=pd.concat(frames,ignore_index=True); X=np.c_[np.ones(len(D)),D[FL+CT].values]; y=D.y.values
    b,*_=np.linalg.lstsq(X,y,rcond=None); res=y-X@b; s2=(res**2).sum()/(len(y)-X.shape[1]); se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
    return pd.Series(b[1:1+len(FL)],index=FL),pd.Series(se[1:1+len(FL)],index=FL),len(D)
W,SE,NP=fit_weights([r['reg'] for r in R]); BYS={r['season']:fit_weights([r['reg']])[0] for r in R}
WT=pd.DataFrame({'Event':[EVNAME[e] for e in EV],'Weight (EPA per event)':[W[PLAYFLAG[e]] for e in EV],'Std error':[SE[PLAYFLAG[e]] for e in EV]})
for s in SEASONS: WT[str(s)]=[BYS[s][PLAYFLAG[e]] for e in EV]
print(f'event weights pooled over {NP:,} plays:'); print(WT.round(3).to_string(index=False))
WV={e:W[PLAYFLAG[e]] for e in EV}
# ---------------- player-season tables ----------------
PSs=[]; SHs=[]; PRM=[]
for r in R:
    gc=r['gc'].copy(); gc['credit']=sum(gc[e]*WV[e] for e in EV); pgm=r['pgm']
    E,par=eb(gc[['pid','game','credit']],pgm); plain=gc[['pid','game','plain']].rename(columns={'plain':'credit'})
    tm=pgm.groupby(['pid','team']).defense_snaps.sum().reset_index().sort_values('defense_snaps').groupby('pid').tail(1).set_index('pid').team
    snp=pgm.groupby('pid').agg(snaps=('defense_snaps','sum'),pg=('pg','first')); snp['team']=tm
    per=lambda c:(c.groupby('pid').credit.sum()/snp.snaps*100).reindex(snp.index).fillna(0)
    PS=snp.copy(); PS['season']=r['season']; PS['Player']=[NAME.get(p,p) for p in PS.index]; PS['Pos']=[POS.get(p) for p in PS.index]
    PS['event_100']=per(gc[['pid','game','credit']]); PS['plain_100']=per(plain)
    for c_,n_ in [('dev','dev_100'),('lo','lo80'),('hi','hi80'),('tot','value_over_pos_avg'),('B','shrink_B')]: PS[n_]=E[c_].reindex(PS.index)
    PSs.append(PS[PS.snaps>=MIN_SNAPS].rename_axis('gsis_id').reset_index())
    SHs+= [(r['season'],)+x for x in split_half(gc[['pid','game','credit']],pgm,'event value')+split_half(plain,pgm,'plain events')]
    PRM.append(dict(season=r['season'],**{f'mean_{g}':v[0] for g,v in par.items()},**{f'tau_{g}':v[1]**.5 for g,v in par.items()}))
PS=pd.concat(PSs,ignore_index=True); SH=pd.DataFrame(SHs,columns=['Season','Metric','Pos Group','Players','Split-half r','Spearman-Brown'])
# ---------------- year-over-year / movers ----------------
METRICS={'event_100':'Event value /100 snaps','dev_100':'Shrunk event value vs pos avg /100','plain_100':'Plain events /100 (baseline)'}
pairs=[]
for s in SEASONS[:-1]:
    a=PS[PS.season==s]; b=PS[PS.season==s+1]
    if len(a)==0 or len(b)==0: continue
    mm=a.merge(b,on='gsis_id',suffixes=('_a','_b')); mm=mm[(mm.snaps_a>=YOY_SNAPS)&(mm.snaps_b>=YOY_SNAPS)&(mm.pg_a==mm.pg_b)].copy()
    mm['pair']=f'{s}->{s+1}'; mm['moved']=mm.team_a!=mm.team_b; pairs.append(mm)
Y=pd.concat(pairs,ignore_index=True)
def corr(x,y,method='pearson'):
    ok=x.notna()&y.notna(); return np.nan if ok.sum()<8 else x[ok].corr(y[ok],method=method)
yr=[]; mr=[]
for mk,ml in METRICS.items():
    for pg_ in ['DL','LB','CB','S']:
        sub=Y[Y.pg_a==pg_]
        for pr,g in [('All pairs',sub)]+[(p,sub[sub.pair==p]) for p in sub.pair.unique()]: yr.append((ml,pg_,pr,len(g),corr(g[mk+'_a'],g[mk+'_b']),corr(g[mk+'_a'],g[mk+'_b'],'spearman')))
        for lab,g in [('Same team',sub[~sub.moved]),('Changed team',sub[sub.moved])]: mr.append((ml,pg_,lab,len(g),corr(g[mk+'_a'],g[mk+'_b'])))
YOY=pd.DataFrame(yr,columns=['Metric','Pos Group','Season pair','Players','Pearson r','Spearman rho']); MOV=pd.DataFrame(mr,columns=['Metric','Pos Group','Group','Players','Pearson r'])
print(YOY[YOY['Season pair']=='All pairs'].round(2).to_string()); print(MOV.round(2).to_string())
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
    s.row_dimensions[1].height=42
    for row in df.itertuples(index=False): s.append([clean(v) for v in row])
    for j,cn in enumerate(df.columns,1):
        s.column_dimensions[CL(j)].width=(widths or {}).get(cn,13)
        for r in range(2,s.max_row+1):
            c=s.cell(r,j); c.font=bf
            if isinstance(c.value,float): c.number_format=fmt
    if freeze: s.freeze_panes=freeze
    s.auto_filter.ref=s.dimensions
out=PS.rename(columns={'season':'Season','team':'Team','pg':'Pos Group','snaps':'Def Snaps','plain_100':'Plain events/100','event_100':'Event value/100','dev_100':'Vs pos avg /100 (shrunk)','lo80':'80% Low','hi80':'80% High','value_over_pos_avg':'Value over pos avg (shrunk, total)','shrink_B':'Shrink weight (B)'})
out=out[['Player','Season','Team','Pos','Pos Group','Def Snaps','Plain events/100','Event value/100','Vs pos avg /100 (shrunk)','80% Low','80% High','Value over pos avg (shrunk, total)','Shrink weight (B)','gsis_id']].sort_values(['Season','Value over pos avg (shrunk, total)'],ascending=[False,False])
out.to_csv(os.path.join(WORK,'player_seasons_events.csv'),index=False)
sheet('Player Seasons',out,{'Player':22,'gsis_id':14},freeze='B2'); sheet('Event Weights',WT.round(4),{'Event':30},fmt='0.000')
sheet('YoY Stability',YOY.round(3),{'Metric':34,'Season pair':14}); sheet('Movers vs Stayers',MOV.round(3),{'Metric':34,'Group':16})
sheet('Split-Half by Season',SH.round(3),{'Metric':18}); sheet('Position Means',pd.DataFrame(PRM).round(3))
nt=wb.create_sheet('Notes')
notes=[('Event-weighted defensive value',''),
('Method','Each event (sack, non-sack QB hit, TFL, PD, INT, forced fumble, fumble recovery, stop) is valued at its league-average defense-view EPA from a regression with down/distance/field-position/shotgun/pass-run controls. Player value = sum(event count x weight) per 100 defensive snaps, shrunk toward the position-group mean.'),
('Stop','A solo tackle (1) or assist (0.5) on a play the offense failed (nflfastR success = 0), excluding sacks. Outcome-based, so it rewards being there when the offense failed; it is the weakest-defined event.'),
('Weights','Pooled across all seasons in the run (a handful of numbers on >150k plays), so the year-over-year test is not strictly out-of-time for the weights; the Event Weights tab shows each season separately so you can see how little they move.'),
('Baseline','Plain events/100 = solo + assist + TFL + sack + QB hit + PD + INT per 100 snaps, unweighted.'),
('Limits','Events are only what gets credited: coverage that prevents a catch, pressure with no hit, and run-fit discipline are invisible. Usage and role drive counts, so stability is partly role stability. Position group is from the current nflverse players table.'),
('Contracts','player_seasons_events.csv is keyed by gsis_id + season for joining to contract data.')]
for r,(a,b) in enumerate(notes,1):
    nt.cell(r,1,a).font=Font(name='Arial',size=12 if r==1 else 10,bold=True); nt.cell(r,1).alignment=Alignment(vertical='top')
    if b: c=nt.cell(r,2,b); c.font=bf; c.alignment=Alignment(wrap_text=True,vertical='top')
nt.column_dimensions['A'].width=22; nt.column_dimensions['B'].width=120
wb.save(os.path.join(WORK,'Event_Value_Multi_Season.xlsx')); print('saved Event_Value_Multi_Season.xlsx and player_seasons_events.csv',len(out))
