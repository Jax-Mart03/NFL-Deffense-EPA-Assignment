"""
Shared EPA credit v2  -  league-wide, regular season, nflverse data.

1. Conserved split with weights learned from data
   Every pass/run play's defense-view EPA (y = -EPA) is split into pieces that sum exactly to y:
     PASS  : pressure piece (learned: EPA value of a sack / QB hit vs a clean dropback, with context controls)
             YAC piece      (exact: -yac_epa on completions)
             coverage piece (what is left)
     RUN   : layer-cake. League regression of y on the depth of the stop (DL / LB / DB tackler) + context.
             DL layer gets the baseline plus the cost of the run reaching the second level;
             LB layer gets the extra cost of reaching the secondary;
             the layer that made the stop gets the play-specific residual.
   Each piece is handed to the credited defenders who actually took part in it, using the credit formula
   credit = piece x (role weight / sum of role weights of credited players for that piece).
   A piece with no credited player goes to a TEAM / unobserved bucket, so  sum(players) + TEAM = sum(y).
2. Individuals separate from position average
   Credit per 100 defensive snaps, shrunk toward the position-group mean with an empirical-Bayes
   (DerSimonian-Laird) random-effects model; ratio-estimator variance from game-level data.
"""
import pandas as pd, numpy as np, re, io, urllib.request, gzip, warnings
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
warnings.filterwarnings('ignore')
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
SEASON=2025; MIN_SNAPS=100

pbp=pd.read_csv(get(f'pbp_{SEASON}.csv.gz',BASE+f'pbp/play_by_play_{SEASON}.csv.gz'),low_memory=False)
pl=pd.read_csv(get('players.csv',BASE+'players/players.csv'),usecols=['gsis_id','pfr_id','display_name','position','ngs_position'])
sn=pd.read_csv(get(f'snap_counts_{SEASON}.csv',BASE+f'snap_counts/snap_counts_{SEASON}.csv'))

d=pbp[(pbp.season_type=='REG')&(pbp.play_type.isin(['pass','run']))&pbp.epa.notna()].copy().reset_index(drop=True)
d['y']=-d.epa
POS=dict(zip(pl.gsis_id,pl.position)); NAME=dict(zip(pl.gsis_id,pl.display_name)); PFR=dict(zip(pl.gsis_id,pl.pfr_id)); NGS=dict(zip(pl.gsis_id,pl.ngs_position))
POS={k:('S' if v=='SAF' else v) for k,v in POS.items()}
def grp(p):
    if p in('DE','DT','NT','DL'): return 'DL'
    if p in('OLB','ILB','MLB','LB'): return 'LB'
    if p in('CB','S','FS','SS','DB'): return 'DB'
    return None

# ---------------- scenario (kept for reporting) ----------------
def scen(r):
    if r.play_type=='pass':
        if r.sack==1: return 'Sack'
        if r.interception==1: return 'Interception'
        hit=isinstance(r.qb_hit_1_player_id,str)
        if r.complete_pass==1:
            if hit: return 'Complete - Pressured'
            return 'Complete - YAC-driven' if r.yac_epa>r.air_epa else 'Complete - Air-driven'
        return 'Incomplete - Pressured' if hit else 'Incomplete - Clean'
    if r.qb_scramble==1: return 'QB Scramble'
    if r.run_gap=='end': return 'Run - Outside'
    if r.run_gap=='tackle': return 'Run - Tackle'
    return 'Run - Inside'
d['scen']=d.apply(scen,axis=1)

# ---------------- credit rows ----------------
roles=[('sack_player','sack',1.0),('half_sack_1_player','sack',0.5),('half_sack_2_player','sack',0.5),
 ('qb_hit_1_player','qb_hit',1),('qb_hit_2_player','qb_hit',1),('tackle_for_loss_1_player','tfl',1),('tackle_for_loss_2_player','tfl',1),
 ('solo_tackle_1_player','solo',1),('solo_tackle_2_player','solo',1),('assist_tackle_1_player','ast',1),('assist_tackle_2_player','ast',1),
 ('assist_tackle_3_player','ast',1),('assist_tackle_4_player','ast',1),('pass_defense_1_player','pd',1),('pass_defense_2_player','pd',1),
 ('interception_player','int_',1),('forced_fumble_player_1_player','ff',1),('fumble_recovery_1_player','fr_',1)]
cols=['solo','ast','tfl','sack','qb_hit','pd','int_','ff','fr_']
rec=[]
for r in d.itertuples(index=False):
    dd={}
    for c,k,w in roles:
        pid=getattr(r,c+'_id',None)
        if isinstance(pid,str):
            if k=='fr_' and getattr(r,'fumble_recovery_1_team',None)!=r.defteam: continue
            dd.setdefault(pid,{}); dd[pid][k]=dd[pid].get(k,0)+w
    for pid,v in dd.items():
        rec.append(dict(game=r.game_id,play=r.play_id,team=r.defteam,pid=pid,pos=POS.get(pid),pt=r.play_type,
                        **{k:v.get(k,0) for k in cols}))
L=pd.DataFrame(rec); L['grp']=L.pos.map(grp); L=L[L.grp.notna()].copy()      # drops offense players who tackle after turnovers
tot=L.groupby('pid')[cols].sum(); rush=tot.sack+tot.qb_hit
edge=set(rush[(rush>=10)&(rush/tot.sum(axis=1)>=0.40)].index)                    # edge rushers listed as LB -> DL group
L.loc[(L.pid.isin(edge)|(L.pid.map(NGS)=='EDGE'))&(L.grp=='LB'),'grp']='DL'   # nflverse NGS 'EDGE' label first, data rule as fallback
def pg(r): return 'DL' if r.grp=='DL' else ('LB' if r.grp=='LB' else ('CB' if r.pos=='CB' else 'S'))
L['pg']=L.apply(pg,axis=1)
L['w_rush']=L.sack+L.qb_hit; L['w_tkl']=L.solo+L.tfl.clip(upper=1)*0+0.5*L.ast   # solo 1, assist 0.5
L['w_cov']=L.pd+L.int_+L.ff+L.fr_

# ---------------- learn parameters ----------------
def dummies(df,cols_,ref=None):
    return pd.get_dummies(df[cols_].astype(str),drop_first=False).astype(float)
def ols(X,y):
    A=np.c_[np.ones(len(y)),X]; b,*_=np.linalg.lstsq(A,y,rcond=None); return b
# pass: pressure values
P=d[d.play_type=='pass'].copy()
P['hit']=((P.qb_hit==1)&(P.sack==0)).astype(float); P['sk']=(P.sack==1).astype(float)
ctx=lambda df: np.c_[(df.down==2),(df.down==3),(df.down==4),df.ydstogo.clip(upper=20)/10,df.yardline_100/50,df.shotgun.fillna(0)].astype(float)
b=ols(np.c_[P.sk,P.hit,ctx(P)],P.y.values); BETA_SACK,BETA_HIT=b[1],b[2]
# run: layer cake
layer_depth={'DL':0,'LB':1,'DB':2}
T=L[(L.solo+L.ast+L.tfl)>0].copy(); T['dep']=T.grp.map(layer_depth)
lay=T.groupby(['game','play']).dep.max().rename('layer').reset_index()
R=d[d.play_type=='run'].merge(lay,left_on=['game_id','play_id'],right_on=['game','play'],how='inner')
gapd=pd.get_dummies(R.run_gap.fillna('none'),drop_first=True).astype(float)
def rctx(df):
    g=pd.get_dummies(df.run_gap.fillna('none')).reindex(columns=gapd.columns.tolist(),fill_value=0).astype(float).values
    return np.c_[g,df.qb_scramble.fillna(0),(df.down==2),(df.down==3),(df.down==4),df.ydstogo.clip(upper=20)/10,df.yardline_100/50].astype(float)
Xr=np.c_[(R.layer==1),(R.layer==2),rctx(R)].astype(float); br=ols(Xr,R.y.values)
B_LB,B_DB=br[1],br[2]; INC_LB,INC_DB=B_LB,B_DB-B_LB
gam=br[3:]
print(f'pressure value: sack {BETA_SACK:.3f}  hit {BETA_HIT:.3f}   |  run layers: LB stop {B_LB:.3f}  DB stop {B_DB:.3f}  (vs DL stop)')

# ---------------- distribute pieces ----------------
Lg={k:g for k,g in L.groupby(['game','play'])}
EMPTY=L.iloc[0:0].copy()
out=[]; UN=[]          # out: credited pieces; UN: pieces nobody was credited for (the Team bucket), kept by type
def split(piece,rows,wcol,ptype):
    global unassigned
    if piece==0: return
    s_=rows[wcol].sum() if (rows is not None and len(rows)>0) else 0
    if s_<=0:
        UN.append((gm,pl_,dt,ptype,piece)); unassigned+=piece; return
    for pid,pgp,wi in zip(rows.pid,rows.pg,rows[wcol].values):
        if wi>0: out.append((pid,gm,piece*wi/s_,sc,pgp,ptype))
unassigned=0.0; poolsum=0.0
for r in d.itertuples(index=False):
    gm,pl_,dt=r.game_id,r.play_id,r.defteam; sc=r.scen; y=r.y; poolsum+=y
    g=Lg.get((gm,pl_)); g=EMPTY if g is None else g
    if r.play_type=='pass':
        rp=(BETA_SACK if r.sack==1 else 0)+(BETA_HIT if (r.qb_hit==1 and r.sack==0) else 0)
        ap=-r.yac_epa if (r.complete_pass==1 and pd.notna(r.yac_epa)) else 0.0
        cp=y-rp-ap
        rr=g[g.w_rush>0]; tt=g[g.w_tkl>0]; cc=g[g.w_cov>0]
        split(rp,rr,'w_rush','rush'); split(ap,tt,'w_tkl','yac')
        if len(cc)>0: split(cp,cc,'w_cov','cov')
        elif r.complete_pass==1 and len(tt)>0: split(cp,tt,'w_tkl','cov')
        else: split(cp,EMPTY,'w_tkl','cov')
    else:
        tkm=(g.solo+g.ast+g.tfl)>0 if len(g)>0 else None
        tk=g[tkm] if len(g)>0 else g
        k=tk.grp.map(layer_depth).max() if len(tk)>0 else 2        # no tackler (e.g. a long TD run): treated as a stop at DB level or beyond
        row=pd.DataFrame([r._asdict()])
        fit_dl=br[0]+rctx(row)[0]@gam
        fit_k=fit_dl+(B_LB if k==1 else 0)+(B_DB if k==2 else 0)
        e=y-fit_k
        dl=tk[tk.grp=='DL']; lb=tk[tk.grp=='LB']; db=tk[tk.grp=='DB']
        pieceDL=fit_dl+(INC_LB if k>=1 else 0); pieceLB=INC_DB if k==2 else 0.0
        split(pieceDL,dl,'w_tkl','runDL')
        if pieceLB!=0: split(pieceLB,lb,'w_tkl','runLB')
        split(e,{0:dl,1:lb,2:db}[k],'w_tkl',f'runTk{k}')
C=pd.DataFrame(out,columns=['pid','game','credit','scen','pg','ptype'])
UNdf=pd.DataFrame(UN,columns=['game','play','team','ptype','amt'])
print('pool',round(poolsum,2),'players',round(C.credit.sum(),2),'team/unassigned',round(unassigned,2),'check',round(poolsum-C.credit.sum()-unassigned,6))
import pickle; pickle.dump(dict(C=C,UN=UNdf,L=L,d=d,pool=poolsum,unassigned=unassigned,POS=POS,NGS=NGS,NAME=NAME,PFR=PFR,edge=edge),open(os.path.join(WORK,'v2_state.pkl'),'wb'))

# ---------------- diagnostics on the TEAM bucket ----------------
cred_keys=set(Lg.keys())
d['has_credit']=[(g,p) in cred_keys for g,p in zip(d.game_id,d.play_id)]
d['td']=np.where(d.play_type=='pass',d.pass_touchdown.fillna(0),d.rush_touchdown.fillna(0))
nocredit_y=d.loc[~d.has_credit,'y'].sum(); td_y=d.loc[d.td==1,'y'].sum(); td_nocred=d.loc[(d.td==1)&(~d.has_credit),'y'].sum()

# ---------------- player table (offense-perspective involvement stats, as in the Lions sheet) ----------------
Lp=L.merge(d[['game_id','play_id','epa','success','yards_gained','td']].rename(columns={'game_id':'game','play_id':'play'}),on=['game','play'])
Lp['ptd']=np.where(Lp.pt=='pass',Lp.td,0); Lp['rtd']=np.where(Lp.pt=='run',Lp.td,0)
Lp['yp']=np.where(Lp.pt=='pass',Lp.yards_gained,0); Lp['yr']=np.where(Lp.pt=='run',Lp.yards_gained,0)
Lp['epa_p']=np.where(Lp.pt=='pass',Lp.epa,np.nan); Lp['epa_r']=np.where(Lp.pt=='run',Lp.epa,np.nan)
Lp['n_p']=(Lp.pt=='pass').astype(int)
gb=Lp.groupby('pid')
T_=gb[cols].sum()
T_['Plays Credited']=gb.size(); T_['Total EPA']=gb.epa.sum(); T_['EPA/Play']=gb.epa.mean(); T_['Success %']=gb.success.mean()
T_['EPA/Pass']=gb.epa_p.mean(); T_['EPA/Rush']=gb.epa_r.mean()
T_['Pass Yards']=gb.yp.sum(); T_['Pass TD']=gb.ptd.sum(); T_['Rush Yards']=gb.yr.sum(); T_['Rush TD']=gb.rtd.sum()
T_['Int %']=T_.int_/gb.n_p.sum().replace(0,np.nan)
T_['Comb Tkl']=T_.solo+T_.ast
T_['Player']=[NAME.get(p,p) for p in T_.index]; T_['Pos']=[POS.get(p) for p in T_.index]
T_['Team']=gb.team.agg(lambda x:x.mode().iloc[0]); T_['Pos Group']=gb.pg.first()
sn=sn[sn.game_type=='REG'].copy(); inv={v:k for k,v in PFR.items() if isinstance(v,str)}
sn['pid']=sn.pfr_player_id.map(inv); sn=sn[sn.pid.notna()&(sn.defense_snaps>0)]
T_['Def Snaps']=sn.groupby('pid').defense_snaps.sum().reindex(T_.index)
cr=C.groupby('pid').credit.sum(); T_['Shared Credit (v2)']=cr.reindex(T_.index).fillna(0)
T_['Credit /100 Snaps']=T_['Shared Credit (v2)']/T_['Def Snaps']*100

# ---------------- empirical-Bayes separation from position average ----------------
pg_of=T_['Pos Group'].to_dict()
cg=C.groupby(['pid','game']).credit.sum().rename('credit').reset_index()
pgm=sn[['pid','game_id','defense_snaps']].rename(columns={'game_id':'game'}).merge(cg,on=['pid','game'],how='left').fillna({'credit':0})
rows=[]
for pid,g in pgm.groupby('pid'):
    if pid not in pg_of or g.defense_snaps.sum()<MIN_SNAPS or len(g)<3: continue
    S=g.defense_snaps.sum(); x=g.credit.sum()/S
    res=g.credit-x*g.defense_snaps; G=len(g)
    v=(G/(G-1))*(res**2).sum()/S**2
    rows.append((pid,pg_of[pid],S,x*100,v*100**2))
E=pd.DataFrame(rows,columns=['pid','pg','snaps','x','v'])
par={}
for g_,e in E.groupby('pg'):
    w=1/e.v; mu=(w*e.x).sum()/w.sum(); Q=(w*(e.x-mu)**2).sum(); k=len(e)
    tau2=max(0.0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum()))
    w2=1/(e.v+tau2); mu=(w2*e.x).sum()/w2.sum()
    par[g_]=(mu,tau2,k)
E['mu']=E.pg.map(lambda g:par[g][0]); E['tau2']=E.pg.map(lambda g:par[g][1])
E['B']=E.tau2/(E.tau2+E.v); E['theta']=E.mu+E.B*(E.x-E.mu); E['dev']=E.theta-E.mu
E['sd']=np.sqrt(E.B*E.v); E['lo']=E.dev-1.2816*E.sd; E['hi']=E.dev+1.2816*E.sd; E['tot']=E.dev*E.snaps/100
E=E.set_index('pid')
for c_,n_ in [('theta','Shrunk Credit /100 Snaps'),('dev','vs Pos Avg /100 Snaps (shrunk)'),('lo','80% Low'),('hi','80% High'),('tot','EPA Over Pos Avg (shrunk, total)'),('B','Shrink Weight (B)')]:
    T_[n_]=E[c_].reindex(T_.index)
print({k:(round(v[0],3),round(v[1]**.5,3),v[2]) for k,v in par.items()})

# effective group shares by scenario
eff=C.groupby(['scen','pg']).credit.sum().unstack(fill_value=0)
pool_s=d.groupby('scen').y.sum(); eff['Team / unobserved']=pool_s-eff.sum(axis=1); eff['Pool (def view)']=pool_s; eff['Plays']=d.groupby('scen').size()

# ---------------- write workbook ----------------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as CL
OUT=os.path.join(WORK,'League_Player_Credit_2025.xlsx')
order=['Player','Team','Pos','Pos Group','Def Snaps','solo','ast','Comb Tkl','tfl','sack','qb_hit','pd','int_','ff','fr_','Plays Credited','EPA/Play','Total EPA','Success %','EPA/Pass','EPA/Rush','Pass Yards','Pass TD','Rush Yards','Rush TD','Int %',
       'Shared Credit (v2)','Credit /100 Snaps','Shrunk Credit /100 Snaps','vs Pos Avg /100 Snaps (shrunk)','80% Low','80% High','EPA Over Pos Avg (shrunk, total)','Shrink Weight (B)']
ren={'solo':'Solo','ast':'Ast','tfl':'TFL','sack':'Sacks','qb_hit':'QB Hits','pd':'PD','int_':'INT','ff':'FF','fr_':'FR'}
O=T_[order].rename(columns=ren)
O=O.sort_values('EPA Over Pos Avg (shrunk, total)',ascending=False,na_position='last')
wb=Workbook(); ws=wb.active; ws.title='Player Credit'
hf=Font(name='Arial',size=10,bold=True,color='FFFFFF'); hfill=PatternFill('solid',fgColor='1F3864'); bf=Font(name='Arial',size=10)
ws.append(list(O.columns))
for c in ws[1]: c.font=hf; c.fill=hfill; c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
ws.row_dimensions[1].height=54
fm={'EPA/Play':'0.000','Total EPA':'0.00','Success %':'0.0%','EPA/Pass':'0.000','EPA/Rush':'0.000','Int %':'0.0%','Shared Credit (v2)':'0.00','Credit /100 Snaps':'0.000','Shrunk Credit /100 Snaps':'0.000',
    'vs Pos Avg /100 Snaps (shrunk)':'0.000','80% Low':'0.000','80% High':'0.000','EPA Over Pos Avg (shrunk, total)':'0.00','Shrink Weight (B)':'0.00','Sacks':'0.0','Def Snaps':'#,##0','Pass Yards':'#,##0','Rush Yards':'#,##0'}
for row in O.itertuples(index=False):
    ws.append([None if (isinstance(v,float) and np.isnan(v)) else (float(v) if isinstance(v,(np.floating,)) else (int(v) if isinstance(v,np.integer) else v)) for v in row])
for j,cn in enumerate(O.columns,1):
    ws.column_dimensions[CL(j)].width=22 if cn=='Player' else 11
    for r in range(2,ws.max_row+1):
        c=ws.cell(r,j); c.font=bf
        if cn in fm: c.number_format=fm[cn]
ws.column_dimensions['Q'].width=11; ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
lp=wb.create_sheet('Learned Parameters')
def put(r,vals,bold=False,fmt=None):
    for j,v in enumerate(vals,1):
        c=lp.cell(r,j,v); c.font=Font(name='Arial',size=10,bold=bold)
        if fmt and j>1 and isinstance(v,(int,float)): c.number_format=fmt
lp['A1']='Learned parameters (2025 regular season, league-wide)'; lp['A1'].font=Font(name='Arial',size=13,bold=True)
put(3,['Pass: pressure value (defense-view EPA vs a clean dropback, context-adjusted)'],True)
put(4,['Sack',BETA_SACK],fmt='0.000'); put(5,['QB hit (no sack)',BETA_HIT],fmt='0.000')
put(7,['Run: cost of where the stop happens, relative to a stop by the DL (defense-view EPA)'],True)
put(8,['Stopped at LB level',B_LB],fmt='0.000'); put(9,['Stopped at DB level',B_DB],fmt='0.000'); put(10,['Extra cost of getting from LB level to DB level',B_DB-B_LB],fmt='0.000')
put(12,['Conservation check (defense-view EPA, all pass/run plays)'],True)
put(13,['Total pool',poolsum],fmt='0.0'); put(14,['Credited to players',float(C.credit.sum())],fmt='0.0'); put(15,['Team / unobserved bucket',unassigned],fmt='0.0')
put(16,['  of which: plays with no credited defender',nocredit_y],fmt='0.0'); put(17,['All touchdown plays (for scale)',td_y],fmt='0.0'); put(18,['  of which: touchdowns with no credited defender',td_nocred],fmt='0.0')
put(20,['Effective share of EPA by position group, by scenario (learned; sums with Team bucket to the pool)'],True)
hdr=['Scenario']+[c for c in eff.columns]; put(21,hdr,True)
for i,(sc_,row) in enumerate(eff.iterrows()):
    put(22+i,[sc_]+[float(v) for v in row.values],fmt='0.0')
r0=22+len(eff)+2
put(r0,['Random-effects model by position group (credit per 100 defensive snaps)'],True)
put(r0+1,['Group','Mean','Between-player SD (tau)','Players'],True)
for i,(g_,(mu,t2,k)) in enumerate(sorted(par.items())): put(r0+2+i,[g_,mu,t2**.5,k],fmt='0.000')
lp.column_dimensions['A'].width=70
for col in 'BCDEFGHIJ': lp.column_dimensions[col].width=16
nt=wb.create_sheet('Notes')
notes=[('Shared EPA credit v2 – league-wide, 2025 regular season',''),
('Data','nflverse play-by-play (pass and run plays with EPA), players table, and snap counts. Script: shared_epa_credit_v2.py.'),
('Conserved split','Each play\'s defense-view EPA (-EPA) is split into pieces that add back to the play total. Pass: pressure piece (learned), YAC piece (exact, -yac_epa), coverage piece (remainder). Run: layer-cake from the depth of the stop (DL/LB/DB), learned by regression with context controls. Pieces with no credited defender go to a Team / unobserved bucket, so players + Team = pool exactly.'),
('Credit formula','credit = piece x (role weight / sum of role weights of credited players for that piece). Pass rush weights: sack 1, QB hit 1. Tackling weights: solo 1, assist 0.5. Coverage weights: PD, INT, forced fumble, fumble recovery 1 each; on a completion with none of those, the tacklers get the coverage piece.'),
('Team bucket','Large and negative by design: the worst plays (touchdowns, long gains with no tackler) have no credited defender. Player credit is therefore credit on plays where someone did something, and is best used for comparing players within a position, not as a full accounting of defensive value.'),
('Separation from position average','Credit per 100 defensive snaps (nflverse snap counts), shrunk toward the position-group mean with an empirical-Bayes random-effects model. Player variance uses game-level data (ratio estimator). Only players with at least 100 snaps and 3 games get a shrunk value. 80% intervals are approximate. Position groups: DL (incl. edge rushers listed as LB), LB, CB, S.'),
('Edge rule','Players labelled EDGE in the nflverse players table (ngs_position) are placed in the DL group even when listed as LB/OLB; as a fallback, LB/OLB with at least 10 sacks+QB hits and 40%+ of their credits as pass rush are also DL.'),
('Offense-perspective columns','EPA/Play, Total EPA, Success %, EPA/Pass, EPA/Rush, yards and TDs are from the offense perspective over pass/run plays on which the player was credited, as in the Lions sheet. Lower EPA = better for the defense.'),
('Not included','Penalties (needs a team-to-player parse of penalty text) and anything that requires on-field participation data.')]
for r,(a,b) in enumerate(notes,1):
    nt.cell(r,1,a).font=Font(name='Arial',size=12 if r==1 else 10,bold=True); nt.cell(r,1).alignment=Alignment(vertical='top')
    if b: c=nt.cell(r,2,b); c.font=bf; c.alignment=Alignment(wrap_text=True,vertical='top')
nt.column_dimensions['A'].width=30; nt.column_dimensions['B'].width=120
wb.save(OUT); print('saved',OUT,len(O))
print('nocredit_y',round(nocredit_y,1),'td_y',round(td_y,1),'td_nocred',round(td_nocred,1))
