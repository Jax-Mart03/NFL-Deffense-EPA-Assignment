import os, pandas as pd, numpy as np, pickle, matplotlib
WORK=os.path.dirname(os.path.abspath(__file__))   # run the three analysis scripts first (in this folder), then this one
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=os.path.join(WORK,'..','figures')+os.sep; RES=os.path.join(WORK,'..','results')+os.sep; os.makedirs(OUT,exist_ok=True); os.makedirs(RES,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':12,'figure.dpi':100})
NAVY,TEAL,GRAY,ORANGE,RED='#1F3864','#2A9D8F','#9AA5B1','#E9A23B','#C0392B'
SRC='Source: nflverse play-by-play, snap counts and participation, 2021-2025 regular seasons'
def foot(fig,txt=SRC): fig.text(0.01,0.01,txt,fontsize=7.5,color='#666666')
POSO=['DL','LB','S','CB']
# ---------- data ----------
ms=pd.ExcelFile(os.path.join(WORK,'Multi_Season_Player_Value.xlsx')); yo=ms.parse('YoY Stability'); yo=yo[yo['Season pair']=='All pairs']
mv=ms.parse('Movers vs Stayers')
ev=pd.ExcelFile(os.path.join(WORK,'Event_Value_Multi_Season.xlsx')); ye=ev.parse('YoY Stability'); ye=ye[ye['Season pair']=='All pairs']; wts=ev.parse('Event Weights')
g=lambda df,m,p: float(df[(df.Metric==m)&(df['Pos Group']==p)]['Pearson r'].iloc[0])
credit=[g(yo,'Shrunk vs pos avg /100',p) for p in POSO]; plain=[g(yo,'Plain events /100 (baseline)',p) for p in POSO]; evw=[g(ye,'Shrunk event value vs pos avg /100',p) for p in POSO]
# ---------- fig 1 ----------
fig,ax=plt.subplots(figsize=(8,4.6)); x=np.arange(4); w=0.26
for i,(v,l,c) in enumerate([(credit,'EPA credit (shrunk)',NAVY),(evw,'Event-weighted (shrunk)',TEAL),(plain,'Plain event count (baseline)',GRAY)]):
    b=ax.bar(x+(i-1)*w,v,w,label=l,color=c)
    for r_,val in zip(b,v): ax.text(r_.get_x()+r_.get_width()/2,val+0.01,f'{val:.2f}',ha='center',fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(POSO); ax.set_ylabel('Year-over-year correlation'); ax.set_ylim(0,0.62); ax.legend(frameon=False,loc='upper right',fontsize=8)
ax.set_title('Plain event counts were at least as stable as the EPA models at every position'); foot(fig,SRC+'; 4 season pairs, 250+ snaps both years'); fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(OUT+'fig1_yoy_stability_by_position.png',dpi=200); plt.close()
# ---------- fig 2 movers ----------
def mvv(m,p,gp): return float(mv[(mv.Metric==m)&(mv['Pos Group']==p)&(mv.Group==gp)]['Pearson r'].iloc[0])
fig,axs=plt.subplots(1,2,figsize=(9,4.4),sharey=True)
for ax,(m,t) in zip(axs,[('Shrunk vs pos avg /100','EPA credit (shrunk)'),('Plain events /100 (baseline)','Plain event count')]):
    s=[mvv(m,p,'Same team') for p in POSO]; c=[mvv(m,p,'Changed team') for p in POSO]
    ax.bar(x-0.19,s,0.38,color=NAVY,label='Stayed with team'); ax.bar(x+0.19,c,0.38,color=ORANGE,label='Changed team')
    for xi,(a,b_) in enumerate(zip(s,c)): ax.text(xi-0.19,a+0.01,f'{a:.2f}',ha='center',fontsize=8); ax.text(xi+0.19,b_+0.01,f'{b_:.2f}',ha='center',fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(POSO); ax.set_title(t,fontsize=11)
axs[0].set_ylabel('Year-over-year correlation'); axs[0].legend(frameon=False,fontsize=8); axs[0].set_ylim(0,0.62)
fig.suptitle('The EPA credit loses signal when a player changes teams; plain counts do not',fontweight='bold',fontsize=12); foot(fig,SRC+'; mover samples are small (70-180 players per group)'); fig.tight_layout(rect=(0,0.03,1,0.95)); fig.savefig(OUT+'fig2_movers_vs_stayers.png',dpi=200); plt.close()
# ---------- fig 3 event type ----------
rows=[]
for s in [2021,2022,2023,2024,2025]:
    r=pickle.load(open(os.path.join(WORK,'cache',f'events_{s}.pkl'),'rb')); gc=r['gc']; pgm=r['pgm']
    a=gc.groupby('pid')[['solo','ast','tfl','sack','qb_hit','pd','int_']].sum(); snp=pgm.groupby('pid').agg(snaps=('defense_snaps','sum'),pg=('pg','first'))
    tm=pgm.groupby(['pid','team']).defense_snaps.sum().reset_index().sort_values('defense_snaps').groupby('pid').tail(1).set_index('pid').team
    d=snp.join(a).fillna(0); d['season']=s
    d['Tackles']=(d.solo+d.ast)/d.snaps*100; d['Disruptive events']=(d.tfl+d.sack+d.qb_hit+d.pd+d.int_)/d.snaps*100; d['Sacks + hits']=(d.sack+d.qb_hit)/d.snaps*100; d['PD + INT']=(d.pd+d.int_)/d.snaps*100
    rows.append(d[d.snaps>=100].reset_index())
P=pd.concat(rows); pairs=[]
for s in [2021,2022,2023,2024]:
    m=P[P.season==s].merge(P[P.season==s+1],on='pid',suffixes=('_a','_b')); pairs.append(m[(m.snaps_a>=250)&(m.snaps_b>=250)&(m.pg_a==m.pg_b)])
Y=pd.concat(pairs); evt=['Tackles','Disruptive events','Sacks + hits','PD + INT']
dec=pd.DataFrame({k:[Y[Y.pg_a==p][k+'_a'].corr(Y[Y.pg_a==p][k+'_b']) for p in POSO] for k in evt},index=POSO); dec.round(3).to_csv(RES+'stability_by_event_type.csv')
fig,ax=plt.subplots(figsize=(8.6,4.6)); w=0.2; cols=[GRAY,NAVY,TEAL,ORANGE]
for i,k in enumerate(evt):
    b=ax.bar(x+(i-1.5)*w,dec[k].values,w,label=k,color=cols[i])
    for r_,val in zip(b,dec[k].values): ax.text(r_.get_x()+r_.get_width()/2,val+0.01,f'{val:.2f}',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(POSO); ax.set_ylabel('Year-over-year correlation (per 100 snaps)'); ax.set_ylim(0,0.72); ax.legend(frameon=False,ncol=4,fontsize=8,loc='upper right')
ax.set_title('Tackles repeat everywhere (role); real disruption repeats only for pass rushers'); foot(fig,SRC+'; 250+ snaps both years'); fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(OUT+'fig3_stability_by_event_type.png',dpi=200); plt.close()
# ---------- fig 4 pass-rush scatter ----------
pr=pd.read_csv(os.path.join(WORK,'pass_rush_player_seasons.csv')); pr=pr[pr['Pass snaps']>=300]
a=pr.merge(pr.assign(Season=pr.Season-1),on=['gsis_id','Season'],suffixes=('_a','_b')); a=a[a.Group_a==a.Group_b]
fig,axs=plt.subplots(1,2,figsize=(9.4,4.6))
for ax,grp,c in zip(axs,['EDGE','IDL'],[NAVY,TEAL]):
    d=a[a.Group_a==grp]; xx=d['Pass-rush value /100_a']; yy=d['Pass-rush value /100_b']; r=xx.corr(yy)
    ax.scatter(xx,yy,s=16,alpha=0.55,color=c); lim=max(xx.max(),yy.max())*1.05; ax.plot([0,lim],[0,lim],color='#999999',lw=0.8,ls='--')
    m_,b_=np.polyfit(xx,yy,1); ax.plot([0,lim],[b_,b_+m_*lim],color=RED,lw=1.3)
    ax.set_title(f'{grp}: r = {r:.2f} (n = {len(d)})',fontsize=11); ax.set_xlabel('Pass-rush value per 100 pass snaps, year t'); ax.set_xlim(0,lim); ax.set_ylim(0,lim)
axs[0].set_ylabel('Year t+1')
fig.suptitle('Pass rush repeats: edge rushers more than interior linemen',fontweight='bold',fontsize=12); foot(fig,SRC+'; players with 300+ pass snaps in both seasons; dashed = no change'); fig.tight_layout(rect=(0,0.03,1,0.94)); fig.savefig(OUT+'fig4_pass_rush_yoy_scatter.png',dpi=200); plt.close()
# ---------- fig 5 team validity ----------
pw=pd.ExcelFile(os.path.join(WORK,'Pass_Rush_Value_EDGE_IDL.xlsx')); tv=pw.parse('Team Validity')
labs=['Pass-rush\npoints','Sack+hit\nrate','Defense EPA\n(all causes)']; xx=np.arange(3); w=0.26
fig,ax=plt.subplots(figsize=(8,4.5))
for i,(c,l,col) in enumerate([('r: lineup value (prior-yr shrunk)','Lineup value (shrunk)',NAVY),('r: lineup plain sacks+hits (prior-yr)','Lineup plain sacks+hits',TEAL),('r: team own prior-yr result','Team\'s own prior-year result',GRAY)]):
    v=tv[c].values; b=ax.bar(xx+(i-1)*w,v,w,label=l,color=col)
    for r_,val in zip(b,v): ax.text(r_.get_x()+r_.get_width()/2,val+0.006,f'{val:.2f}',ha='center',fontsize=8)
ax.axhline(0.17,color=RED,lw=0.9,ls='--',label='r = 0.17: p = 0.05 threshold (128 team-seasons)')
ax.set_xticks(xx); ax.set_xticklabels(labs); ax.set_ylabel('Correlation with next-season team result'); ax.set_ylim(0,0.38); ax.legend(frameon=False,fontsize=8,loc='upper right')
ax.set_title('Last year\'s player data predicts next year\'s team pass rush, modestly'); foot(fig,SRC+'; 128 team-seasons, 4 season pairs'); fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(OUT+'fig5_team_validity.png',dpi=200); plt.close()
# ---------- fig 6 contract screen ----------
sc=pw.parse('Contract Screen 2025'); pl=pw.parse('Pay Line')
fig,axs=plt.subplots(1,2,figsize=(10.4,5),sharey=False)
lab={'EDGE':['Micah Parsons','T.J. Watt','Aidan Hutchinson','Myles Garrett','Chase Young','Von Miller','Byron Young','Will Anderson Jr.','James Pearce Jr.'],'IDL':['Jeffery Simmons','Zach Allen','Dexter Lawrence','Javon Kinlaw','Alim McNeill']}
for ax,grp in zip(axs,['EDGE','IDL']):
    d=sc[sc.Group==grp]; v=d[d['Deal type']=='Veteran deal']; r=d[d['Deal type']=='Rookie deal']
    ax.scatter(v['Value over group avg (shrunk, EPA)'],v['APY ($M)'],s=26,color=NAVY,alpha=0.75,label='Veteran deal'); ax.scatter(r['Value over group avg (shrunk, EPA)'],r['APY ($M)'],s=26,color=ORANGE,alpha=0.85,marker='D',label='Rookie deal')
    row=pl[pl.Group==grp].iloc[0]; cap=287.0; xs=np.linspace(d['Value over group avg (shrunk, EPA)'].min(),d['Value over group avg (shrunk, EPA)'].max(),50)
    ax.plot(xs,(row.iloc[2]+row.iloc[3]*xs)*cap,color=RED,lw=1.4,label='Veteran pay line')
    for nm in lab[grp]:
        q=d[d.Player==nm]
        if len(q): ax.annotate(nm,(q['Value over group avg (shrunk, EPA)'].iloc[0],q['APY ($M)'].iloc[0]),fontsize=7,xytext=(4,3),textcoords='offset points')
    ax.set_title(grp+' (2025)',fontsize=11); ax.set_xlabel('Pass-rush value over group average (shrunk EPA)'); ax.set_ylim(bottom=0)
axs[0].set_ylabel('Contract APY ($M)'); axs[0].legend(frameon=False,fontsize=8,loc='upper left')
fig.suptitle('Pay is only loosely tied to one season of pass-rush value (R-squared 0.22 edge, 0.27 interior)',fontweight='bold',fontsize=11.5); foot(fig,'Source: nflverse play-by-play/participation and Over The Cap contracts (via nflverse). Pay line = veteran deals 2021-2025, cap $287M'); fig.tight_layout(rect=(0,0.03,1,0.94)); fig.savefig(OUT+'fig6_contract_screen_2025.png',dpi=200); plt.close()
print(dec.round(2)); print('credit',credit,'plain',plain,'evw',evw)
