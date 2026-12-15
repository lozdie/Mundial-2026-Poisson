import numpy as np
from scipy.stats import poisson
import warnings; warnings.filterwarnings("ignore")
Z=np.load("hier_posterior.npz",allow_pickle=True)
mteams=list(Z["teams"]);A=Z["attack"].mean(1);D=Z["defend"].mean(1);IC=Z["intercept"].mean();HA=Z["home_adv"].mean()
team_conf=Z["team_conf"];confs=list(Z["confs"]);mtid={t:i for i,t in enumerate(mteams)}
conf_members={c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
RHO=-0.05;HOSTS={"Mexico","United States","Canada"}
WCCONF={**{t:"UEFA" for t in["England","France","Croatia","Norway","Portugal","Germany","Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden","Turkey","Bosnia and Herzegovina","Czech Republic"]},
**{t:"CONMEBOL" for t in["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay"]},
**{t:"CAF" for t in["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco","Senegal","South Africa","Tunisia","DR Congo"]},
**{t:"CONCACAF" for t in["United States","Canada","Mexico","Curacao","Haiti","Panama"]},
**{t:"AFC" for t in["Australia","Iran","Japan","Jordan","South Korea","Qatar","Saudi Arabia","Uzbekistan","Iraq"]},
**{t:"OFC" for t in["New Zealand"]}}
def vec(t):
    if t in mtid: return A[mtid[t]],D[mtid[t]]
    mem=conf_members.get(WCCONF.get(t,"OTHER")) or list(range(len(mteams)));return A[mem].mean(),D[mem].mean()
def card(home,away):
    ah,dh=vec(home);aa,da=vec(away)
    lam=np.exp(IC+ah+da+HA*(home in HOSTS));mu=np.exp(IC+aa+dh+HA*(away in HOSTS))
    K=10;M=np.outer(poisson.pmf(np.arange(K+1),lam),poisson.pmf(np.arange(K+1),mu))
    M[0,0]*=1-lam*mu*RHO;M[0,1]*=1+lam*RHO;M[1,0]*=1+mu*RHO;M[1,1]*=1-RHO;M/=M.sum()
    ph=np.tril(M,-1).sum();pd_=np.trace(M);pa=np.triu(M,1).sum()
    flat=M.ravel();top=flat.argsort()[::-1][:3]
    scores=[(i//(K+1),i%(K+1),flat[i]) for i in top]
    sx,sy,sp=scores[0]
    return lam,mu,sx,sy,sp,ph,pd_,pa,scores
import pandas as pd
df=pd.read_csv("all_group_odds.csv")
print(f"{'PARTIDO':42}{'xG':>12}{'MARCADOR':>11}{'prob':>6}   alt.")
print("="*92)
for _,r in df.iterrows():
    lam,mu,sx,sy,sp,ph,pd_,pa,sc=card(r.home,r.away)
    alts=", ".join(f"{x}-{y}({p*100:.0f}%)" for x,y,p in sc[1:])
    print(f"{r.home[:18]:19}v {r.away[:18]:19}{lam:.1f}-{mu:.1f}    {sx}-{sy}{'':3}{sp*100:4.0f}%   {alts}")