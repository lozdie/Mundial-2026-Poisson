import numpy as np, pandas as pd, pymc as pm, pytensor.tensor as pt
import warnings; warnings.filterwarnings("ignore")
import sys
DRAWS=int(sys.argv[1]) if len(sys.argv)>1 else 300
TUNE =int(sys.argv[2]) if len(sys.argv)>2 else 300

NOW=pd.Timestamp("2026-06-07"); HL=2.0
df=pd.read_csv("/tmp/results.csv",parse_dates=["date"]).dropna(subset=["home_score","away_score"])
df=df[df.date>=NOW-pd.Timedelta(days=365*6)].copy()
df["w"]=0.5**((NOW-df.date).dt.days/(365*HL))
df["w"]*=np.where(df.tournament.str.contains("Friendly",case=False,na=False),0.5,1.0)
# teams with enough games
cnt=pd.concat([df.home_team,df.away_team]).value_counts(); ok=set(cnt[cnt>=15].index)
df=df[df.home_team.isin(ok)&df.away_team.isin(ok)].copy()
teams=sorted(ok); tid={t:i for i,t in enumerate(teams)}; T=len(teams)

CONF={ # confederation map (WC48 + comunes); resto -> OTHER
**{t:"UEFA" for t in["England","France","Croatia","Norway","Portugal","Germany","Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden","Turkey","Bosnia and Herzegovina","Czech Republic","Italy","Denmark","Poland","Serbia","Ukraine","Wales","Hungary","Romania","Slovakia","Slovenia","Greece","Republic of Ireland","Northern Ireland","Iceland","Finland","Albania","North Macedonia","Georgia","Kosovo","Montenegro","Russia"]},
**{t:"CONMEBOL" for t in["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay","Chile","Peru","Bolivia","Venezuela"]},
**{t:"CAF" for t in["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco","Senegal","South Africa","Tunisia","DR Congo","Nigeria","Cameroon","Mali","Burkina Faso","Guinea","Zambia","Angola","Gabon","Benin","Uganda"]},
**{t:"CONCACAF" for t in["United States","Canada","Mexico","Curacao","Haiti","Panama","Costa Rica","Jamaica","Honduras","El Salvador","Guatemala","Trinidad and Tobago"]},
**{t:"AFC" for t in["Australia","Iran","Japan","Jordan","South Korea","Qatar","Saudi Arabia","Uzbekistan","Iraq","China PR","United Arab Emirates","Oman","Bahrain","Vietnam","Thailand","India"]},
**{t:"OFC" for t in["New Zealand","Fiji","Solomon Islands","Tahiti"]}}
confs=sorted(set(CONF.get(t,"OTHER") for t in teams)); cid={c:i for i,c in enumerate(confs)}
team_conf=np.array([cid[CONF.get(t,"OTHER")] for t in teams])
print(f"teams={T}  confederations={confs}  matches={len(df)}")

hi=df.home_team.map(tid).values; ai=df.away_team.map(tid).values
hg=df.home_score.values.astype(int); ag=df.away_score.values.astype(int)
ish=np.where(df.neutral,0.,1.); w=df.w.values

with pm.Model() as M:
    tau=pm.HalfNormal("tau",0.5)
    mu_att=pm.Normal("mu_att",0,tau,shape=len(confs))   # media de ataque por confederacion
    mu_def=pm.Normal("mu_def",0,tau,shape=len(confs))
    s_att=pm.HalfNormal("s_att",0.5); s_def=pm.HalfNormal("s_def",0.5)
    z_att=pm.Normal("z_att",0,1,shape=T); z_def=pm.Normal("z_def",0,1,shape=T)  # no-centrado
    attack=pm.Deterministic("attack",mu_att[team_conf]+z_att*s_att)
    defend=pm.Deterministic("defend",mu_def[team_conf]+z_def*s_def)
    intercept=pm.Normal("intercept",0,1); home_adv=pm.Normal("home_adv",0.25,0.3)
    log_lam=intercept+attack[hi]+defend[ai]+home_adv*ish
    log_mu =intercept+attack[ai]+defend[hi]
    pm.Potential("llh",(w*pm.logp(pm.Poisson.dist(mu=pt.exp(log_lam)),hg)).sum())
    pm.Potential("lla",(w*pm.logp(pm.Poisson.dist(mu=pt.exp(log_mu )),ag)).sum())
    idata=pm.sample(draws=DRAWS,tune=TUNE,chains=4,cores=2,target_accept=0.95,
                    progressbar=False,random_seed=7)

import arviz as az
att=idata.posterior["attack"].stack(s=("chain","draw")).values  # (T, S)
dfn=idata.posterior["defend"].stack(s=("chain","draw")).values
ic=idata.posterior["intercept"].stack(s=("chain","draw")).values
ha=idata.posterior["home_adv"].stack(s=("chain","draw")).values
np.savez("hier_posterior.npz",teams=np.array(teams),attack=att,defend=dfn,
         intercept=ic,home_adv=ha,team_conf=team_conf,confs=np.array(confs))
# diagnostics
rh=az.rhat(idata,var_names=["mu_att","mu_def","s_att","s_def","home_adv","intercept"])
maxrh=float(max(float(rh[v].max()) for v in rh.data_vars))
print(f"max R-hat (hyperparams) = {maxrh:.3f}  (want <1.01)")
print("saved hier_posterior.npz  shape attack:",att.shape)