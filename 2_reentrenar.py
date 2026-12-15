"""
2_reentrenar.py
─────────────────────────────────────────────────────────────────
PASO 2: reentrena el modelo bayesiano jerárquico con el results.csv
actualizado. Esto vuelve a correr HMC/NUTS para muestrear la posterior
completa de (ataque_i, defensa_i) de cada selección, con partial pooling
por confederación.

Uso:
    python 2_reentrenar.py            (valores por defecto: rápido)
    python 2_reentrenar.py 750 1000   (draws tune  → más preciso, ~4 min)

Qué hace internamente, en una oración por bloque:
  1. Filtra partidos de los últimos 6 años, pondera por antigüedad
     (vida media 2 años) y por si es amistoso (peso x0.5).
  2. Construye el modelo jerárquico: cada equipo i tiene
     ataque_i ~ Normal(media_confederación, sigma), y lo mismo para
     defensa_i. Parametrización NO-CENTRADA para evitar el embudo
     de Neal (ver clase que dimos sobre esto).
  3. Corre NUTS (Hamiltonian Monte Carlo) con 4 cadenas.
  4. Verifica convergencia con R-hat (debe ser < 1.01).
  5. Guarda TODAS las muestras de la posterior en hier_posterior.npz
     — no solo el promedio, sino la distribución completa. Eso es lo
     que te permite propagar incertidumbre al Montecarlo del torneo.
─────────────────────────────────────────────────────────────────
"""
import numpy as np, pandas as pd, pymc as pm, pytensor.tensor as pt
import warnings; warnings.filterwarnings("ignore")
import sys

DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
TUNE  = int(sys.argv[2]) if len(sys.argv) > 2 else 700
DATA  = "results.csv"

NOW = pd.Timestamp.now()
HL  = 2.0   # vida media del decaimiento, en años

print(f"Cargando {DATA}...")
df = pd.read_csv(DATA, parse_dates=["date"])
df = df.dropna(subset=["home_score","away_score"])
df = df[df.date < NOW]                                   # nunca mirar el futuro
df = df[df.date >= NOW - pd.Timedelta(days=365*6)].copy()  # ventana de 6 años

# pesos: decaimiento exponencial + amistosos a mitad de peso
df["w"]  = 0.5 ** ((NOW - df.date).dt.days / (365*HL))
df["w"] *= np.where(df.tournament.str.contains("Friendly", case=False, na=False), 0.5, 1.0)

cnt = pd.concat([df.home_team, df.away_team]).value_counts()
ok  = set(cnt[cnt >= 15].index)     # exige >=15 partidos recientes para modelar al equipo
df  = df[df.home_team.isin(ok) & df.away_team.isin(ok)].copy()
teams = sorted(ok); tid = {t:i for i,t in enumerate(teams)}; T = len(teams)
print(f"  equipos modelados: {T}  |  partidos usados: {len(df)}")

CONF = {
**{t:"UEFA" for t in["England","France","Croatia","Norway","Portugal","Germany","Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden","Turkey","Bosnia and Herzegovina","Czech Republic","Italy","Denmark","Poland","Serbia","Ukraine","Wales","Hungary","Romania","Slovakia","Slovenia","Greece","Republic of Ireland","Northern Ireland","Iceland","Finland","Albania","North Macedonia","Georgia","Kosovo","Montenegro","Russia"]},
**{t:"CONMEBOL" for t in["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay","Chile","Peru","Bolivia","Venezuela"]},
**{t:"CAF" for t in["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco","Senegal","South Africa","Tunisia","DR Congo","Nigeria","Cameroon","Mali","Burkina Faso","Guinea","Zambia","Angola","Gabon","Benin","Uganda"]},
**{t:"CONCACAF" for t in["United States","Canada","Mexico","Curacao","Curaçao","Haiti","Panama","Costa Rica","Jamaica","Honduras","El Salvador","Guatemala","Trinidad and Tobago"]},
**{t:"AFC" for t in["Australia","Iran","Japan","Jordan","South Korea","Qatar","Saudi Arabia","Uzbekistan","Iraq","China PR","United Arab Emirates","Oman","Bahrain","Vietnam","Thailand","India"]},
**{t:"OFC" for t in["New Zealand","Fiji","Solomon Islands","Tahiti"]}}
confs = sorted(set(CONF.get(t,"OTHER") for t in teams)); cid = {c:i for i,c in enumerate(confs)}
team_conf = np.array([cid[CONF.get(t,"OTHER")] for t in teams])
print(f"  confederaciones: {confs}")

hi = df.home_team.map(tid).values; ai = df.away_team.map(tid).values
hg = df.home_score.values.astype(int); ag = df.away_score.values.astype(int)
ish = np.where(df.neutral, 0., 1.); w = df.w.values

print(f"\nConstruyendo modelo jerárquico bayesiano...")
with pm.Model() as M:
    # ── hiperparámetros: cuánto varían las confederaciones entre sí,
    #    y cuánto varían los equipos dentro de su confederación ──────
    tau    = pm.HalfNormal("tau", 0.5)
    mu_att = pm.Normal("mu_att", 0, tau, shape=len(confs))
    mu_def = pm.Normal("mu_def", 0, tau, shape=len(confs))
    s_att  = pm.HalfNormal("s_att", 0.5)
    s_def  = pm.HalfNormal("s_def", 0.5)

    # ── parametrización NO-CENTRADA (evita el embudo de Neal) ────────
    z_att = pm.Normal("z_att", 0, 1, shape=T)
    z_def = pm.Normal("z_def", 0, 1, shape=T)
    attack = pm.Deterministic("attack", mu_att[team_conf] + z_att*s_att)
    defend = pm.Deterministic("defend", mu_def[team_conf] + z_def*s_def)

    intercept = pm.Normal("intercept", 0, 1)
    home_adv  = pm.Normal("home_adv", 0.25, 0.3)

    log_lam = intercept + attack[hi] + defend[ai] + home_adv*ish
    log_mu  = intercept + attack[ai] + defend[hi]

    # verosimilitud Poisson PONDERADA (vía Potential, para meter los pesos w)
    pm.Potential("llh", (w * pm.logp(pm.Poisson.dist(mu=pt.exp(log_lam)), hg)).sum())
    pm.Potential("lla", (w * pm.logp(pm.Poisson.dist(mu=pt.exp(log_mu)),  ag)).sum())

    print(f"Muestreando con NUTS: {TUNE} tune + {DRAWS} draws x 4 cadenas...")
    idata = pm.sample(draws=DRAWS, tune=TUNE, chains=4, cores=2,
                      target_accept=0.95, progressbar=True, random_seed=7)

import arviz as az
att = idata.posterior["attack"].stack(s=("chain","draw")).values
dfn = idata.posterior["defend"].stack(s=("chain","draw")).values
ic  = idata.posterior["intercept"].stack(s=("chain","draw")).values
ha  = idata.posterior["home_adv"].stack(s=("chain","draw")).values

np.savez("hier_posterior.npz", teams=np.array(teams), attack=att, defend=dfn,
         intercept=ic, home_adv=ha, team_conf=team_conf, confs=np.array(confs))

rh = az.rhat(idata, var_names=["mu_att","mu_def","s_att","s_def","home_adv","intercept"])
maxrh = float(max(float(rh[v].max()) for v in rh.data_vars))
print(f"\nmax R-hat (hiperparámetros) = {maxrh:.4f}  (se quiere < 1.01)")
if maxrh < 1.01:
    print("✓ El modelo CONVERGIÓ correctamente.")
else:
    print("⚠ R-hat alto: considera correr con más draws/tune (ej. python 2_reentrenar.py 750 1000)")
print(f"✓ Posterior guardada en hier_posterior.npz  (forma attack: {att.shape})")
print("\nSiguiente paso: 3_predecir_jornada.py")