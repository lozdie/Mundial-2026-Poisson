"""
4_montecarlo_torneo.py
─────────────────────────────────────────────────────────────────
PASO 4 (opcional, después de actualizar y reentrenar): corre el
Montecarlo completo del torneo usando la posterior MÁS RECIENTE,
con el bracket oficial FIFA (simulador_fifa26.py) y Dixon-Coles.

Requiere en la misma carpeta:
  - hier_posterior.npz   (la posterior ya reentrenada con los
                           resultados más recientes)
  - simulador_fifa26.py  (tu módulo de bracket oficial)

Uso:
    python 4_montecarlo_torneo.py           (rápido: 200x150=30,000 sims)
    python 4_montecarlo_torneo.py 400 300   (más preciso: 120,000 sims)

Qué te dice:
  - % de campeón, final, semifinal, cuartos por equipo
  - banda de 90% de credibilidad: el ANCHO de esa banda es la
    incertidumbre EPISTÉMICA (no sabemos las fuerzas reales) y
    NO se reduce subiendo K — solo se reduce con más jornadas
    jugadas (más datos reales) o con M más grande explorando
    mejor la posterior.
─────────────────────────────────────────────────────────────────
"""
import numpy as np
from scipy.stats import poisson
from collections import defaultdict
import core, simulador_fifa26 as fifa
import sys
import warnings; warnings.filterwarnings("ignore")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
K = int(sys.argv[2]) if len(sys.argv) > 2 else 150

rng = np.random.default_rng(42)

print("Cargando posterior bayesiana...")
Z = np.load("hier_posterior.npz", allow_pickle=True)
mteams = list(Z["teams"]); S = Z["attack"].shape[1]; mtid = {t:i for i,t in enumerate(mteams)}
ATT = Z["attack"]; DEF = Z["defend"]; IC = Z["intercept"]; HA = Z["home_adv"]
team_conf = Z["team_conf"]; confs = list(Z["confs"])
conf_members = {c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
print(f"  {len(mteams)} equipos en la posterior, {S} muestras")

GROUPS = {
    "A":["Mexico","South Korea","South Africa","Czech Republic"],
    "B":["Canada","Switzerland","Qatar","Bosnia and Herzegovina"],
    "C":["Brazil","Morocco","Scotland","Haiti"],
    "D":["United States","Paraguay","Australia","Turkey"],
    "E":["Germany","Ivory Coast","Ecuador","Curacao"],
    "F":["Netherlands","Japan","Tunisia","Sweden"],
    "G":["Belgium","Egypt","Iran","New Zealand"],
    "H":["Spain","Saudi Arabia","Uruguay","Cape Verde"],
    "I":["France","Senegal","Norway","DR Congo"],
    "J":["Argentina","Algeria","Austria","Jordan"],
    "K":["Portugal","Uzbekistan","Colombia","Iraq"],
    "L":["England","Croatia","Panama","Ghana"],
}
WCCONF = {
    **{t:"UEFA" for t in ["England","France","Croatia","Norway","Portugal","Germany",
       "Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden",
       "Turkey","Bosnia and Herzegovina","Czech Republic"]},
    **{t:"CONMEBOL" for t in ["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay"]},
    **{t:"CAF" for t in ["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco",
       "Senegal","South Africa","Tunisia","DR Congo"]},
    **{t:"CONCACAF" for t in ["United States","Canada","Mexico","Curacao","Haiti","Panama"]},
    **{t:"AFC" for t in ["Australia","Iran","Japan","Jordan","South Korea","Qatar",
       "Saudi Arabia","Uzbekistan","Iraq"]},
    **{t:"OFC" for t in ["New Zealand"]},
}
HOSTS = {"Mexico","United States","Canada"}
teams = [t for gp in GROUPS.values() for t in gp]; T = len(teams)
tid = {t:i for i,t in enumerate(teams)}
host = np.array([t in HOSTS for t in teams])

def get_vecs(team):
    if team in mtid: return ATT[mtid[team]], DEF[mtid[team]]
    mem = conf_members.get(WCCONF.get(team,"OTHER")) or list(range(len(mteams)))
    return ATT[mem].mean(0), DEF[mem].mean(0)

Awc = np.array([get_vecs(t)[0] for t in teams])
Dwc = np.array([get_vecs(t)[1] for t in teams])
missing = [t for t in teams if t not in mtid]
print(f"  equipos del Mundial imputados (sin data propia, usan media de confederación): {missing}")

def sample_score(lam, mu, rho=-0.05):
    K8 = 8
    ph = poisson.pmf(np.arange(K8+1), lam); pa = poisson.pmf(np.arange(K8+1), mu)
    Mx = np.outer(ph, pa)
    Mx[0,0] *= 1 - lam*mu*rho; Mx[0,1] *= 1 + lam*rho
    Mx[1,0] *= 1 + mu*rho;     Mx[1,1] *= 1 - rho
    Mx = np.clip(Mx, 0, None); Mx /= Mx.sum()
    idx = rng.choice(len(Mx.ravel()), p=Mx.ravel())
    return divmod(idx, K8+1)

def make_group_fixture():
    partidos = []; pid = 1
    for grp, gteams in GROUPS.items():
        for x in range(4):
            for y in range(x+1, 4):
                partidos.append({"id": pid, "fase": fifa.PHASE_GROUPS, "grupo": grp,
                    "equipo_local": gteams[x], "equipo_visitante": gteams[y],
                    "estado": "pendiente", "goles_local": None, "goles_visitante": None})
                pid += 1
    return partidos

BASE_FIXTURE = make_group_fixture()

def simulate_one(a, d, ic, ha):
    predicciones = []
    for p in BASE_FIXTURE:
        i = tid[p["equipo_local"]]; j = tid[p["equipo_visitante"]]
        lam = np.exp(ic + a[i] + d[j] + ha*host[i])
        mu  = np.exp(ic + a[j] + d[i] + ha*host[j])
        gl, gv = sample_score(lam, mu)
        predicciones.append({"partido_id": p["id"], "pred_local": int(gl), "pred_visitante": int(gv)})

    result = fifa.build_simulation(BASE_FIXTURE, predicciones)
    if not result.get("complete_group_stage"):
        return None, {}

    def play_ko(home, away):
        if not home or not away: return home or away
        ih = tid.get(home); ia = tid.get(away)
        if ih is None or ia is None: return home
        lam = np.exp(ic + a[ih] + d[ia] + ha*host[ih]); mu = np.exp(ic + a[ia] + d[ih] + ha*host[ia])
        gl, gv = sample_score(lam, mu)
        if gl > gv: return home
        if gv > gl: return away
        return home if rng.random() < 0.5 else away

    r32_teams = {m["match_no"]: play_ko(m.get("home_team"), m.get("away_team")) for m in result["round_of_32"]}

    def next_round_teams(prev_winners, template):
        out = {}
        for mno, (left, right) in template.items():
            out[mno] = play_ko(prev_winners.get(left), prev_winners.get(right))
        return out

    r16 = next_round_teams(r32_teams, fifa.R16_TEMPLATE)
    qf  = next_round_teams(r16, fifa.QF_TEMPLATE)
    sf  = next_round_teams(qf, fifa.SF_TEMPLATE)
    champion = play_ko(sf.get("M101"), sf.get("M102"))

    reach = defaultdict(set)
    for t in r32_teams.values():
        if t: reach[t].add("r32")
    for t in r16.values():
        if t: reach[t].add("r16")
    for t in qf.values():
        if t: reach[t].add("qf")
    for t in sf.values():
        if t: reach[t].add("sf")
    for t in {sf.get("M101"), sf.get("M102")} - {None}:
        reach[t].add("final")
    if champion: reach[champion].add("champion")
    return champion, reach

def run_mc(M, K):
    champ_counts = np.zeros(T)
    stage_counts = {s: np.zeros(T) for s in ["r32","r16","qf","sf","final","champion"]}
    P_matrix = np.zeros((M, T))
    sel = rng.choice(S, M, replace=False)
    for m_idx, s in enumerate(sel):
        a = Awc[:, s]; d = Dwc[:, s]; ic = IC[s]; ha = HA[s]
        local_champ = np.zeros(T)
        for _ in range(K):
            champ, reach = simulate_one(a, d, ic, ha)
            if champ and champ in tid:
                local_champ[tid[champ]] += 1
                champ_counts[tid[champ]] += 1
            for t, tstages in reach.items():
                if t not in tid: continue
                for stage in tstages:
                    if stage in stage_counts:
                        stage_counts[stage][tid[t]] += 1
        P_matrix[m_idx] = local_champ / K
    total = M * K
    return champ_counts/total, stage_counts, P_matrix, total

print(f"\nCorriendo {M}×{K} = {M*K:,} simulaciones del torneo...")
pchamp, stages, Pmat, total = run_mc(M, K)

mean = pchamp*100; lo = np.percentile(Pmat,5,axis=0)*100; hi = np.percentile(Pmat,95,axis=0)*100
order = np.argsort(-mean)

print(f"\n{'='*78}")
print(f"  WC2026 — Montecarlo bayesiano + Dixon-Coles + bracket oficial FIFA  (N={total:,})")
print(f"{'='*78}")
print(f"  {'equipo':22}{'camp%':>7}  {'banda 90%':>13}  {'final%':>7}  {'semi%':>7}  {'QF%':>6}  {'R32%':>6}")
for i in order[:20]:
    t = teams[i]
    fin = stages["final"][i]/total*100; sf_ = stages["sf"][i]/total*100
    qf_ = stages["qf"][i]/total*100; r32_ = stages["r32"][i]/total*100
    print(f"  {t:22}{mean[i]:7.1f}  [{lo[i]:5.1f},{hi[i]:5.1f}]  {fin:7.1f}  {sf_:7.1f}  {qf_:6.1f}  {r32_:6.1f}")

print(f"\n  SE aleatoria típica ≈ {np.sqrt(pchamp*(1-pchamp)/total).mean()*100:.2f} pp  (se reduce subiendo K)")
print(f"  Banda epistémica promedio ≈ {(hi-lo).mean():.1f} pp  (NO se reduce con más sims — solo con más datos reales)")

import json
out = {teams[i]: {"champ": float(mean[i]), "lo": float(lo[i]), "hi": float(hi[i]),
                   "final": float(stages["final"][i]/total*100), "sf": float(stages["sf"][i]/total*100),
                   "qf": float(stages["qf"][i]/total*100), "r32": float(stages["r32"][i]/total*100)}
       for i in range(T)}
json.dump(out, open("montecarlo_resultados.json","w"), indent=1)
print("\n✓ guardado en montecarlo_resultados.json (para reusar en la tabla visual)")