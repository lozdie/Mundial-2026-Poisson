"""
5_montecarlo_condicionado.py
─────────────────────────────────────────────────────────────────
Montecarlo del Mundial 2026 CONDICIONADO a los resultados que YA
conocemos. A diferencia de 4_montecarlo_torneo.py (que re-simula
toda la fase de grupos desde cero), este script:

  - CONGELA los partidos de grupos ya jugados (usa el marcador real)
  - SOLO simula los partidos de grupos pendientes
  - Simula las eliminatorias completas

Por qué importa: si Sudáfrica ya perdió 0-2, no tiene sentido volver
a sortear ese partido. Condicionar a lo conocido es lo correcto
probabilísticamente — estás calculando P(campeón | resultados ya
observados), no P(campeón | nada).

Lee los resultados reales automáticamente de results.csv (que bajas
con 1_actualizar_data.py), así que se mantiene al día solo.

Requiere en la misma carpeta:
  - hier_posterior.npz   (posterior reentrenada)
  - simulador_fifa26.py  (bracket oficial FIFA)
  - results.csv          (con los partidos del Mundial ya jugados)

Uso:
    python 5_montecarlo_condicionado.py            (200x150 = 30,000)
    python 5_montecarlo_condicionado.py 400 300    (más preciso)
─────────────────────────────────────────────────────────────────
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson
from collections import defaultdict
import simulador_fifa26 as fifa
import sys, unicodedata
import warnings; warnings.filterwarnings("ignore")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
K = int(sys.argv[2]) if len(sys.argv) > 2 else 150
rng = np.random.default_rng(42)

# ════════════════════════════════════════════════════════════════════════════
# RESULTADOS DE HOY HARDCODEADOS  ← EDITA AQUÍ
# Mete los partidos que ya se jugaron pero que TODAVÍA NO están en results.csv.
# Formato: ("Equipo Local", goles_local, "Equipo Visitante", goles_visit)
# Usa los nombres EN INGLÉS como en el fixture (ej. "Mexico", "South Korea",
# "United States", "Czech Republic", "Bosnia and Herzegovina", "Curacao").
# Deja la lista vacía [] si no quieres agregar nada manual.
# ════════════════════════════════════════════════════════════════════════════
MANUAL_RESULTS = []
# ════════════════════════════════════════════════════════════════════════════

# ── cargar posterior ────────────────────────────────────────────
print("Cargando posterior bayesiana...")
Z = np.load("hier_posterior.npz", allow_pickle=True)
mteams = list(Z["teams"]); S = Z["attack"].shape[1]; mtid = {t:i for i,t in enumerate(mteams)}
ATT = Z["attack"]; DEF = Z["defend"]; IC = Z["intercept"]; HA = Z["home_adv"]
team_conf = Z["team_conf"]; confs = list(Z["confs"])
conf_members = {c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
print(f"  {len(mteams)} equipos, {S} muestras de la posterior")


# ── fixture y metadatos ─────────────────────────────────────────
GROUPS = {
    "A":["Mexico","South Korea","South Africa","Czech Republic"],
    "B":["Canada","Switzerland","Qatar","Bosnia and Herzegovina"],
    "C":["Brazil","Morocco","Scotland","Haiti"],
    "D":["United States","Paraguay","Australia","Turkey"],
    "E":["Germany","Ivory Coast","Ecuador","Curacao"],
    "F":["Netherlands","Japan","Tunisia","Sweden"],
    "G":["Belgium","Egypt","Iran","New Zealand"],
    "H":["Spain","Saudi Arabia","Uruguay","Cape Verde"],
    "I":["France","Senegal","Norway","Iraq"],
    "J":["Argentina","Algeria","Austria","Jordan"],
    "K":["Portugal","Uzbekistan","Colombia","DR Congo"],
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

import json
from ensemble_core import XGBGoals, blend
CFG = json.load(open("ensemble_config.json")); W_ENS = CFG["w"]; RHO = CFG["rho"]
xg = XGBGoals()
LXH = np.full((T,T), np.nan); LXA = np.full((T,T), np.nan)
for i, ti in enumerate(teams):
    for j, tj in enumerate(teams):
        if i == j: continue
        r = xg.lambdas(ti, tj, host[i], host[j])
        if r: LXH[i,j], LXA[i,j] = r

def get_vecs(team):
    if team in mtid: return ATT[mtid[team]], DEF[mtid[team]]
    mem = conf_members.get(WCCONF.get(team,"OTHER")) or list(range(len(mteams)))
    return ATT[mem].mean(0), DEF[mem].mean(0)
Awc = np.array([get_vecs(t)[0] for t in teams])
Dwc = np.array([get_vecs(t)[1] for t in teams])

# ── normalizador de nombres (results.csv usa "Curaçao", etc.) ────
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode()
    return s.strip()
name_fix = {"Curacao":"Curacao", "Czechia":"Czech Republic",
            "Republic of Ireland":"Ireland", "IR Iran":"Iran",
            "Korea Republic":"South Korea", "United States":"United States"}
def canon(s):
    s = norm(s)
    return name_fix.get(s, s)

# ── leer resultados YA JUGADOS del Mundial desde results.csv ────
print("\nLeyendo resultados ya conocidos del Mundial...")
KNOWN = {}   # frozenset({equipoA, equipoB}) -> (golesA, golesB) en orden (local, visit) por nombre canónico
try:
    df = pd.read_csv("results.csv", parse_dates=["date"])
    wc = df[(df.date >= "2026-06-11") & df.home_score.notna()].copy()
    teamset = set(teams)
    for _, r in wc.iterrows():
        h = canon(r.home_team); a = canon(r.away_team)
        if h in teamset and a in teamset:
            KNOWN[(h, a)] = (int(r.home_score), int(r.away_score))
    print(f"  {len(KNOWN)} partidos del Mundial ya jugados y congelados:")
    for (h,a),(gh,ga) in KNOWN.items():
        print(f"    {h} {gh}-{ga} {a}")
except FileNotFoundError:
    print("  ⚠ no encontré results.csv — se simulará TODO desde cero")

# ── fusionar resultados manuales (tienen prioridad sobre el CSV) ────────────
if MANUAL_RESULTS:
    print(f"\n  Agregando {len(MANUAL_RESULTS)} resultados HARDCODEADOS a mano:")
    teamset = set(teams)
    for h, gh, a, ga in MANUAL_RESULTS:
        h = canon(h); a = canon(a)
        if h not in teamset or a not in teamset:
            print(f"    ⚠ OJO: nombre no reconocido -> '{h}' o '{a}' (revisa ortografía en inglés)")
            continue
        # quita cualquier versión previa de ese mismo partido y mete la tuya
        KNOWN.pop((h, a), None); KNOWN.pop((a, h), None)
        KNOWN[(h, a)] = (int(gh), int(ga))
        print(f"    {h} {gh}-{ga} {a}")

# ── sampler de marcador via matriz Dixon-Coles ───────────────────
def sample_score(lam, mu, rho=-0.05):
    K8 = 8
    ph = poisson.pmf(np.arange(K8+1), lam); pa = poisson.pmf(np.arange(K8+1), mu)
    Mx = np.outer(ph, pa)
    Mx[0,0] *= 1 - lam*mu*rho; Mx[0,1] *= 1 + lam*rho
    Mx[1,0] *= 1 + mu*rho;     Mx[1,1] *= 1 - rho
    Mx = np.clip(Mx, 0, None); Mx /= Mx.sum()
    idx = rng.choice(len(Mx.ravel()), p=Mx.ravel())
    return divmod(idx, K8+1)

# ── fixture de grupos ────────────────────────────────────────────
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

# precomputa, para cada partido del fixture, si su resultado ya es conocido
def lookup_known(home, away):
    """Devuelve (gh, ga) si el partido ya se jugó (en cualquier orden), o None."""
    if (home, away) in KNOWN:
        return KNOWN[(home, away)]
    if (away, home) in KNOWN:                 # estaba al revés en results.csv
        ga, gh = KNOWN[(away, home)]
        return (gh, ga)
    return None

FIXED = {}    # id -> (gl, gv) ya conocido
for p in BASE_FIXTURE:
    r = lookup_known(p["equipo_local"], p["equipo_visitante"])
    if r is not None:
        FIXED[p["id"]] = r
print(f"\n  {len(FIXED)} de {len(BASE_FIXTURE)} partidos de grupos están congelados (ya jugados)")
print(f"  {len(BASE_FIXTURE)-len(FIXED)} partidos de grupos se simularán")

# ── una simulación completa del torneo (dado un draw de parámetros) ──────────
def simulate_one(a, d, ic, ha):
    predicciones = []
    for p in BASE_FIXTURE:
        if p["id"] in FIXED:                  # partido ya jugado -> marcador real
            gl, gv = FIXED[p["id"]]
        else:                                  # pendiente -> simular
            i = tid[p["equipo_local"]]; j = tid[p["equipo_visitante"]]
            lam_b = np.exp(ic + a[i] + d[j] + ha*host[i])
            mu_b  = np.exp(ic + a[j] + d[i] + ha*host[j])
            if not np.isnan(LXH[i, j]):
                lam = blend(lam_b, LXH[i, j], W_ENS); mu = blend(mu_b, LXA[i, j], W_ENS)
            else:
                lam, mu = lam_b, mu_b
            gl, gv = sample_score(lam, mu, rho=RHO)
        predicciones.append({"partido_id": p["id"], "pred_local": int(gl), "pred_visitante": int(gv)})

    result = fifa.build_simulation(BASE_FIXTURE, predicciones)
    if not result.get("complete_group_stage"):
        return None, {}

    def play_ko(home, away):
        if not home or not away: return home or away
        ih = tid.get(home); ia = tid.get(away)
        if ih is None or ia is None: return home
        lam_b = np.exp(ic + a[ih] + d[ia] + ha*host[ih])
        mu_b  = np.exp(ic + a[ia] + d[ih] + ha*host[ia])
        if not np.isnan(LXH[ih, ia]):
            lam = blend(lam_b, LXH[ih, ia], W_ENS); mu = blend(mu_b, LXA[ih, ia], W_ENS)
        else:
            lam, mu = lam_b, mu_b
        gl, gv = sample_score(lam, mu, rho=RHO)
        if gl > gv: return home
        if gv > gl: return away
        return home if rng.random() < 0.5 else away

    r32 = {m["match_no"]: play_ko(m.get("home_team"), m.get("away_team")) for m in result["round_of_32"]}
    def nxt(prev, tmpl):
        return {mno: play_ko(prev.get(l), prev.get(r)) for mno,(l,r) in tmpl.items()}
    r16 = nxt(r32, fifa.R16_TEMPLATE)
    qf  = nxt(r16, fifa.QF_TEMPLATE)
    sf  = nxt(qf,  fifa.SF_TEMPLATE)
    champion = play_ko(sf.get("M101"), sf.get("M102"))

    reach = defaultdict(set)
    for t in r32.values():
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

# ── Montecarlo de dos niveles ────────────────────────────────────
def run_mc(M, K):
    champ_counts = np.zeros(T)
    stage_counts = {s: np.zeros(T) for s in ["r32","r16","qf","sf","final","champion"]}
    P_matrix = np.zeros((M, T))
    sel = rng.choice(S, M, replace=False)
    for m_idx, s in enumerate(sel):
        a = Awc[:, s]; d = Dwc[:, s]; ic = IC[s]; ha = HA[s]
        local = np.zeros(T)
        for _ in range(K):
            champ, reach = simulate_one(a, d, ic, ha)
            if champ and champ in tid:
                local[tid[champ]] += 1; champ_counts[tid[champ]] += 1
            for t, st in reach.items():
                if t not in tid: continue
                for stg in st:
                    if stg in stage_counts: stage_counts[stg][tid[t]] += 1
        P_matrix[m_idx] = local / K
    return champ_counts/(M*K), stage_counts, P_matrix, M*K

print(f"\nCorriendo {M}×{K} = {M*K:,} torneos (condicionados a lo ya jugado)...")
pchamp, stages, Pmat, total = run_mc(M, K)
mean = pchamp*100; lo = np.percentile(Pmat,5,axis=0)*100; hi = np.percentile(Pmat,95,axis=0)*100
order = np.argsort(-mean)

print(f"\n{'='*80}")
print(f"  WC2026 — Montecarlo CONDICIONADO a resultados conocidos  (N={total:,})")
print(f"{'='*80}")
print(f"  {'equipo':22}{'camp%':>7}  {'banda 90%':>13}  {'final%':>7}  {'semi%':>7}  {'R32%':>6}")
for i in order[:24]:
    t = teams[i]
    fin = stages["final"][i]/total*100; sf_ = stages["sf"][i]/total*100; r32_ = stages["r32"][i]/total*100
    print(f"  {t:22}{mean[i]:7.1f}  [{lo[i]:5.1f},{hi[i]:5.1f}]  {fin:7.1f}  {sf_:7.1f}  {r32_:6.1f}")

import json
out = {teams[i]: {"champ":float(mean[i]),"lo":float(lo[i]),"hi":float(hi[i]),
                  "final":float(stages["final"][i]/total*100),
                  "sf":float(stages["sf"][i]/total*100),
                  "qf":float(stages["qf"][i]/total*100),
                  "r32":float(stages["r32"][i]/total*100)} for i in range(T)}
json.dump(out, open("montecarlo_condicionado.json","w"), indent=1)
print("\n✓ guardado en montecarlo_condicionado.json")