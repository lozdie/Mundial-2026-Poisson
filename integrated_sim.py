"""
integrated_sim.py — Montecarlo completo del Mundial 2026.

Integra:
  1. core.py          → Poisson + Dixon-Coles + de-vig + blend + Kelly
  2. build_hier.py    → posterior bayesiana jerárquica (hier_posterior.npz)
  3. simulador_fifa26 → bracket oficial FIFA: tabla de grupo con desempate
                        mini-tabla, THIRD_PLACE_ASSIGNMENTS (256 casos),
                        R32→R16→QF→SF→FINAL templates

Dos niveles de incertidumbre:
  Externo (M draws): muestrea fuerzas de la posterior bayesiana → epistémica
  Interno (K sims ): simula goles Poisson+DC por draw             → aleatoria

El marcador de cada partido del torneo se samplean de score_matrix (DC),
que es exactamente el mismo motor que usa match_cards.py para apostar.
"""
import numpy as np
from scipy.stats import poisson
from collections import defaultdict
import core, simulador_fifa26 as fifa
import warnings; warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

# ── cargar posterior bayesiana ──────────────────────────────────────────────
Z     = np.load("hier_posterior.npz", allow_pickle=True)
mteams= list(Z["teams"]); S=Z["attack"].shape[1]; mtid={t:i for i,t in enumerate(mteams)}
ATT   = Z["attack"]; DEF=Z["defend"]; IC=Z["intercept"]; HA=Z["home_adv"]
team_conf=Z["team_conf"]; confs=list(Z["confs"])
conf_members={c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}

# ── fixture y metadatos ─────────────────────────────────────────────────────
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
teams  = [t for gp in GROUPS.values() for t in gp]; T=len(teams)
tid    = {t:i for i,t in enumerate(teams)}
host   = np.array([t in HOSTS for t in teams])

# ── imputar vectores de fuerza para equipos sin datos propios ───────────────
def get_vecs(team):
    if team in mtid: return ATT[mtid[team]], DEF[mtid[team]]
    mem = conf_members.get(WCCONF.get(team,"OTHER")) or list(range(len(mteams)))
    return ATT[mem].mean(0), DEF[mem].mean(0)

Awc = np.array([get_vecs(t)[0] for t in teams])   # (T, S)
Dwc = np.array([get_vecs(t)[1] for t in teams])

# ── sampler de score para un partido via matriz DC ──────────────────────────
_cells = np.arange(9*9)
def sample_score(lam, mu, rho=-0.05):
    """Devuelve (g_home, g_away) muestreado de la matriz DC 9x9."""
    K=8
    ph = poisson.pmf(np.arange(K+1), lam)
    pa = poisson.pmf(np.arange(K+1), mu)
    M  = np.outer(ph, pa)
    M[0,0] *= 1 - lam*mu*rho
    M[0,1] *= 1 + lam*rho
    M[1,0] *= 1 + mu*rho
    M[1,1] *= 1 - rho
    M = np.clip(M, 0, None); M /= M.sum()
    idx = rng.choice(len(M.ravel()), p=M.ravel())
    return divmod(idx, K+1)     # (home_goals, away_goals)

# ── construir el fixture de grupos como lista de dicts que espera fifa.py ───
def make_group_fixture():
    """Genera la lista de 72 partidos de fase de grupos (id sintético)."""
    partidos = []
    pid = 1
    for grp, gteams in GROUPS.items():
        for x in range(4):
            for y in range(x+1, 4):
                partidos.append({
                    "id": pid, "fase": fifa.PHASE_GROUPS, "grupo": grp,
                    "equipo_local":    gteams[x],
                    "equipo_visitante": gteams[y],
                    "estado": "pendiente",
                    "goles_local": None, "goles_visitante": None,
                })
                pid += 1
    return partidos

BASE_FIXTURE = make_group_fixture()

# ── una simulación completa del torneo (dado un draw de parámetros) ─────────
def simulate_one(a, d, ic, ha):
    """
    a, d : arrays (T,) con attack/defend para este draw
    ic, ha: escalares intercept y home_adv
    Devuelve: (campeón_str, dict con avance de cada equipo por ronda)
    """
    # 1. simular goles de fase de grupos
    predicciones = []
    for p in BASE_FIXTURE:
        i = tid[p["equipo_local"]]; j = tid[p["equipo_visitante"]]
        lam = np.exp(ic + a[i] + d[j] + ha * host[i])
        mu  = np.exp(ic + a[j] + d[i] + ha * host[j])
        gl, gv = sample_score(lam, mu)
        predicciones.append({
            "partido_id":    p["id"],
            "pred_local":    int(gl),
            "pred_visitante": int(gv),
        })

    # 2. avance de grupos + bracket oficial FIFA (tu módulo)
    result = fifa.build_simulation(BASE_FIXTURE, predicciones)
    if not result.get("complete_group_stage"):
        return None, {}

    # 3. simular rondas eliminatorias con el bracket que devolvió FIFA
    #    Usamos play_ko para cada partido que no tenga ganador todavía
    def play_ko(home, away):
        if not home or not away: return home or away
        ih = tid.get(home); ia = tid.get(away)
        if ih is None or ia is None: return home
        lam = np.exp(ic + a[ih] + d[ia] + ha * host[ih])
        mu  = np.exp(ic + a[ia] + d[ih] + ha * host[ia])
        gl, gv = sample_score(lam, mu)
        if gl > gv: return home
        if gv > gl: return away
        return home if rng.random() < 0.5 else away   # ET/pens

    def play_round(bracket_list):
        winners = {}
        for m in bracket_list:
            w = play_ko(m.get("home_team"), m.get("away_team"))
            winners[m["match_no"]] = w
        return winners

    # reconstruir bracket round a round con nuestros scores
    r32_teams = {m["match_no"]: play_ko(m.get("home_team"), m.get("away_team"))
                 for m in result["round_of_32"]}

    # construir R16 siguiendo las plantillas de tu módulo
    def next_round_teams(prev_winners, template):
        out = {}
        for mno, (left, right) in template.items():
            h = prev_winners.get(left); aw = prev_winners.get(right)
            out[mno] = play_ko(h, aw)
        return out

    r16 = next_round_teams(r32_teams,  fifa.R16_TEMPLATE)
    qf  = next_round_teams(r16,        fifa.QF_TEMPLATE)
    sf  = next_round_teams(qf,         fifa.SF_TEMPLATE)

    # final
    champion = play_ko(sf.get("M101"), sf.get("M102"))

    # registro de avance por equipo
    reach = defaultdict(set)
    for t in r32_teams.values():
        if t: reach[t].add("r32")
    for t in r16.values():
        if t: reach[t].add("r16")
    for t in qf.values():
        if t: reach[t].add("qf")
    for t in sf.values():
        if t: reach[t].add("sf")
    final_teams = {sf.get("M101"), sf.get("M102")} - {None}
    for t in final_teams: reach[t].add("final")
    if champion: reach[champion].add("champion")

    return champion, reach

# ── Montecarlo de dos niveles ────────────────────────────────────────────────
def run_mc(M=200, K=150):
    """
    M: draws de la posterior (nivel epistémico)
    K: simulaciones internas por draw (nivel aleatorio)
    Total = M*K torneos simulados
    """
    champ_counts  = np.zeros(T)
    stage_counts  = {s: np.zeros(T) for s in ["r32","r16","qf","sf","final","champion"]}
    # guardamos p_campeon por draw para bandas credibles
    P_matrix = np.zeros((M, T))

    sel = rng.choice(S, M, replace=False)
    for m_idx, s in enumerate(sel):
        a = Awc[:, s]; d = Dwc[:, s]; ic = IC[s]; ha = HA[s]
        local_champ = np.zeros(T)
        for _ in range(K):
            champ, reach = simulate_one(a, d, ic, ha)
            if champ and champ in tid:
                ci = tid[champ]
                local_champ[ci]  += 1
                champ_counts[ci] += 1
            for t, tstages in reach.items():
                if t not in tid: continue
                for stage in tstages:
                    if stage in stage_counts:
                        stage_counts[stage][tid[t]] += 1
        P_matrix[m_idx] = local_champ / K

    total = M * K
    return champ_counts / total, stage_counts, P_matrix, total

# ── correr y mostrar ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    M, K = 200, 150   # 30 000 torneos; sube M/K para más precisión
    print(f"Corriendo {M}×{K} = {M*K:,} simulaciones del torneo…")
    pchamp, stages, Pmat, total = run_mc(M, K)

    mean  = pchamp * 100
    lo    = np.percentile(Pmat, 5,  axis=0) * 100
    hi    = np.percentile(Pmat, 95, axis=0) * 100
    order = np.argsort(-mean)

    print(f"\n{'='*72}")
    print(f"  WC2026 — BAYESIAN + DC + BRACKET OFICIAL FIFA  (N={total:,} torneos)")
    print(f"{'='*72}")
    print(f"  {'equipo':22} {'camp%':>6}  {'banda 90%':>12}  {'final%':>7}  {'semi%':>7}  {'cuartos%':>9}")
    print(f"  {'-'*22} {'-'*6}  {'-'*12}  {'-'*7}  {'-'*7}  {'-'*9}")
    for i in order[:20]:
        t  = teams[i]
        fin = stages["final"][i] / total * 100
        sf  = stages["sf"][i]    / total * 100
        qf  = stages["qf"][i]    / total * 100
        print(f"  {t:22} {mean[i]:6.1f}  [{lo[i]:4.1f},{hi[i]:5.1f}]  {fin:7.1f}  {sf:7.1f}  {qf:9.1f}")

    print(f"\n  SE aleatoria típica ≈ {np.sqrt(pchamp*(1-pchamp)/total).mean()*100:.2f} pp  (encoge con más sims)")
    print(f"  Banda epistémica    ≈ promedio width = {(hi-lo).mean():.1f} pp  (NO encoge con más sims)")
    print(f"\n  Nota: localía para {', '.join(HOSTS)}")