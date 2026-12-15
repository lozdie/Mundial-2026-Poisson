"""
3_predecir_jornada.py
─────────────────────────────────────────────────────────────────
PASO 3: usa la posterior bayesiana (hier_posterior.npz) para generar
las cards de marcador más probable de una jornada. Edita la lista
PARTIDOS más abajo con los partidos que quieras predecir.

Genera:
  - jornada.html   (ábrelo en el navegador para verlo bonito)
  - jornada.png    (imagen lista para compartir, si tienes wkhtmltoimage)

Si no tienes wkhtmltoimage instalado, solo te quedas con el .html
y lo abres directo en Chrome/Safari — se ve idéntico.
─────────────────────────────────────────────────────────────────
"""
import numpy as np, json, subprocess, shutil
from scipy.stats import poisson
import warnings; warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════
# EDITA AQUÍ los partidos de la jornada que quieras predecir.
# Formato: (equipo_local, equipo_visitante, bandera_local, bandera_visitante,
#           nombre_local_es, nombre_visitante_es)
# ════════════════════════════════════════════════════════════════
PARTIDOS = [
    ("Mexico","South Korea","🇲🇽","🇰🇷","México","Corea del Sur"),
    ("Brazil","Haiti","🇧🇷","🇭🇹","Brasil","Haití"),
    # agrega más aquí...
]
TITULO = "Jornada — Predicciones"

# ── cargar posterior ────────────────────────────────────────────
Z = np.load("hier_posterior.npz", allow_pickle=True)
mteams = list(Z["teams"]); A = Z["attack"].mean(1); D = Z["defend"].mean(1)
IC = Z["intercept"].mean(); HA = Z["home_adv"].mean()
team_conf = Z["team_conf"]; confs = list(Z["confs"]); mtid = {t:i for i,t in enumerate(mteams)}
conf_members = {c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
RHO = -0.05
HOSTS = {"Mexico","United States","Canada"}   # sedes con ventaja de localía

WCCONF = {
**{t:"UEFA" for t in["England","France","Croatia","Norway","Portugal","Germany","Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden","Turkey","Bosnia and Herzegovina","Czech Republic"]},
**{t:"CONMEBOL" for t in["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay"]},
**{t:"CAF" for t in["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco","Senegal","South Africa","Tunisia","DR Congo"]},
**{t:"CONCACAF" for t in["United States","Canada","Mexico","Curacao","Curaçao","Haiti","Panama"]},
**{t:"AFC" for t in["Australia","Iran","Japan","Jordan","South Korea","Qatar","Saudi Arabia","Uzbekistan","Iraq"]},
**{t:"OFC" for t in["New Zealand"]}}

def vec(t):
    """Fuerza ataque/defensa de un equipo. Si no está en la posterior
    (datos insuficientes), imputa con la media de su confederación."""
    if t in mtid: return A[mtid[t]], D[mtid[t]]
    mem = conf_members.get(WCCONF.get(t,"OTHER")) or list(range(len(mteams)))
    return A[mem].mean(), D[mem].mean()

def matrix(home, away, K=5):
    """Matriz de probabilidad de marcador exacto, con corrección Dixon-Coles."""
    ah, dh = vec(home); aa, da = vec(away)
    lam = np.exp(IC + ah + da + HA*(home in HOSTS))
    mu  = np.exp(IC + aa + dh + HA*(away in HOSTS))
    KK = 10
    M = np.outer(poisson.pmf(np.arange(KK+1), lam), poisson.pmf(np.arange(KK+1), mu))
    M[0,0] *= 1 - lam*mu*RHO; M[0,1] *= 1 + lam*RHO
    M[1,0] *= 1 + mu*RHO;     M[1,1] *= 1 - RHO
    M /= M.sum()
    return M[:K+1, :K+1], float(lam), float(mu)

# ── calcular todos los partidos ─────────────────────────────────
data = {}
for home, away, fh, fa, nh, na in PARTIDOS:
    M, lam, mu = matrix(home, away)
    ph  = float(np.tril(M,-1).sum()); pd_ = float(np.trace(M)); pa = float(np.triu(M,1).sum())
    o25 = float(sum(M[i,j] for i in range(6) for j in range(6) if i+j>=3))
    data[f"{home}|{away}"] = {"M":M.tolist(),"lam":lam,"mu":mu,"fh":fh,"fa":fa,
                               "nh":nh,"na":na,"ph":ph,"pd":pd_,"pa":pa,"o25":o25}

json.dump(data, open("jornada_matrices.json","w"))

print(f"\n{'PARTIDO':36}{'xG':>11}  {'MARCADOR':>9}  {'1X2'}")
print("="*88)
for k, v in data.items():
    M = np.array(v["M"]); i0,j0 = np.unravel_index(M.argmax(), M.shape)
    print(f"{v['nh']:16} v {v['na']:16} {v['lam']:.2f}-{v['mu']:.2f}   "
          f"{i0}-{j0} ({M[i0,j0]*100:.0f}%)   1:{v['ph']*100:.0f}% X:{v['pd']*100:.0f}% 2:{v['pa']*100:.0f}%")

# ── render HTML con mapa de calor ───────────────────────────────
def heat(p, pmax):
    t = max(0, min(1, p/pmax)) ** 0.75
    if t < 0.5:
        u = t/0.5; r=255; g=int(255-40*u); b=int(255-110*u)
    else:
        u = (t-0.5)/0.5; r=int(255-15*u); g=int(215-115*u); b=int(145-115*u)
    return f"rgb({r},{g},{b})"

def card_html(key):
    v = data[key]; M = np.array(v["M"]); pmax = M.max()
    i0, j0 = np.unravel_index(M.argmax(), M.shape); K = M.shape[0]-1
    head = "<tr><td class='corner'></td>" + "".join(f"<td class='glab'>{j}</td>" for j in range(K+1)) + "</tr>"
    rows = ""
    for i in range(K+1):
        cells = f"<td class='glab'>{i}</td>"
        for j in range(K+1):
            p = M[i,j]; border = "3px solid #c0392b" if (i,j)==(i0,j0) else "1px solid #fff"
            txtcol = "#fff" if p/pmax > 0.75 else "#1a1a1a"
            cells += (f"<td style='background:{heat(p,pmax)};border:{border};color:{txtcol}'>"
                      f"<div class='sc'>{i}-{j}</div><div class='pp'>{p*100:.1f}%</div></td>")
        rows += f"<tr>{cells}</tr>"
    top3 = sorted([(M[i,j],i,j) for i in range(K+1) for j in range(K+1)], reverse=True)[:3]
    t3 = " &nbsp;·&nbsp; ".join(f"<b>{i}-{j}</b> {p*100:.1f}%" for p,i,j in top3)
    return f"""<div class="card">
      <div class="match">{v['fh']} <b>{v['nh']}</b> <span class="vs">vs</span> <b>{v['na']}</b> {v['fa']}</div>
      <div class="xg">xG: <b>{v['lam']:.2f}</b> – <b>{v['mu']:.2f}</b></div>
      <table class="hm"><tr><td class='corner'></td><td colspan="{K+1}" class='axis'>← goles {v['na']} →</td></tr>{head}{rows}</table>
      <div class="axisy">↓ goles {v['nh']}</div>
      <div class="top3">{t3}</div>
      <div class="probs">
        <span class="pb">1 <b>{v['ph']*100:.0f}%</b></span>
        <span class="px">X <b>{v['pd']*100:.0f}%</b></span>
        <span class="pb">2 <b>{v['pa']*100:.0f}%</b></span>
        <span class="po">O2.5 <b>{v['o25']*100:.0f}%</b></span>
      </div></div>"""

cards = "".join(card_html(k) for k in data)
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{font-family:-apple-system,'Helvetica Neue',Arial,sans-serif;background:#f5f5f5;margin:0;padding:24px}}
h1{{text-align:center;font-size:21px;margin:4px 0 2px;color:#222}}
.sub{{text-align:center;font-size:10.5px;color:#888;margin:0 0 20px}}
.wrap{{display:flex;flex-wrap:wrap;gap:20px;justify-content:center;max-width:1400px;margin:0 auto}}
.card{{background:#fff;border-radius:12px;padding:16px 18px 12px;box-shadow:0 2px 10px rgba(0,0,0,.07);text-align:center;flex:0 0 auto}}
.match{{font-size:14.5px;margin-bottom:1px;color:#111;font-weight:500}}
.vs{{color:#ccc;font-size:11px;font-weight:400}}
.xg{{font-size:10.5px;color:#aaa;margin-bottom:8px}}
.hm{{border-collapse:collapse;margin:0 auto}}
.hm td{{width:52px;height:40px;text-align:center;vertical-align:middle;border-radius:2px}}
.sc{{font-size:11.5px;font-weight:700;line-height:1.1}}
.pp{{font-size:9.5px;opacity:.8}}
.glab{{font-size:9.5px;color:#bbb;font-weight:600;width:20px!important;height:20px!important}}
.axis{{font-size:9.5px;color:#ccc;height:16px!important}}
.axisy{{font-size:9.5px;color:#ccc;margin-top:4px;margin-bottom:6px}}
.corner{{width:20px!important}}
.top3{{font-size:11px;color:#333;margin:7px 0 5px;background:#fdf8f0;border-radius:7px;padding:5px 10px;display:inline-block}}
.probs{{font-size:11px;color:#555;margin-top:5px;display:flex;gap:8px;justify-content:center}}
.pb,.px,.po{{background:#f2f2f2;border-radius:5px;padding:2px 7px}}
.foot{{font-size:9px;color:#bbb;text-align:center;margin-top:20px}}
</style></head><body>
<h1>⚽ {TITULO}</h1>
<p class="sub">Modelo bayesiano jerárquico Poisson + Dixon-Coles · recuadro rojo = marcador más probable</p>
<div class="wrap">{cards}</div>
<p class="foot">xG = goles esperados · O2.5 = prob. más de 2.5 goles · 1X2 = prob. victoria local/empate/visitante</p>
</body></html>"""
open("jornada.html", "w").write(html)
print(f"\n✓ jornada.html generado")

if shutil.which("wkhtmltoimage"):
    subprocess.run(["wkhtmltoimage","--width","1380","--quality","95","jornada.html","jornada.png"])
    print("✓ jornada.png generado")
else:
    print("  (wkhtmltoimage no está instalado — abre jornada.html en tu navegador, se ve igual)")