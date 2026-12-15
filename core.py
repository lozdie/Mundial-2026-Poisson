"""
core.py  —  Motor matemático único del modelo Mundial 2026.
Todos los demás scripts IMPORTAN de aquí (DRY): un solo lugar para la matemática.

Capas:
  1. fit_strength   modelo Poisson de fuerzas (Maher) con decaimiento temporal
  2. fit_rho        corrección Dixon-Coles (dependencia de marcadores bajos)
  3. score_matrix   matriz de marcador corregida -> cualquier mercado
  4. outcome_probs  (pH, pD, pA) coherentes
  5. devig_shin     quitar el margen de la casa
  6. blend_loglinear  pool log-lineal modelo<->mercado (peso w*)
  7. kelly          fracción Kelly + fraccional con tope
  8. sample_strengths  muestreo de la posterior para incertidumbre epistémica
"""
import numpy as np, pandas as pd
from dataclasses import dataclass, field
from scipy.stats import poisson
from scipy.optimize import brentq, minimize_scalar
import statsmodels.formula.api as smf, statsmodels.api as sm
import warnings; warnings.filterwarnings("ignore")

DATA="results.csv"

@dataclass
class Model:
    intercept: float
    home_adv: float
    attack: dict          # team -> coef ofensivo
    defend: dict          # team -> coef defensivo (concesión)
    attack_se: dict       # incertidumbre (epistémica) de cada coef
    defend_se: dict
    ok: set               # equipos con datos suficientes
    rho: float = 0.0      # Dixon-Coles

# ----------------------------------------------------------- 1 & 2
def fit_strength(asof, years=6, half_life=2.0, data=DATA, with_rho=True):
    """Ajusta log E[goles] = c + ataque_i + defensa_j + ventaja_local.
    Pesos = decaimiento exponencial (vida media en años) y amistosos a la mitad.
    Devuelve un Model con coeficientes, sus errores estandar y (opcional) rho."""
    asof=pd.Timestamp(asof)
    df=pd.read_csv(data,parse_dates=["date"]).dropna(subset=["home_score","away_score"])
    df=df[(df.date<asof)&(df.date>=asof-pd.Timedelta(days=365*years))].copy()
    df["w"]=0.5**((asof-df.date).dt.days/(365*half_life))
    df["w"]*=np.where(df.tournament.str.contains("Friendly",case=False,na=False),0.5,1.0)
    long=pd.concat([
        pd.DataFrame({"goals":df.home_score,"attack":df.home_team,"defend":df.away_team,
                      "is_home":np.where(df.neutral,0,1),"w":df.w}),
        pd.DataFrame({"goals":df.away_score,"attack":df.away_team,"defend":df.home_team,
                      "is_home":0,"w":df.w})],ignore_index=True)
    long["goals"]=long.goals.astype(int)
    cnt=long.attack.value_counts(); ok=set(cnt[cnt>=15].index)
    long=long[long.attack.isin(ok)&long.defend.isin(ok)]
    g=smf.glm("goals~C(attack)+C(defend)+is_home",data=long,
              family=sm.families.Poisson(),freq_weights=long.w).fit()
    P,SE=g.params,g.bse
    m=Model(intercept=P["Intercept"],home_adv=P["is_home"],
            attack={t:P.get(f"C(attack)[T.{t}]",0.) for t in ok},
            defend={t:P.get(f"C(defend)[T.{t}]",0.) for t in ok},
            attack_se={t:SE.get(f"C(attack)[T.{t}]",0.) for t in ok},
            defend_se={t:SE.get(f"C(defend)[T.{t}]",0.) for t in ok}, ok=ok)
    if with_rho: m.rho=fit_rho(m,df)
    return m

def expected_goals(m,home,away,neutral=True):
    h=0 if neutral else 1
    lam=np.exp(m.intercept+m.attack.get(home,0)+m.defend.get(away,0)+m.home_adv*h)
    mu =np.exp(m.intercept+m.attack.get(away,0)+m.defend.get(home,0))
    return lam,mu

def fit_rho(m,df):
    """Perfil de verosimilitud ponderada sobre rho (Poisson fija lambda,mu).
    Valido porque Dixon-Coles preserva las marginales -> lambda,mu ya consistentes."""
    d=df[df.home_team.isin(m.ok)&df.away_team.isin(m.ok)]
    lam,mu=np.array([expected_goals(m,r.home_team,r.away_team,not r.neutral)
                     for r in d.itertuples()]).T
    x=d.home_score.values.astype(int); y=d.away_score.values.astype(int); w=d.w.values
    def negll(rho):
        t=np.ones_like(lam)
        t=np.where((x==0)&(y==0),1-lam*mu*rho,t); t=np.where((x==0)&(y==1),1+lam*rho,t)
        t=np.where((x==1)&(y==0),1+mu*rho,t);     t=np.where((x==1)&(y==1),1-rho,t)
        return 1e12 if np.any(t<=0) else -np.sum(w*np.log(t))
    return minimize_scalar(negll,bounds=(-0.2,0.2),method="bounded").x

# ----------------------------------------------------------- 3 & 4
def score_matrix(m,home,away,neutral=True,K=10,lam=None,mu=None):
    """Matriz KxK con P(local=x, visitante=y), corregida por Dixon-Coles."""
    if lam is None: lam,mu=expected_goals(m,home,away,neutral)
    M=np.outer(poisson.pmf(np.arange(K+1),lam),poisson.pmf(np.arange(K+1),mu))
    r=m.rho
    M[0,0]*=1-lam*mu*r; M[0,1]*=1+lam*r; M[1,0]*=1+mu*r; M[1,1]*=1-r
    return M/M.sum()

def outcome_probs(m,home,away,neutral=True,lam=None,mu=None):
    M=score_matrix(m,home,away,neutral,lam=lam,mu=mu)
    return np.array([np.tril(M,-1).sum(),np.trace(M),np.triu(M,1).sum()])  # H,D,A

# ----------------------------------------------------------- 5,6,7
def devig_shin(odds):
    q=1/np.asarray(odds,float);Phi=q.sum();qn=q/Phi
    f=lambda z:((np.sqrt(z**2+4*(1-z)*qn**2)-z)/(2*(1-z))).sum()-1
    try:z=brentq(f,1e-9,0.5)
    except ValueError:return qn
    return (np.sqrt(z**2+4*(1-z)*qn**2)-z)/(2*(1-z))

def blend_loglinear(p_model,p_market,w):
    """Pool log-lineal: p ∝ p_mod^w * p_mkt^(1-w). w=0 mercado puro, w=1 modelo puro."""
    raw=(np.asarray(p_model)**w)*(np.asarray(p_market)**(1-w))
    return raw/raw.sum()

def kelly(p,odds,frac=0.25,cap=0.02):
    f=max((p*odds-1)/(odds-1),0.0)
    return min(frac*f,cap)

# ----------------------------------------------------------- 8
def sample_strengths(m,teams,n,rng):
    """Muestrea (ataque, defensa) de cada equipo de su posterior marginal Normal.
    Devuelve arrays (n, len(teams)). Captura la incertidumbre EPISTEMICA."""
    A=np.array([m.attack.get(t,0.) for t in teams]); As=np.array([m.attack_se.get(t,0.) for t in teams])
    D=np.array([m.defend.get(t,0.) for t in teams]); Ds=np.array([m.defend_se.get(t,0.) for t in teams])
    return rng.normal(A,As,(n,len(teams))), rng.normal(D,Ds,(n,len(teams)))