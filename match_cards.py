"""match_cards.py — modelo PARTIDO POR PARTIDO con la posterior bayesiana,
Dixon-Coles, de-vig de cuotas reales (Codere), blend y Kelly."""
import numpy as np
from scipy.stats import poisson
import core
Z=np.load("hier_posterior.npz",allow_pickle=True)
mteams=list(Z["teams"]);A=Z["attack"].mean(1);D=Z["defend"].mean(1);IC=Z["intercept"].mean();HA=Z["home_adv"].mean()
mtid={t:i for i,t in enumerate(mteams)};RHO=-0.05;HOSTS={"Mexico","United States","Canada"}
def eg(home,away):
    lam=np.exp(IC+A[mtid[home]]+D[mtid[away]]+HA*(home in HOSTS))
    mu =np.exp(IC+A[mtid[away]]+D[mtid[home]]+HA*(away in HOSTS))
    return lam,mu
def probs(home,away,K=10):
    lam,mu=eg(home,away)
    M=np.outer(poisson.pmf(np.arange(K+1),lam),poisson.pmf(np.arange(K+1),mu))
    M[0,0]*=1-lam*mu*RHO;M[0,1]*=1+lam*RHO;M[1,0]*=1+mu*RHO;M[1,1]*=1-RHO;M/=M.sum()
    return np.array([np.tril(M,-1).sum(),np.trace(M),np.triu(M,1).sum()]),lam,mu
def card(home,away,odds,w=0.154,bank=10000):
    p,lam,mu=probs(home,away);pk=core.devig_shin(odds)
    pb=(p**w)*(pk**(1-w));pb/=pb.sum()
    print(f"\n{home} vs {away}   (modelo xG {lam:.2f}-{mu:.2f})")
    for lab,i in [("1 "+home,0),("X",1),("2 "+away,2)]:
        ev=pb[i]*odds[i]-1; st=core.kelly(pb[i],odds[i])*bank
        flag="APOSTAR" if ev>0.04 else "-"
        print(f"  {lab:22} cuota {odds[i]:5.2f}  modelo {p[i]:.2f}  mkt {pk[i]:.2f}  blend {pb[i]:.2f}  EV {ev:+.3f}  ${st:5.0f}  {flag}")
# jornada inaugural (cuotas Codere, americano->decimal)
card("Mexico", "South Africa", [1.4, 4.2, 8.5])
card("Brazil", "Morocco", [1.617, 3.75, 5.5])
card("Germany", "Curaçao", [1.03, 13.0, 50.0])
card("Netherlands", "Japan", [1.943, 3.5, 3.7])
card("Iraq", "Norway", [14.0, 6.25, 1.19])
card("Argentina", "Algeria", [1.369, 4.4, 9.0])
card("Austria", "Jordan", [1.299, 5.1, 10.0])
card("England", "Croatia", [1.719, 3.5, 5.0])
card("Uzbekistan", "Colombia", [9.0, 4.4, 1.369])