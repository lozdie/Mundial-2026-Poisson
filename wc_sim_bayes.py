"""
wc_sim_bayes.py — Montecarlo del Mundial 2026 alimentado por la POSTERIOR
jerarquica bayesiana (build_hier.py). El nivel externo ya no aproxima: usa
las muestras reales de la posterior conjunta (con correlaciones). El nivel
interno simula partidos (azar del futbol).
"""
import numpy as np
rng=np.random.default_rng(7)
Z=np.load("hier_posterior.npz",allow_pickle=True)
mteams=list(Z["teams"]); ATT=Z["attack"]; DEF=Z["defend"]; IC=Z["intercept"]; HA=Z["home_adv"]
team_conf=Z["team_conf"]; confs=list(Z["confs"]); S=ATT.shape[1]
mtid={t:i for i,t in enumerate(mteams)}

GROUPS={"A":["Mexico","South Korea","South Africa","Czech Republic"],
"B":["Canada","Switzerland","Qatar","Bosnia and Herzegovina"],"C":["Brazil","Morocco","Scotland","Haiti"],
"D":["United States","Paraguay","Australia","Turkey"],"E":["Germany","Ivory Coast","Ecuador","Curacao"],
"F":["Netherlands","Japan","Tunisia","Sweden"],"G":["Belgium","Egypt","Iran","New Zealand"],
"H":["Spain","Saudi Arabia","Uruguay","Cape Verde"],"I":["France","Senegal","Norway","DR Congo"],
"J":["Argentina","Algeria","Austria","Jordan"],"K":["Portugal","Uzbekistan","Colombia","Iraq"],
"L":["England","Croatia","Panama","Ghana"]}
WCCONF={**{t:"UEFA" for t in["England","France","Croatia","Norway","Portugal","Germany","Netherlands","Austria","Belgium","Scotland","Spain","Switzerland","Sweden","Turkey","Bosnia and Herzegovina","Czech Republic"]},
**{t:"CONMEBOL" for t in["Argentina","Brazil","Colombia","Ecuador","Paraguay","Uruguay"]},
**{t:"CAF" for t in["Algeria","Cape Verde","Ivory Coast","Egypt","Ghana","Morocco","Senegal","South Africa","Tunisia","DR Congo"]},
**{t:"CONCACAF" for t in["United States","Canada","Mexico","Curacao","Haiti","Panama"]},
**{t:"AFC" for t in["Australia","Iran","Japan","Jordan","South Korea","Qatar","Saudi Arabia","Uzbekistan","Iraq"]},
**{t:"OFC" for t in["New Zealand"]}}
HOSTS={"Mexico","United States","Canada"}
teams=[t for gp in GROUPS.values() for t in gp]; T=len(teams); tid={t:i for i,t in enumerate(teams)}
host=np.array([t in HOSTS for t in teams])
gidx=[[tid[t] for t in gp] for gp in GROUPS.values()]

# build (S, T) attack/defend for the 48 WC teams; impute missing via confederation mean per draw
conf_members={c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
def vecs(team):
    if team in mtid: return ATT[mtid[team]], DEF[mtid[team]]
    c=WCCONF.get(team,"OTHER"); mem=conf_members.get(c) or conf_members.get("OTHER")
    return ATT[mem].mean(0), DEF[mem].mean(0)         # impute = conf mean (per draw)
Awc=np.array([vecs(t)[0] for t in teams]); Dwc=np.array([vecs(t)[1] for t in teams])  # (T,S)
missing=[t for t in teams if t not in mtid]
print(f"posterior draws S={S}  WC teams imputed (conf mean): {missing}")

def run_inner(a,d,ic,ha,K):
    pts=np.zeros((K,T));gd=np.zeros((K,T));gf=np.zeros((K,T))
    for ids in gidx:
        for x in range(4):
            for y in range(x+1,4):
                i,j=ids[x],ids[y]
                gx=rng.poisson(np.exp(ic+a[i]+d[j]+ha*host[i]),K)
                gy=rng.poisson(np.exp(ic+a[j]+d[i]+ha*host[j]),K)
                pts[:,i]+=np.where(gx>gy,3,np.where(gx==gy,1,0)); pts[:,j]+=np.where(gy>gx,3,np.where(gx==gy,1,0))
                gd[:,i]+=gx-gy; gd[:,j]+=gy-gx; gf[:,i]+=gx; gf[:,j]+=gy
    sc=pts*1e6+gd*1e3+gf+rng.random((K,T))
    W=np.zeros((K,12),int);R=np.zeros((K,12),int);Th=np.zeros((K,12),int);Ths=np.zeros((K,12))
    for k,ids in enumerate(gidx):
        ids=np.array(ids);o=np.argsort(-sc[:,ids],1)
        W[:,k]=ids[o[:,0]];R[:,k]=ids[o[:,1]];Th[:,k]=ids[o[:,2]];Ths[:,k]=np.take_along_axis(sc[:,ids],o[:,2:3],1)[:,0]
    best=np.take_along_axis(Th,np.argsort(-Ths,1)[:,:8],1)
    arr=np.concatenate([W,R,best],1)
    for _ in range(5):
        n=arr.shape[1];nx=np.zeros((K,n//2),int)
        for q in range(n//2):
            i,j=arr[:,q],arr[:,n-1-q]
            gi=rng.poisson(np.exp(ic+a[i]+d[j]+ha*host[i]));gj=rng.poisson(np.exp(ic+a[j]+d[i]+ha*host[j]))
            win=(gi>gj)|((gi==gj)&(rng.random(K)<0.5));nx[:,q]=np.where(win,i,j)
        arr=nx
    return np.bincount(arr[:,0],minlength=T)/K

M,K=250,200
sel=rng.choice(S,M,replace=False)
P=np.array([run_inner(Awc[:,s],Dwc[:,s],IC[s],HA[s],K) for s in sel])  # (M,T)
mean=P.mean(0)*100; lo=np.percentile(P,5,0)*100; hi=np.percentile(P,95,0)*100
order=np.argsort(-mean)
print(f"\n=== WC2026 — BAYESIAN hierarchical Monte Carlo (M={M} posterior draws x K={K}) ===")
print(f"{'team':22}{'Champion%':>10}   90% credible band")
for i in order[:14]:
    print(f"{teams[i]:22}{mean[i]:9.1f}    [{lo[i]:4.1f}, {hi[i]:4.1f}]")

# ---- shrinkage / partial pooling illustration ----
net=(ATT-DEF)  # (T_model, S)
nm=net.mean(1); ns=net.std(1)
print("\nPartial pooling — net rating posterior (mean +/- sd), por confederacion:")
for c in confs:
    mem=[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c]
    cm=net[mem].mean()  # confederation centroid
    # team most shrunk (widest posterior) vs most certain in this conf
    sds=ns[mem]; wide=mem[int(np.argmax(sds))]; narrow=mem[int(np.argmin(sds))]
    print(f"  {c:9} center={cm:+.2f} | mas incierto: {mteams[wide]:16}{nm[wide]:+.2f}±{ns[wide]:.2f}"
          f" | mas cierto: {mteams[narrow]:14}{nm[narrow]:+.2f}±{ns[narrow]:.2f}")