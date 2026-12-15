"""outright_blend.py — conecta la probabilidad de campeon del modelo bayesiano
con las cuotas reales de campeon (Codere), de-vig + blend log-lineal + EV/Kelly."""
import numpy as np, core
rng=np.random.default_rng(7)
Z=np.load("hier_posterior.npz",allow_pickle=True)
mteams=list(Z["teams"]);ATT=Z["attack"];DEF=Z["defend"];IC=Z["intercept"];HA=Z["home_adv"]
team_conf=Z["team_conf"];confs=list(Z["confs"]);S=ATT.shape[1];mtid={t:i for i,t in enumerate(mteams)}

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
teams=[t for gp in GROUPS.values() for t in gp];T=len(teams);tid={t:i for i,t in enumerate(teams)}
host=np.array([t in HOSTS for t in teams]);gidx=[[tid[t] for t in gp] for gp in GROUPS.values()]
conf_members={c:[mtid[t] for t in mteams if confs[team_conf[mtid[t]]]==c] for c in confs}
def vecs(t):
    if t in mtid: return ATT[mtid[t]],DEF[mtid[t]]
    mem=conf_members.get(WCCONF.get(t,"OTHER")) or conf_members["OTHER"]; return ATT[mem].mean(0),DEF[mem].mean(0)
Awc=np.array([vecs(t)[0] for t in teams]);Dwc=np.array([vecs(t)[1] for t in teams])

def inner(a,d,ic,ha,K):
    pts=np.zeros((K,T));gd=np.zeros((K,T));gf=np.zeros((K,T))
    for ids in gidx:
        for x in range(4):
            for y in range(x+1,4):
                i,j=ids[x],ids[y]
                gx=rng.poisson(np.exp(ic+a[i]+d[j]+ha*host[i]),K);gy=rng.poisson(np.exp(ic+a[j]+d[i]+ha*host[j]),K)
                pts[:,i]+=np.where(gx>gy,3,np.where(gx==gy,1,0));pts[:,j]+=np.where(gy>gx,3,np.where(gx==gy,1,0))
                gd[:,i]+=gx-gy;gd[:,j]+=gy-gx;gf[:,i]+=gx;gf[:,j]+=gy
    sc=pts*1e6+gd*1e3+gf+rng.random((K,T))
    W=np.zeros((K,12),int);R=np.zeros((K,12),int);Th=np.zeros((K,12),int);Ths=np.zeros((K,12))
    for k,ids in enumerate(gidx):
        ids=np.array(ids);o=np.argsort(-sc[:,ids],1)
        W[:,k]=ids[o[:,0]];R[:,k]=ids[o[:,1]];Th[:,k]=ids[o[:,2]];Ths[:,k]=np.take_along_axis(sc[:,ids],o[:,2:3],1)[:,0]
    best=np.take_along_axis(Th,np.argsort(-Ths,1)[:,:8],1);arr=np.concatenate([W,R,best],1)
    for _ in range(5):
        n=arr.shape[1];nx=np.zeros((K,n//2),int)
        for q in range(n//2):
            i,j=arr[:,q],arr[:,n-1-q]
            gi=rng.poisson(np.exp(ic+a[i]+d[j]+ha*host[i]));gj=rng.poisson(np.exp(ic+a[j]+d[i]+ha*host[j]))
            win=(gi>gj)|((gi==gj)&(rng.random(K)<0.5));nx[:,q]=np.where(win,i,j)
        arr=nx
    return np.bincount(arr[:,0],minlength=T)/K

M,K=250,200;sel=rng.choice(S,M,replace=False)
pmod=np.array([inner(Awc[:,s],Dwc[:,s],IC[s],HA[s],K) for s in sel]).mean(0)  # champion prob (model)

# ----- real Codere champion odds (decimal); +X -> X/100+1 -----
DEC={"Spain":5.50,"England":7.00,"Argentina":9.00,"Brazil":9.00,"France":6.00,"Portugal":9.00,
"Germany":15.0,"Netherlands":19.0,"Norway":27.0,"Belgium":34.0,"Colombia":35.0,"Uruguay":67.0,
"Mexico":67.0,"Croatia":80.0,"Ecuador":100.0,"United States":65.0,"Morocco":50.0,"Switzerland":75.0,
"Japan":50.0,"Senegal":126.0,"Austria":150.0,"Paraguay":160.0,"Turkey":80.0,"Sweden":120.0,"Canada":160.0,
"Czech Republic":250.,"Scotland":250.,"South Africa":250.,"Tunisia":250.,"Egypt":250.,"Algeria":250.,
"DR Congo":250.,"New Zealand":250.,"South Korea":250.,"Saudi Arabia":250.,"Qatar":250.,"Australia":250.,
"Ghana":250.,"Ivory Coast":250.,"Iraq":250.,"Uzbekistan":250.,"Jordan":250.,"Haiti":250.,"Curacao":250.,
"Cape Verde":250.,"Iran":250.,"Panama":250.,"Bosnia and Herzegovina":250.}
dec=np.array([DEC[t] for t in teams]); q=1/dec; Phi=q.sum(); pmkt=q/Phi   # de-vig por normalizacion
w=0.154
pbl=(pmod**w)*(pmkt**(1-w)); pbl/=pbl.sum()
ev=pbl*dec-1
print(f"overround outrights = {Phi:.3f}  (margen {100*(Phi-1):.0f}% sobre 48 equipos)\n")
print(f"{'team':16}{'modelo%':>8}{'mercado%':>9}{'blend%':>8}{'cuota':>7}{'EV':>8}{'Kelly%':>8}")
order=np.argsort(-pbl)
for i in order[:16]:
    k=core.kelly(pbl[i],dec[i],frac=0.25,cap=0.05)*100
    print(f"{teams[i]:16}{pmod[i]*100:7.1f}{pmkt[i]*100:9.1f}{pbl[i]*100:8.1f}{dec[i]:7.1f}{ev[i]:+8.2f}{k:8.2f}")
print("\n+EV outrights (blend):", [teams[i] for i in order if ev[i]>0][:10] or "ninguno")