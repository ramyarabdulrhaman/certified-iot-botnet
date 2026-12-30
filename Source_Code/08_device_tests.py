import json,numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
R=Path(__file__).resolve().parents[1]/"Results"; MO=("other","same","socket"); L=[json.load(open(p)) for p in sorted(R.glob("nbaiot_main_*_s*.json"))]; DV=sorted({j["device"] for j in L}); sam=np.array(["Samsung" in d for d in DV])
w=lambda n: np.array([np.mean([min(j["models"][n][f"tpr_attacked_{m}"] for m in MO) for j in L if j["device"]==d]) for d in DV])*100
O={}
for a,b in (("MonoXGB","XGB-Full"),("Hybrid","XGB-Full"),("Hybrid-Adv","XGB-Full"),("Hybrid-Adv","XGB-AdvTrain"),("Hybrid-Adv","AE-Benign"),("Hybrid","MonoXGB"),("MonoXGB","XGB-AdvTrain")):
    d=np.round(w(a)-w(b),6); nz=d[d!=0]; p=wilcoxon(nz,method="exact").pvalue if len(np.unique(abs(nz)))==len(nz) else wilcoxon(nz).pvalue
    # exact sign-flip permutation test on the mean
    S=np.array(np.meshgrid(*[[1,-1]]*9)).reshape(9,-1); perm=(np.abs((S*d[:,None]).mean(0))>=abs(d.mean())-1e-9).mean()
    O[a+" - "+b]=dict(mean=d.mean(),without_samsung=d[~sam].mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),wilcoxon=float(p),signflip=float(perm)); print(a,"-",b,{k:round(v,3) for k,v in O[a+" - "+b].items()},np.round(d,2))
json.dump(O,open(R/"device_tests.json","w"),indent=1)
