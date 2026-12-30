"""Step 1. Sample N-BaIoT and parse IoT-23. Usage: 01_prepare_data.py nbaiot | iot23"""
import json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from common import *

DEVICES = ["Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell", "Philips_B120N10_Baby_Monitor",
           "Provision_PT_737E_Security_Camera", "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
           "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera"]
N_ATT = 10000                                              # rows kept per attack file


def device(d):
    src = RAW / "nbaiot" / d; X, lab, tot = [], [], {}
    A = pd.read_csv(src / "benign_traffic.csv"); assert list(A.columns) == CN, "unexpected columns"
    X.append(A.to_numpy(np.float64)); lab += ["benign"] * len(A); tot["benign"] = len(A)
    r = np.random.default_rng(DEVICES.index(d))
    for a in ("gafgyt", "mirai"):
        if not (src / f"{a}_attacks.rar").exists(): continue            # two devices have no Mirai captures
        with tempfile.TemporaryDirectory(dir=PROC) as t:
            subprocess.run(["tar", "-xf", str(src / f"{a}_attacks.rar"), "-C", t], check=True)
            for f in sorted(os.listdir(t)):
                A = pd.read_csv(os.path.join(t, f)); assert list(A.columns) == CN
                k = f"{a}_{f[:-4]}"; tot[k] = len(A)
                i = np.sort(r.choice(len(A), min(N_ATT, len(A)), replace=False))
                X.append(A.to_numpy(np.float64)[i]); lab += [k] * len(i)
    np.savez(PROC / f"nbaiot_{d}.npz", X=np.concatenate(X), lab=np.array(lab))
    return d, tot

def parse(p):
    n = os.path.basename(p).split(".conn")[0]
    head = next(l for l in open(p, encoding="latin1") if l.startswith("#fields")); tabbed = head.rstrip().endswith("det_label")   # label in own columns
    d = pd.read_csv(p, sep="\t", comment="#", header=None, usecols=[0, 2, 4, 5, 6, 8, 11, 16, 17, 18, 20] + [21, 22] * tabbed,
                    dtype=str, encoding="latin1", on_bad_lines="skip", keep_default_na=False)
    if tabbed: d[20] = d[20] + " " + d[21] + " " + d[22]; d = d.drop(columns=[21, 22])
    d.columns = ["ts", "src", "dst", "dport", "proto", "dur", "state", "opk", "oby", "rpk", "lab"]
    N = len(d); lab = d.lab.str.split().str[1:].str.join(" ")
    if (lab == "").mean() > .5: return n, N, "no labels in file"
    v4 = d.src.str.match(r"^(192\.168|10\.)"); mal = lab.str.lower().str.startswith("malicious")
    dev = (d.src[mal & v4] if (mal & v4).any() else d.src[v4 & ~d.src.str.endswith(".1")]).value_counts().index[0]
    s = d.src == dev; d, lab, mal = d[s], lab[s], mal[s]
    num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0).to_numpy(np.float64)
    vol = mal & lab.str.contains("PortScan|DDoS|Okiru|Attack", case=False) & ~lab.str.contains("C&C")   # volumetric; other malicious = C&C, download
    np.savez_compressed(PROC / f"iot23_{n}.npz", ts=num("ts"), dst=d.dst.to_numpy(str), dport=num("dport").astype(np.int32),
                        proto=d.proto.to_numpy(str), dur=num("dur"), opk=num("opk"), oby=num("oby"), rpk=num("rpk"),
                        state=d.state.to_numpy(str), kind=np.where(vol, 2, np.where(mal, 1, 0)).astype(np.int8))
    return n, N, dev, lab.value_counts().to_dict()


if __name__ == "__main__":
    if sys.argv[1] == "nbaiot":
        with ProcessPoolExecutor(2) as ex: R = dict(ex.map(device, DEVICES))
        json.dump(R, open(RESULTS / "nbaiot_counts.json", "w"), indent=1); print(R)
    else:
        fs = sorted((RAW / "iot23").glob("*.labeled"), key=lambda p: -p.stat().st_size)
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(parse, map(str, fs)))
        json.dump(R, open(RESULTS / "iot23_counts.json", "w"), indent=1); [print(x) for x in R]
