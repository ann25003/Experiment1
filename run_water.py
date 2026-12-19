import json
import sys
import numpy as np
import pandas as pd
from core import *

DT = 12.0
PCT = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
d = pd.read_csv("data/hh-08/smartmeter.csv", usecols=["unixtime", "total_m3"])
t = d.unixtime.values.astype(float)
V = d.total_m3.values * 1000.0
o = np.argsort(t, kind="stable")
t = t[o]
V = V[o]
ok = np.r_[True, np.diff(t) > 0]
t = t[ok]
V = V[ok]
dt = np.diff(t)
dV = np.diff(V)
good = (dt <= 30) & (dV >= 0)

segs = []
i = 0
n = len(good)
L = 300
while i < n:
    if not good[i]:
        i += 1
        continue
    j = i
    while j < n and good[j]:
        j += 1
    for a in range(i, j - L + 1, L):
        segs.append((a, a + L))
    i = j


def mk(a, b):
    tt = t[a : b + 1]
    VV = V[a : b + 1]
    tm = 0.5 * (tt[:-1] + tt[1:])
    q = np.diff(VV) / np.diff(tt)
    nw = len(q) // 4 * 4
    tm = tm[:nw]
    q = q[:nw]

    def Vint(x):
        return np.interp(x, tt, VV)

    idx = np.arange(nw // 4)[:, None] * 4 + np.arange(5)[None, :]
    idx = idx[idx[:, -1] < nw]
    tw = tm[idx]
    yw = q[idx]
    ref = Vint(tw[:, 4]) - Vint(tw[:, 0])
    u = tw[:, 0:1] + np.arange(5)[None, :] * (tw[:, 4:5] - tw[:, 0:1]) / 4
    yu = np.stack([np.interp(u[k], tm, q) for k in range(len(u))])
    hh = (tw[:, 4] - tw[:, 0]) / 4
    IR = 2 * hh / 45 * (7 * yu[:, 0] + 32 * yu[:, 1] + 12 * yu[:, 2] + 32 * yu[:, 3] + 7 * yu[:, 4])
    refR = Vint(u[:, 4]) - Vint(u[:, 0])
    IT = trap(tw, yw)
    IS = simp(tw, yw)
    return dict(
        IT=IT,
        IS=IS,
        IR=IR,
        ref=ref,
        refR=refR,
        X=feats(tw, yw, IT, IS, DT),
        vol=float(VV[-1] - VV[0]),
        t0=tt[0],
        act=(yw.max(1) > yw.min(1)),
    )


W = [mk(a, b) for a, b in segs]
T0 = np.array([w["t0"] for w in W])
o = np.argsort(T0)
W = [W[i] for i in o]
n = len(W)
ntr = int(0.6 * n)
nva = int(0.15 * n)
tr = W[:ntr]
va = W[ntr : ntr + nva]
te = W[ntr + nva :]


def cat(ws, k, act=False):
    return np.concatenate([w[k][w["act"]] if act else w[k] for w in ws])


X = cat(tr, "X", 1)
er = np.abs(cat(tr, "IT", 1) - cat(tr, "ref", 1))
z = np.log10(er + EPS)
Xv = cat(va, "X", 1)
zv = np.log10(np.abs(cat(va, "IT", 1) - cat(va, "ref", 1)) + EPS)
METH = ["Tr", "Si", "Ro", "AC", "ADT", "AF", "AQ"]
SEEDS = [0, 1, 2, 3, 4]
R = {m: {"rmse": [], "E": []} for m in METH}
infos = []
frs = []
orc = [0, 0, 0, 0]
for sd in SEEDS:
    M = train_models(X, z, er, Xv, zv, sd, PCT)
    infos.append(M["info"])
    for m in METH:
        R[m]["rmse"].append([])
        R[m]["E"].append([])
    for w in te:
        win, sel = apply(M, w["X"], w["IT"], w["IS"], w["IR"])
        for m in METH:
            ref = w["refR"] if m == "Ro" else w["ref"]
            e = win[m] - ref
            R[m]["rmse"][-1].append(np.sqrt((e**2).mean()))
            R[m]["E"][-1].append(abs(e.sum()))
        if sd == 0:
            a = w["act"]
            frs.append(float(sel["AQ"][a].mean()) if a.any() else np.nan)
            eT = w["IT"] - w["ref"]
            eS = w["IS"] - w["ref"]
            orc[0] += (eT[a] ** 2).sum()
            orc[1] += (np.where(abs(eT) < abs(eS), eT, eS)[a] ** 2).sum()
            orc[2] += a.sum()
            orc[3] += (abs(eS) < abs(eT))[a].sum()
vol = np.array([w["vol"] for w in te])
A = vol >= 5
out = {
    "n_test": len(te),
    "n_active": int(A.sum()),
    "n_train_win": int(len(X)),
    "fr_active": float(np.nanmean(np.array(frs)[A])),
    "oracle": dict(
        tr=float(np.sqrt(orc[0] / orc[2])),
        orc=float(np.sqrt(orc[1] / orc[2])),
        fracSi=float(orc[3] / orc[2]),
    ),
}
tab = {m: {k: np.mean(R[m][k], 0) for k in ("rmse", "E")} for m in METH}
out["info"] = infos[0]
out["infos"] = infos
out["means_all"] = {m: {k: float(tab[m][k].mean()) for k in tab[m]} for m in METH}
out["means_act"] = {m: {k: float(tab[m][k][A].mean()) for k in tab[m]} for m in METH}
for sub, mask in (("all", np.ones(len(te), bool)), ("act", A)):
    for metric in ("rmse", "E"):
        ps = []
        lab = []
        for c in ["Tr", "Si", "Ro", "AC", "AF"]:
            a = tab["AQ"][metric][mask]
            b = tab[c][metric][mask]
            try:
                p = wilcoxon(a, b).pvalue
            except Exception:
                p = 1.0
            ps.append(p)
            lab.append((c, float(np.mean(a < b))))
        adj = holm(ps)
        out[f"w_{sub}_{metric}"] = [dict(c=l[0], win=l[1], padj=float(q)) for l, q in zip(lab, adj)]
json.dump(out, open("water_res.json", "w"), indent=1)
