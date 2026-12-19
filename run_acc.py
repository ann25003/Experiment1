import json
import pickle
import numpy as np
from core import *

DT = 0.05
S = pickle.load(open("segs.pkl", "rb"))
for i, s in enumerate(S):
    s["key"] = i // 3
for s in S:
    t, x = s["t"], s["x"]
    h = np.diff(t)
    s["C"] = np.r_[0, np.cumsum(0.5 * (x[:-1] + x[1:]) * h)]
    s["h"] = h


def Cint(s, q):
    t, x, C, h = s["t"], s["x"], s["C"], s["h"]
    k = np.clip(np.searchsorted(t, q, "right") - 1, 0, len(t) - 2)
    tau = q - t[k]
    return C[k] + x[k] * tau + (x[k + 1] - x[k]) / (2 * h[k]) * tau**2


def seg_windows(s, j, rng):
    t, x = s["t"], s["x"]
    T = t[-1]
    nw = int((T - 0.5 * DT) // (4 * DT))
    if nw < 4:
        return None
    NS = 4 * nw
    slack = T - NS * DT - 0.5 * DT
    t0 = rng.uniform(0, max(slack, 0))
    dl = np.clip(rng.standard_normal(NS + 1) * j * DT, -0.45 * DT, 0.45 * DT)
    dl[0] = 0
    ts = t0 + np.arange(NS + 1) * DT + dl
    y = np.interp(ts, t, x)
    idx = np.arange(nw)[:, None] * 4 + np.arange(5)[None, :]
    tw = ts[idx]
    yw = y[idx]
    ref = Cint(s, tw[:, 4]) - Cint(s, tw[:, 0])
    u = t0 + np.arange(NS + 1) * DT
    yu = np.interp(u, ts, y)
    uw = u[idx]
    IR = boole(yu[idx], DT)
    refR = Cint(s, uw[:, 4]) - Cint(s, uw[:, 0])
    IT = trap(tw, yw)
    IS = simp(tw, yw)
    return dict(
        IT=IT, IS=IS, IR=IR, ref=ref, refR=refR, X=feats(tw, yw, IT, IS, DT), tend=tw[:, 4] - ts[0]
    )


def build(segs, jl, rng):
    out = []
    for j in jl:
        for s in segs:
            w = seg_windows(s, j, rng)
            if w is not None:
                w["sid"] = id(s)
                out.append(w)
    return out


def cat(ws, k):
    return np.concatenate([w[k] for w in ws])


tr = [s for s in S if s["pid"] <= 6]
va = [s for s in S if s["pid"] == 7]
te = [s for s in S if s["pid"] >= 8]
JL = [0.0, 0.1, 0.3]
METH = ["Tr", "Si", "Ro", "AC", "ADT", "AF", "AQ"]
SEEDS = [0, 1, 2, 3, 4]
res = {j: {m: {"rmse": [], "Efull": [], "E1": [], "E2": []} for m in METH} for j in JL}
infos = []
frs = {j: [] for j in JL}
orc = {j: [] for j in JL}
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    W = build(tr, (0, 0.1, 0.2, 0.3), rng)
    X = cat(W, "X")
    er = np.abs(cat(W, "IT") - cat(W, "ref"))
    z = np.log10(er + EPS)
    Wv = build(va, (0, 0.1, 0.2, 0.3), rng)
    Xv = cat(Wv, "X")
    zv = np.log10(np.abs(cat(Wv, "IT") - cat(Wv, "ref")) + EPS)
    M = train_models(X, z, er, Xv, zv, sd)
    infos.append(M["info"])
    for j in JL:
        r2 = np.random.default_rng(100 + sd)
        Wt = build(te, (j,), r2)
        for m in METH:
            res[j][m]["rmse"].append([])
            res[j][m]["Efull"].append([])
            res[j][m]["E1"].append([])
            res[j][m]["E2"].append([])
        for w in Wt:
            win, sel = apply(M, w["X"], w["IT"], w["IS"], w["IR"])
            for m in METH:
                ref = w["refR"] if m == "Ro" else w["ref"]
                e = win[m] - ref
                res[j][m]["rmse"][-1].append(np.sqrt((e**2).mean()))
                res[j][m]["Efull"][-1].append(abs(e.sum()))
                res[j][m]["E1"][-1].append(abs(e[w["tend"] <= 1.0].sum()))
                res[j][m]["E2"][-1].append(abs(e[w["tend"] <= 2.0].sum()))
            frs[j].append(float(sel["AQ"].mean()))
            eT = w["IT"] - w["ref"]
            eS = w["IS"] - w["ref"]
            orc[j].append(
                (
                    float((eT**2).sum()),
                    float((np.where(abs(eT) < abs(eS), eT, eS) ** 2).sum()),
                    len(eT),
                    float((abs(eS) < abs(eT)).sum()),
                )
            )

meta = []
for s in te:
    if seg_windows(s, 0, np.random.default_rng(0)) is not None:
        meta.append((s["key"], s["act"], s["pl"]))
keys = np.array([m[0] for m in meta])
acts = np.array([m[1] for m in meta])
out = {"info": infos, "n_test_segments": len(meta), "tab": {}}
uk = np.unique(keys)


def pertrial(v):
    v = np.asarray(v).mean(0)
    return np.array([v[keys == k].mean() for k in uk])


tab = {}
for j in JL:
    tab[j] = {m: {k: pertrial(res[j][m][k]) for k in ("rmse", "Efull", "E1", "E2")} for m in METH}
comps = ["Tr", "Si", "Ro", "AC", "AF"]
for metric in ("rmse", "Efull"):
    ps = []
    lab = []
    for j in JL:
        for c in comps:
            a = tab[j]["AQ"][metric]
            b = tab[j][c][metric]
            ps.append(wilcoxon(a, b).pvalue)
            lab.append((j, c, float(np.mean(a < b))))
    adj = holm(ps)
    out["w_" + metric] = [
        dict(j=l[0], c=l[1], win=l[2], p=float(p), padj=float(q)) for l, p, q in zip(lab, ps, adj)
    ]
out["means"] = {
    str(j): {
        m: {k: float(tab[j][m][k].mean()) for k in ("rmse", "Efull", "E1", "E2")} for m in METH
    }
    for j in JL
}
out["fr"] = {str(j): float(np.mean(frs[j])) for j in JL}
out["oracle"] = {
    str(j): dict(
        tr=float(np.sqrt(sum(a[0] for a in orc[j]) / sum(a[2] for a in orc[j]))),
        orc=float(np.sqrt(sum(a[1] for a in orc[j]) / sum(a[2] for a in orc[j]))),
        fracSi=float(sum(a[3] for a in orc[j]) / sum(a[2] for a in orc[j])),
    )
    for j in JL
}

ukacts = np.array([acts[keys == k][0] for k in uk])
out["byact"] = {
    str(j): {
        a: dict(
            Tr=float(tab[j]["Tr"]["rmse"][ukacts == a].mean()),
            AQ=float(tab[j]["AQ"]["rmse"][ukacts == a].mean()),
            Si=float(tab[j]["Si"]["rmse"][ukacts == a].mean()),
            Ro=float(tab[j]["Ro"]["rmse"][ukacts == a].mean()),
            winAQvsTr=float(
                np.mean(tab[j]["AQ"]["rmse"][ukacts == a] < tab[j]["Tr"]["rmse"][ukacts == a])
            ),
            n=int((ukacts == a).sum()),
        )
        for a in np.unique(ukacts)
    }
    for j in JL
}
out["n_trials"] = int(len(uk))
json.dump(out, open("acc_res.json", "w"), indent=1)
