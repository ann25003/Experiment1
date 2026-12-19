import json
import numpy as np
import power
from scipy.stats import wilcoxon

meth = ["Tr", "Si", "Ro", "AC", "ADT", "AF", "AQ"]
J = [0.0, 0.1, 0.3]
SEEDS = [0, 1, 2, 3, 4]
res = {j: {k: {"rmse": [], "E": []} for k in meth} for j in J}
fr = {j: [] for j in J}
info = []
orc = {j: [] for j in J}
for s in SEEDS:
    M = power.train(s)
    info.append(M["info"])
    for j in J:
        out, f, Ts = power.evaluate(M, j, seed=100 + s)
        for k in meth:
            res[j][k]["rmse"].append(out[k]["rmse"])
            res[j][k]["E"].append(out[k]["E"])
        fr[j].append(f["AQ"])

        rng = np.random.default_rng(100 + s)
        S = power.stream(list(range(144, 216)), j, rng)
        eT = S["IT"] - S["ref"]
        eS = S["IS"] - S["ref"]
        o = np.where(np.abs(eT) < np.abs(eS), eT, eS)
        orc[j].append(
            dict(
                Tr=float(np.sqrt((eT**2).mean())),
                Or=float(np.sqrt((o**2).mean())),
                fracSi=float((np.abs(eS) < np.abs(eT)).mean()),
            )
        )
Ts = [60, 300, 600, 900, 1800, 2700, 3600]
R = {"info": info, "Ts": Ts, "tab": {}}
for j in J:
    d = {}
    for k in meth:
        rm = np.mean(res[j][k]["rmse"], axis=0)
        E = np.mean(res[j][k]["E"], axis=0)
        beta = np.array([np.polyfit(np.log(Ts[1:]), np.log(e[1:] + 1e-12), 1)[0] for e in E])
        d[k] = dict(
            rmse_mean=float(rm.mean()),
            rmse_sd_seed=float(np.std([r.mean() for r in res[j][k]["rmse"]])),
            E3600=float(E[:, -1].mean()),
            E3600_sd_seed=float(np.std([e[:, -1].mean() for e in res[j][k]["E"]])),
            beta=float(np.median(beta)),
            rm=rm.tolist(),
            E36=E[:, -1].tolist(),
        )
    R["tab"][str(j)] = d
    R["tab"][str(j)]["_fr"] = float(np.mean(fr[j]))
    R["tab"][str(j)]["_orc"] = orc[j]


def holm(p):
    p = np.array(p)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1, run)
    return adj


comps = ["Tr", "Si", "Ro", "AC", "AF"]
for metric, key in (("rmse", "rm"), ("E", "E36")):
    ps = []
    lab = []
    for j in J:
        for c in comps:
            a = np.array(R["tab"][str(j)]["AQ"][key])
            b = np.array(R["tab"][str(j)][c][key])
            if metric == "E":
                a = np.abs(a)
                b = np.abs(b)
            ps.append(wilcoxon(a, b).pvalue)
            lab.append((j, c, float(np.mean(a < b))))
    adj = holm(ps)
    R["w_" + metric] = [
        dict(j=l[0], c=l[1], win=l[2], p=float(p), padj=float(q)) for l, p, q in zip(lab, ps, adj)
    ]
json.dump(R, open("R.json", "w"))
