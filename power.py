import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon

EPS = 1e-12
d = pd.read_csv("data/house1_power_blk1.csv", usecols=["mains"])
P = d["mains"].values.astype(float) / 1000.0
N = len(P)
C = np.concatenate([[0], np.cumsum((P[:-1] + P[1:]) / 2)])


def Cint(t):
    k = np.clip(np.floor(t).astype(int), 0, N - 2)
    tau = t - k
    return C[k] + P[k] * tau + (P[k + 1] - P[k]) / 2 * tau**2


def xint(t):
    t = np.clip(t, 0, N - 1)
    k = np.clip(np.floor(t).astype(int), 0, N - 2)
    tau = t - k
    return P[k] * (1 - tau) + P[k + 1] * tau


DT = 5.0
NS = int(round(3600 / DT))
NW = NS // 4


def make(seg, j, rng):
    seg = np.asarray(seg)
    n = len(seg)
    dl = rng.standard_normal((n, NS + 1)) * j * DT
    dl = np.clip(dl, -0.45 * DT, 0.45 * DT)
    dl[:, 0] = 0
    t = np.arange(NS + 1) * DT + dl
    ta = seg[:, None] * 3600.0 + t
    y = xint(ta)
    return t, ta, y


def windows(t, y):
    idx = np.arange(NW)[:, None] * 4 + np.arange(5)[None, :]
    return t[:, idx], y[:, idx]


def trap(tw, yw):
    return (0.5 * (yw[..., :-1] + yw[..., 1:]) * np.diff(tw, axis=-1)).sum(-1)


def simp(tw, yw):
    out = 0
    for a in (0, 2):
        t0, t1, t2 = tw[..., a], tw[..., a + 1], tw[..., a + 2]
        y0, y1, y2 = yw[..., a], yw[..., a + 1], yw[..., a + 2]
        h0 = t1 - t0
        h1 = t2 - t1
        out = out + (h0 + h1) / 6 * (
            (2 - h1 / h0) * y0 + (h0 + h1) ** 2 / (h0 * h1) * y1 + (2 - h0 / h1) * y2
        )
    return out


def feats(tw, yw, IT, IS):
    f1 = np.log10(np.abs(IT - IS) + EPS)
    h = np.diff(tw, axis=-1)
    s = np.diff(yw, axis=-1) / h
    dd = 2 * np.diff(s, axis=-1) / (tw[..., 2:] - tw[..., :-2])
    f2 = np.log10(np.abs(dd).max(-1) + EPS)
    f3 = h.std(-1) / DT
    f4 = np.log10(
        np.abs(yw[..., 0] - 4 * yw[..., 1] + 6 * yw[..., 2] - 4 * yw[..., 3] + yw[..., 4])
        / np.sqrt(70)
        + EPS
    )
    f5 = np.log10(yw.var(-1) + EPS)
    return np.stack([f1, f2, f3, f4, f5], -1)


def refwin(ta_w):
    return Cint(ta_w[..., 4]) - Cint(ta_w[..., 0])


def stream(seg, j, rng):
    t, ta, y = make(seg, j, rng)
    tw, yw = windows(t, y)
    taw = ta[:, (np.arange(NW)[:, None] * 4 + np.arange(5)[None, :])]
    IT = trap(tw, yw)
    IS = simp(tw, yw)
    ref = refwin(taw)
    X = feats(tw, yw, IT, IS)

    u = np.arange(NS + 1) * DT
    yu = np.stack([np.interp(u, t[i], y[i]) for i in range(len(seg))])
    iu = np.arange(NW)[:, None] * 4 + np.arange(5)[None, :]
    yuw = yu[:, iu]
    IR = (
        2
        * DT
        / 45
        * (
            7 * yuw[..., 0]
            + 32 * yuw[..., 1]
            + 12 * yuw[..., 2]
            + 32 * yuw[..., 3]
            + 7 * yuw[..., 4]
        )
    )
    tab = np.asarray(seg)[:, None, None] * 3600.0 + u[iu][None]
    refR = Cint(tab[..., 4]) - Cint(tab[..., 0])
    return dict(
        IT=IT,
        IS=IS,
        IR=IR,
        ref=ref,
        refR=refR,
        X=X,
        tend=tw[..., 4],
        taend=taw[..., 4],
        ta0=taw[..., 0],
        seg=np.asarray(seg),
    )


class Q8:
    def __init__(s, mlp, sc, Xcal):
        s.mu, s.sd = sc.mean_, sc.scale_
        s.W = mlp.coefs_
        s.b = mlp.intercepts_
        s.sW = [np.abs(w).max() / 127 for w in s.W]
        s.qW = [np.round(w / sw).astype(np.int32) for w, sw in zip(s.W, s.sW)]
        a = (Xcal - s.mu) / s.sd
        s.sa = []
        for L in range(3):
            s.sa.append(np.abs(a).max() / 127)
            a = a @ s.W[L] + s.b[L]
            if L < 2:
                a = np.maximum(a, 0)
        s.qb = [np.round(b / (sa * sw)).astype(np.int64) for b, sa, sw in zip(s.b, s.sa, s.sW)]

    def predict(s, X):
        a = (X - s.mu) / s.sd
        for L in range(3):
            q = np.clip(np.round(a / s.sa[L]), -127, 127).astype(np.int64)
            acc = q @ s.qW[L].astype(np.int64) + s.qb[L]
            a = acc * (s.sa[L] * s.sW[L])
            if L < 2:
                a = np.maximum(a, 0)
        return a[:, 0]


def train(seed=0):
    rng = np.random.default_rng(seed)
    tr = range(0, 120)
    va = range(120, 144)
    Xs = []
    Z = []
    ER = []
    for j in (0, 0.1, 0.2, 0.3):
        S = stream(list(tr), j, rng)
        e = np.abs(S["IT"] - S["ref"]).ravel()
        Xs.append(S["X"].reshape(-1, 5))
        Z.append(np.log10(e + EPS))
        ER.append(e)
    X = np.concatenate(Xs)
    z = np.concatenate(Z)
    er = np.concatenate(ER)
    Xv = []
    Zv = []
    for j in (0, 0.1, 0.2, 0.3):
        S = stream(list(va), j, rng)
        Xv.append(S["X"].reshape(-1, 5))
        Zv.append(np.log10(np.abs(S["IT"] - S["ref"]).ravel() + EPS))
    Xv = np.concatenate(Xv)
    zv = np.concatenate(Zv)
    sc = StandardScaler().fit(X)
    mlp = MLPRegressor(
        hidden_layer_sizes=(8, 8),
        activation="relu",
        solver="adam",
        learning_rate_init=3e-3,
        batch_size=512,
        early_stopping=True,
        max_iter=300,
        random_state=seed,
    ).fit(sc.transform(X), z)
    dt = DecisionTreeRegressor(max_depth=5, random_state=seed).fit(X, z)
    cal = X[rng.choice(len(X), 20000, replace=False)]
    q8 = Q8(mlp, sc, cal)
    tau = np.median(er)
    r2 = lambda p: 1 - ((zv - p) ** 2).sum() / ((zv - zv.mean()) ** 2).sum()
    pm = mlp.predict(sc.transform(Xv))
    pq = q8.predict(Xv)
    pd_ = dt.predict(Xv)
    heur = np.corrcoef(Xv[:, 0], zv)[0, 1] ** 2
    info = dict(
        tau=float(tau),
        r2_dt=r2(pd_),
        r2_mlp=r2(pm),
        r2_q8=r2(pq),
        r2_heur=float(heur),
        nparams=int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)),
        ntrain=len(z),
    )
    return dict(sc=sc, mlp=mlp, dt=dt, q8=q8, tau=tau, info=info)


def evaluate(M, j, seed=1):
    rng = np.random.default_rng(seed)
    S = stream(list(range(144, 216)), j, rng)
    IT, IS, IR, ref, refR, X = S["IT"], S["IS"], S["IR"], S["ref"], S["refR"], S["X"]
    sh = IT.shape
    Xf = X.reshape(-1, 5)
    lt = np.log10(M["tau"])
    zm = M["mlp"].predict(M["sc"].transform(Xf)).reshape(sh)
    zq = M["q8"].predict(Xf).reshape(sh)
    zd = M["dt"].predict(Xf).reshape(sh)
    sel = {"AC": np.abs(IT - IS) > M["tau"], "ADT": zd > lt, "AF": zm > lt, "AQ": zq > lt}
    win = {"Tr": IT, "Si": IS, "Ro": IR}
    for k, v in sel.items():
        win[k] = np.where(v, IS, IT)
    refs = {k: ref for k in win}
    refs["Ro"] = refR
    out = {}
    Ts = [60, 300, 600, 900, 1800, 2700, 3600]
    for k in win:
        err = win[k] - refs[k]
        rmse = np.sqrt((err**2).mean(1))

        E = np.stack([np.abs(np.where(S["tend"] <= T, err, 0).sum(1)) for T in Ts], 1)
        out[k] = dict(rmse=rmse, E=E)
    fr = {k: float(sel[k].mean()) for k in sel}
    return out, fr, Ts
