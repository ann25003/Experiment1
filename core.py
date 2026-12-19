import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon

EPS = 1e-12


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


def boole(yw, DT):
    return (
        2
        * DT
        / 45
        * (7 * yw[..., 0] + 32 * yw[..., 1] + 12 * yw[..., 2] + 32 * yw[..., 3] + 7 * yw[..., 4])
    )


def feats(tw, yw, IT, IS, DT):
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


class Q8:
    def __init__(s, mlp, sc, Xcal, pct=100.0):
        s.mu, s.sd = sc.mean_, sc.scale_
        s.W = mlp.coefs_
        s.b = mlp.intercepts_
        s.sW = [np.abs(w).max() / 127 for w in s.W]
        s.qW = [np.round(w / sw).astype(np.int32) for w, sw in zip(s.W, s.sW)]
        a = (Xcal - s.mu) / s.sd
        s.sa = []
        for L in range(3):
            s.sa.append(np.percentile(np.abs(a), pct) / 127)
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


def train_models(X, z, er, Xv, zv, seed, pct=100.0):
    rng = np.random.default_rng(seed)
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
    cal = X[rng.choice(len(X), min(20000, len(X)), replace=False)]
    q8 = Q8(mlp, sc, cal, pct)
    tau = float(np.median(er))
    r2 = lambda p: 1 - ((zv - p) ** 2).sum() / ((zv - zv.mean()) ** 2).sum()
    info = dict(
        tau=tau,
        r2_dt=r2(dt.predict(Xv)),
        r2_mlp=r2(mlp.predict(sc.transform(Xv))),
        r2_q8=r2(q8.predict(Xv)),
        r2_heur=float(np.corrcoef(Xv[:, 0], zv)[0, 1] ** 2),
        nparams=int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)),
    )
    return dict(sc=sc, mlp=mlp, dt=dt, q8=q8, tau=tau, info=info)


def apply(M, X, IT, IS, IR):
    lt = np.log10(M["tau"])
    zm = M["mlp"].predict(M["sc"].transform(X))
    zq = M["q8"].predict(X)
    zd = M["dt"].predict(X)
    sel = {"AC": np.abs(IT - IS) > M["tau"], "ADT": zd > lt, "AF": zm > lt, "AQ": zq > lt}
    win = {"Tr": IT, "Si": IS, "Ro": IR}
    for k, v in sel.items():
        win[k] = np.where(v, IS, IT)
    return win, sel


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
