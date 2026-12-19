import pickle
import numpy as np

N = 180001
DT = 0.05
JITTER = 0.3

segs = pickle.load(open("segs.pkl", "rb"))
rng = np.random.default_rng(0)

t_out = []
y_out = []
offset = 0.0
total = 0
k = 0
while total < N:
    s = segs[k % len(segs)]
    k += 1
    n = int((s["t"][-1] - 0.5 * DT) // DT) + 1
    grid = np.arange(n) * DT
    dl = np.clip(rng.standard_normal(n) * JITTER * DT, -0.45 * DT, 0.45 * DT)
    dl[0] = 0
    ts = grid + dl
    t_out.append(offset + ts)
    y_out.append(np.interp(ts, s["t"], s["x"]))
    offset += n * DT
    total += n

t = np.concatenate(t_out)[:N].astype(np.float64)
y = np.concatenate(y_out)[:N].astype(np.float32)
t.tofile("t.bin")
y.tofile("y.bin")
