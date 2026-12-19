import glob
import pickle
import re
import numpy as np
import pandas as pd

G = 9.80665


def load(maxgap=0.05, mindur=2.5, mindt=0.003):
    fs = [f for f in glob.glob("data/Dataset/*/*.csv") if re.search(r"_(Wrist|Waist)_Trial_", f)]
    segs = []
    for f in sorted(fs):
        pid = int(re.search(r"/P(\d+)-", f).group(1))
        act, pl = re.search(r"/([A-Za-z]+)_(Wrist|Waist)_", f).groups()
        d = pd.read_csv(
            f, usecols=["timestamp", "userAccelerationX", "userAccelerationY", "userAccelerationZ"]
        ).dropna()
        t = d.timestamp.values / 1000.0
        o = np.argsort(t, kind="stable")
        d = d.iloc[o]
        t = t[o]

        keep = np.ones(len(t), bool)
        last = t[0]
        for i in range(1, len(t)):
            if t[i] - last < mindt:
                keep[i] = False
            else:
                last = t[i]
        d = d[keep]
        t = t[keep]
        if len(t) < 50:
            continue
        cut = np.where(np.diff(t) > maxgap)[0] + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)]):
            if b - a >= 50 and t[b - 1] - t[a] >= mindur:
                for ax in ("X", "Y", "Z"):
                    x = d["userAcceleration" + ax].values[a:b] * G
                    segs.append(
                        dict(
                            pid=pid, act=act, pl=pl, ax=ax, f=f.split("/")[-1], t=t[a:b] - t[a], x=x
                        )
                    )
    return segs


if __name__ == "__main__":
    pickle.dump(load(), open("segs.pkl", "wb"))
