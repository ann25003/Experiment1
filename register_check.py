import json
import numpy as np
import pandas as pd

power = pd.read_csv("data/house1_power_blk1.csv", usecols=["unix_ts", "mains"])
energy = pd.read_csv("data/house1_energy_blk1.csv", usecols=["unix_ts", "mains"])
energy = energy.apply(pd.to_numeric, errors="coerce").dropna()
register = dict(zip(energy.unix_ts.astype(int), energy.mains))

P = power.mains.values / 1000.0
t0 = int(power.unix_ts.iloc[0])

ratio = []
for h in range(len(P) // 3600):
    seg = P[h * 3600 : h * 3600 + 3601]
    if len(seg) < 3601 or t0 + h * 3600 not in register:
        continue
    integral = ((seg[:-1] + seg[1:]) / 2).sum() / 3600
    ratio.append(register[t0 + h * 3600] / integral - 1)

ratio = np.array(ratio)
out = dict(
    hours=len(ratio),
    min=float(ratio.min()),
    median=float(np.median(ratio)),
    mean=float(ratio.mean()),
    max=float(ratio.max()),
)
json.dump(out, open("register.json", "w"), indent=1)
print(out)
