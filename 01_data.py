import numpy as np, pandas as pd, sys
from agii_common import *
rng = np.random.default_rng(2026)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1440
prof_share = np.array([.31, .34, .21, .14])
prof_mean = np.array([[.85,.80,.78,.72,.82],[.62,.68,.55,.48,.60],[.60,.72,.40,.45,.38],[.25,.22,.28,.30,.20]])
cls = rng.choice(4, N, p=prof_share)
dom = prof_mean[cls] + rng.normal(0, .09, (N, 5))              # latent domain level, 0-1
g = rng.normal(0, .06, (N, 1))                                  # shared general factor
dom = np.clip(dom + g, 0.02, 0.98)
rows = {}
for j, d in enumerate(DOMAINS):
    for k, p in enumerate(PATHWAY[d]):
        lam = rng.uniform(.65, .85)
        latent = (dom[:, j] - .5) * 4 * lam + rng.normal(0, .55, N)      # oriented: high = augmented
        raw = 3 + latent
        if p == "D": raw = 6 - raw                                       # D items are answered in the dependence direction
        rows[f"{d}{k+1}"] = np.clip(np.rint(raw), 1, 5).astype(int)
df = pd.DataFrame(rows)
df.insert(0, "ID", np.arange(1, N + 1))
df["GENDER"] = rng.choice([1, 2, 3], N, p=[.513, .478, .009])
df["EDU"] = rng.choice([1, 2, 3], N, p=[.11, .53, .36])
df["RES"] = rng.choice([1, 2, 3], N, p=[.479, .338, .183])
df["REGION"] = rng.choice([1,2,3,4,5,6], N, p=[.192,.21,.15,.165,.131,.152])
df["AI_FREQ"] = rng.choice([1,2,3,4,5], N, p=[.63,.2,.1,.05,.02])
dep = 5 - 4 * dom.mean(axis=1) + rng.normal(0, .5, N)
df["INDEP"] = np.clip(np.rint(1 + 4 * dom.mean(axis=1) + rng.normal(0, .8, N)), 1, 5).astype(int)   # "I can work independently of AI"
df["ANX"] = np.clip(1 + (1 - dom.mean(axis=1)) * 4 + rng.normal(0, .5, N), 1, 5).round(2)
df["SKILL"] = np.clip(1 + dom[:, 4] * 4 + rng.normal(0, .6, N), 1, 5).round(2)
df["DISPL"] = np.clip(1 + (1 - dom[:, 4]) * 4 + rng.normal(0, .6, N), 1, 5).round(2)
df["TEST_DATA"] = 1
df.to_csv("data/agii_test_data.csv", index=False)
print("written data/agii_test_data.csv", df.shape)
