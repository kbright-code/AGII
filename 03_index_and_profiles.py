"""Entropy-weighted A-GII index + latent profile analysis. Usage: python 03_index_and_profiles.py data/<file>.csv
LPA = Gaussian mixture on the 5 domain scores (diagonal covariance = conditional independence, equal to LPA 'VVI' model).
Compare with tidyLPA/Mplus in R if reviewers ask; sklearn picks BIC from its own likelihood."""
import sys, numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from agii_common import *
df = load(sys.argv[1]); X = score(df); D = domain_scores(X)          # domain scores, 1-5, higher = more augmented
n = len(D)
# --- entropy weights (manuscript Annexure C): positive-shift not needed since scores are 1-5
Pm = D / D.sum(); e = -(Pm * np.log(Pm)).sum() / np.log(n); dj = 1 - e; w = dj / dj.sum()
Z = (D - D.mean()) / D.std(ddof=1); raw = (Z * w).sum(axis=1)
idx = 100 * (raw - raw.min()) / (raw.max() - raw.min())
pd.DataFrame({"entropy_e": e, "divergence_d": dj, "weight": w}).round(4).to_csv("outputs/entropy_weights.csv")
print("Entropy weights:\n", w.round(3).to_string(), "\nsum =", round(w.sum(), 3))
print(f"A-GII 0-100: mean={idx.mean():.1f} SD={idx.std(ddof=1):.1f} skew={idx.skew():.2f} kurt={idx.kurt():.2f}")
# augmentation:dependence ratio (item level, original response metric: A mean / D mean)
raw_items = df[ALL_ITEMS]; ratio = raw_items[A_ITEMS].mean(axis=1) / raw_items[D_ITEMS].mean(axis=1)
print(f"Median A:D ratio = {ratio.median():.2f}  (definition used here: mean of A items / mean of D items, raw 1-5 responses; align with your Annexure C definition)")
# --- LPA on rescaled (0-1) domain scores
S = ((D - 1) / 4).values; rows = []; models = {}
for k in range(2, 7):
    g = GaussianMixture(k, covariance_type="diag", n_init=30, random_state=2026, reg_covar=1e-4).fit(S)
    post = g.predict_proba(S); ent = 1 - (-(post * np.log(post + 1e-12)).sum() / (n * np.log(k)))
    rows.append(dict(k=k, logL=g.score(S) * n, BIC=g.bic(S), AIC=g.aic(S), entropy=ent, min_class_pct=100 * np.bincount(g.predict(S), minlength=k).min() / n)); models[k] = g
fit = pd.DataFrame(rows); fit.round(3).to_csv("outputs/lpa_fit.csv", index=False); print("\nLPA fit:\n", fit.round(3).to_string(index=False))
kbest = int(fit.loc[fit.BIC.idxmin(), "k"]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
print(f"\nLowest BIC at k={kbest}; profiles reported for k={K} (override: python 03_... file.csv K)")
g = models[K]; lab = g.predict(S); order = np.argsort(-g.means_.mean(axis=1))
rank = {c: i for i, c in enumerate(order)}; prof = pd.Series(lab).map(rank)
means = pd.DataFrame(g.means_[order], columns=DOMAINS).round(2); means["pct"] = (100 * np.bincount(prof, minlength=K) / n).round(1)
means["A:D ratio (median)"] = [round(float(ratio[prof == i].median()), 2) for i in range(K)]
means.index = [f"Profile {i+1}" for i in range(K)]; means.to_csv("outputs/lpa_profiles.csv"); print(means.to_string())
print("\nNOTE: label profiles (Augmented/Adaptive/Dependent/Resistant) by inspecting these means; the labels are interpretive, not estimated.")
out = df[["ID"]].copy(); out[DOMAINS] = D.round(3); out["AGII"] = idx.round(2); out["PROFILE"] = prof.values + 1; out.to_csv("outputs/scored_data.csv", index=False)
