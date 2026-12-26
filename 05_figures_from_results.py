"""Figures from YOUR results (outputs/*.csv). Black-and-white friendly. Run after scripts 02 and 03."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from agii_common import DOMAINS
plt.rcParams.update({"font.family": "serif", "font.size": 10})
ev = pd.read_csv("outputs/efa_eigenvalues.csv"); k = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(5, 3.4)); ax.plot(k, ev.eigenvalue[:10], "ko-", label="Observed"); ax.plot(k, ev.pa95[:10], "k--s", mfc="w", label="Parallel analysis (95th pct)")
ax.axhline(1, color="gray", lw=.7, ls=":"); ax.set_xlabel("Factor"); ax.set_ylabel("Eigenvalue"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/scree_parallel.png", dpi=300)
pr = pd.read_csv("outputs/lpa_profiles.csv", index_col=0); fig, ax = plt.subplots(figsize=(5.6, 3.6)); mk = "osD^v"; ls = ["-", "--", "-.", ":", (0, (1, 2))]
for i, (n, r) in enumerate(pr.iterrows()): ax.plot(range(5), r[DOMAINS], marker=mk[i % 5], ls=ls[i % 5], color="k", mfc="w" if i % 2 else "k", label=f"{n} ({r['pct']:.0f}%)")
ax.set_xticks(range(5)); ax.set_xticklabels(DOMAINS); ax.set_ylim(0, 1); ax.set_ylabel("Domain score (0-1)"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig("figures/lpa_profiles.png", dpi=300)
w = pd.read_csv("outputs/entropy_weights.csv", index_col=0); fig, ax = plt.subplots(figsize=(4.6, 3)); ax.bar(w.index, w.weight, color="0.6", edgecolor="k")
ax.set_ylabel("Entropy weight"); fig.tight_layout(); fig.savefig("figures/entropy_weights.png", dpi=300); print("figures written")
