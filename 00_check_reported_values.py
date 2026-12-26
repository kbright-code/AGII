"""Arithmetic consistency check of the statistics REPORTED in the manuscript (no raw data needed).
Recomputes what can be derived from other reported numbers. Run: python 00_check_reported_values.py"""
import numpy as np
from scipy import stats
from agii_common import REPORTED_WEIGHTS
def rmsea(chi, df, n): return np.sqrt(max(chi - df, 0) / (df * (n - 1)))
print("== CFA fit ==")
for name, chi, df, rep in [("five-factor", 684.2, 265, .047), ("second-order", 706.9, 270, .048)]:
    print(f"{name}: chi2/df={chi/df:.2f}  RMSEA(n=720)={rmsea(chi,df,720):.3f} (reported {rep})")
dchi, ddf = 706.9 - 684.2, 5
print(f"Delta chi2={dchi:.1f}, df={ddf}, p={stats.chi2.sf(dchi,ddf):.5f}")
print("\n== EFA ==")
ev = [4.83, 4.12, 3.68, 3.21, 2.77]
print(f"sum of 5 initial eigenvalues={sum(ev):.2f} -> {sum(ev)/25*100:.1f}% of 25 (extraction-sum value reported: 61.1%)")
print("\n== Weights ==")
print("sum of entropy weights =", round(sum(REPORTED_WEIGHTS.values()), 3))
print("\n== Index ==")
print("pooled subsample mean =", round((57.9 + 58.8) / 2, 2), "(reported full-sample 58.4)")
sh = np.array([.31, .34, .21, .14]); print("profile shares sum =", sh.sum())
pm = np.array([[.85,.80,.78,.72,.82],[.62,.68,.55,.48,.60],[.60,.72,.40,.45,.38],[.25,.22,.28,.30,.20]])
w = np.array(list(REPORTED_WEIGHTS.values()))
print("share-weighted domain means:", (sh @ pm).round(3), "-> weighted 0-100 mean (approx. only):", round(float(w @ (sh @ pm)) * 100, 1))
print("\n== Effect size implied by reported t ==")
N = 1440
for lab, n1, n2, t in [("Dependent vs Augmented (anxiety)", .21*N, .31*N, 9.41)]:
    d = t * np.sqrt(1/n1 + 1/n2)
    print(f"{lab}: if profile sizes are 21% & 31% of N=1440 -> n={n1:.0f},{n2:.0f}; implied |d|={d:.2f} (earlier source paper stated 0.82; manuscript omits d)")
print("\n== Group sizes ==")
print("gender", 738+688+14, "| education", 158+763+519, "| residence", 690+486+264, "| region", 276+302+216+238+188+220)
