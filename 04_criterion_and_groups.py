"""Criterion / known-groups tests. Usage: python 04_criterion_and_groups.py outputs/scored_data.csv data/<raw>.csv
Criterion column names are PLACEHOLDERS (INDEP, ANX, SKILL, DISPL): rename to your real columns at the top.
Reports Welch t, Cohen's d, 95% CI, n per group - the manuscript's reported d was dropped because it was inconsistent with t."""
import sys, numpy as np, pandas as pd
from scipy import stats
from agii_common import *
sc = pd.read_csv(sys.argv[1]); raw = pd.read_csv(sys.argv[2]); d = sc.merge(raw.drop(columns=[c for c in DOMAINS if c in raw]), on="ID")
CRIT = dict(anxiety="ANX", skill="SKILL", displacement="DISPL", independence="INDEP")
def welch(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False); na, nb = len(a), len(b); sp = np.sqrt(((na-1)*a.var(ddof=1) + (nb-1)*b.var(ddof=1)) / (na+nb-2))
    dd = (a.mean() - b.mean()) / sp; se = np.sqrt((na+nb)/(na*nb) + dd**2/(2*(na+nb))); return dict(n1=na, n2=nb, m1=a.mean(), m2=b.mean(), t=t, p=p, d=dd, d_lo=dd-1.96*se, d_hi=dd+1.96*se)
rows = []
for name, col in CRIT.items():
    if col not in d: continue
    for a, b in [(3, 1), (4, 1), (4, 2)]:                 # Dependent vs Augmented, Resistant vs Augmented, Resistant vs Adaptive (profile numbers = ranked by mean level; check your labels!)
        if (d.PROFILE == a).any() and (d.PROFILE == b).any(): rows.append(dict(criterion=name, contrast=f"P{a} vs P{b}", **welch(d.loc[d.PROFILE == a, col], d.loc[d.PROFILE == b, col])))
    g = [d.loc[d.PROFILE == k, col] for k in sorted(d.PROFILE.unique())]; F, p = stats.f_oneway(*g)
    rows.append(dict(criterion=name, contrast="one-way ANOVA across profiles", t=F, p=p))
if "SKILL" in d: r, p = stats.pearsonr(d.PRO, d.SKILL); rows.append(dict(criterion="PRO score x SKILL", contrast="Pearson r", t=r, p=p))
if "DISPL" in d: r, p = stats.pearsonr(d.PRO, d.DISPL); rows.append(dict(criterion="PRO score x DISPL", contrast="Pearson r (note: sign/definition depends on your D-item coding)", t=r, p=p))
res = pd.DataFrame(rows); res.round(4).to_csv("outputs/criterion_tests.csv", index=False); print(res.round(3).to_string(index=False))
print("\nCAUTION: if the criterion items overlap with items 23-24 (professional dependence), correlations are partly tautological - exclude the overlapping items.")
