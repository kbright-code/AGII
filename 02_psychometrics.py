"""EFA / reliability / CFA / validity for the A-GII.  Usage: python 02_psychometrics.py data/<file>.csv [seed]
Random split into EFA and CFA halves (as in the manuscript); halves are NOT independent samples.
Outputs -> outputs/psychometrics_*.csv + psychometrics_summary.txt"""
import sys, numpy as np, pandas as pd, warnings
from scipy import stats
from agii_common import *
warnings.filterwarnings("ignore")
from factor_analyzer import FactorAnalyzer, calculate_kmo, calculate_bartlett_sphericity
# compatibility shim: factor_analyzer 0.5 calls check_array(force_all_finite=...), renamed in newer scikit-learn
import sklearn.utils.validation as _v, functools
_orig = _v.check_array
@functools.wraps(_orig)
def _ca(*a, **k):
    if "force_all_finite" in k: k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig(*a, **k)
import factor_analyzer.factor_analyzer as _fa; _fa.check_array = _ca
import semopy
path = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
df = load(path); X = score(df)
rng = np.random.default_rng(seed); idx = rng.permutation(len(X)); h = len(X) // 2
efa, cfa = X.iloc[idx[:h]], X.iloc[idx[h:2*h]]
out = open("outputs/psychometrics_summary.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")

# ---------- EFA ----------
P(f"EFA n={len(efa)}, CFA n={len(cfa)}")
chi, p = calculate_bartlett_sphericity(efa); kmo_i, kmo = calculate_kmo(efa)
P(f"KMO={kmo:.3f}; Bartlett chi2={chi:.1f}, p={p:.3g}")
R = np.corrcoef(efa.values.T); ev = np.sort(np.linalg.eigvalsh(R))[::-1]
sim = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(np.random.default_rng(i).normal(size=efa.shape).T)))[::-1] for i in range(500)])
pa = np.percentile(sim, 95, axis=0)                      # 95th percentile parallel analysis
n_pa = int((ev > pa).sum()); P("Eigenvalues (first 8):", ev[:8].round(2)); P("Parallel analysis (95th pct) suggests factors =", n_pa, "| Kaiser (>1) =", int((ev > 1).sum()))
pd.DataFrame({"eigenvalue": ev, "pa95": pa}).to_csv("outputs/efa_eigenvalues.csv", index_label="factor")
# NOTE: factor_analyzer has no true principal-axis option; 'minres' is the closest equivalent (state this in Methods if you use it).
fa = FactorAnalyzer(n_factors=5, method="minres", rotation="oblimin").fit(efa)
L = pd.DataFrame(fa.loadings_, index=ALL_ITEMS, columns=[f"F{i+1}" for i in range(5)])
L["primary"] = L.abs().idxmax(axis=1); L["max_abs"] = L.drop(columns="primary").abs().max(axis=1)
L["cross_max"] = L.drop(columns=["primary", "max_abs"]).abs().apply(lambda r: np.sort(r.values)[-2], axis=1)
L["h2"] = fa.get_communalities(); L.round(3).to_csv("outputs/efa_loadings.csv")
P("Variance explained after extraction (cum.):", round(float(fa.get_factor_variance()[2][-1]) * 100, 1), "%")
P("Items with primary loading < .40 or cross-loading > .30:", list(L.index[(L.max_abs < .40) | (L.cross_max > .30)]))
P("Factor-domain recovery (primary factor per domain):"); P(L.groupby(L.index.str[:3])["primary"].agg(lambda s: dict(s.value_counts())).to_string())

# ---------- Reliability ----------
def alpha(M):
    k = M.shape[1]; return k / (k - 1) * (1 - M.var(ddof=1).sum() / M.sum(axis=1).var(ddof=1))
def omega(M):
    f = FactorAnalyzer(n_factors=1, method="ml", rotation=None).fit(M); l = f.loadings_[:, 0]; u = 1 - l**2
    return l.sum()**2 / (l.sum()**2 + u.sum())
rel = pd.DataFrame({d: dict(alpha=alpha(X[ITEMS[d]]), omega=omega(X[ITEMS[d]])) for d in DOMAINS}).T
rel.loc["Total(25)"] = dict(alpha=alpha(X), omega=np.nan)
rel.round(3).to_csv("outputs/reliability.csv"); P("\nReliability (full sample):\n", rel.round(3).to_string())

# ---------- CFA ----------
def desc(second=False):
    m = "\n".join(f"{d}_L =~ " + " + ".join(ITEMS[d]) for d in DOMAINS)
    if second: m += "\nGII =~ " + " + ".join(f"{d}_L" for d in DOMAINS)
    else:
        m += "\n" + "\n".join(f"{a}_L ~~ {b}_L" for i, a in enumerate(DOMAINS) for b in DOMAINS[i+1:])
    return m
def srmr(model, data):
    S = np.cov(data[model.vars["observed"]].values.T, ddof=1); Sig = model.calc_sigma()[0]
    sd = np.sqrt(np.diag(S)); r = (S - Sig) / np.outer(sd, sd); iu = np.tril_indices_from(r)
    return float(np.sqrt((r[iu]**2).mean()))
def fit(second):
    m = semopy.Model(desc(second)); m.fit(cfa); s = semopy.calc_stats(m).T
    g = lambda k: float(s.loc[k].iloc[0])
    return m, dict(chi2=g("chi2"), df=g("DoF"), chi2_df=g("chi2")/g("DoF"), CFI=g("CFI"), TLI=g("TLI"), RMSEA=g("RMSEA"), SRMR=srmr(m, cfa))
m5, f5 = fit(False); m2, f2 = fit(True)
fits = pd.DataFrame({"five_factor": f5, "second_order": f2}).T
d_chi = f2["chi2"] - f5["chi2"]; d_df = f2["df"] - f5["df"]
fits.round(3).to_csv("outputs/cfa_fit.csv"); P("\nCFA fit:\n", fits.round(3).to_string())
P(f"Delta chi2({d_df:.0f})={d_chi:.1f}, p={stats.chi2.sf(d_chi, d_df):.4g}; dCFI={f5['CFI']-f2['CFI']:.3f}")
est = m5.inspect(std_est=True)
lam = est[(est.op == "~") & (est.rval.str.endswith("_L") == False)] if False else est[(est.op == "~") & (est.lval.isin(ALL_ITEMS))]
lam = lam.assign(dom=lam.lval.str[:3]); lam[["lval", "rval", "Est. Std"]].to_csv("outputs/cfa_std_loadings.csv", index=False)
rows = {}
for d in DOMAINS:
    l = lam[lam.dom == d]["Est. Std"].astype(float).values; th = 1 - l**2
    rows[d] = dict(AVE=(l**2).mean(), CR=l.sum()**2 / (l.sum()**2 + th.sum()), min_loading=l.min())
val = pd.DataFrame(rows).T; val.round(3).to_csv("outputs/validity_ave_cr.csv"); P("\nConvergent validity:\n", val.round(3).to_string())
# Fornell-Larcker + HTMT (from item correlations, CFA half)
C = cfa.corr().abs(); H = pd.DataFrame(index=DOMAINS, columns=DOMAINS, dtype=float)
for a in DOMAINS:
    for b in DOMAINS:
        if a == b: continue
        hetero = C.loc[ITEMS[a], ITEMS[b]].values.mean()
        ma = C.loc[ITEMS[a], ITEMS[a]].values; mb = C.loc[ITEMS[b], ITEMS[b]].values
        mono = np.sqrt(ma[np.triu_indices(5, 1)].mean() * mb[np.triu_indices(5, 1)].mean()); H.loc[a, b] = hetero / mono
H.round(3).to_csv("outputs/htmt.csv"); P("\nHTMT (want < .85):\n", H.round(2).to_string(), "\nmax HTMT =", round(np.nanmax(H.values), 3))
ph = m5.inspect(std_est=True); ph = ph[(ph.op == "~~") & ph.lval.str.endswith("_L") & (ph.lval != ph.rval)]
fl = pd.DataFrame(np.nan, index=DOMAINS, columns=DOMAINS)
for _, r in ph.iterrows(): a, b = r.lval[:3], r.rval[:3]; fl.loc[a, b] = fl.loc[b, a] = float(r["Est. Std"])
for d in DOMAINS: fl.loc[d, d] = np.sqrt(val.loc[d, "AVE"])
fl.round(3).to_csv("outputs/fornell_larcker.csv"); P("\nFornell-Larcker (diag = sqrt AVE):\n", fl.round(2).to_string())
# configural invariance only (separate fits); metric/scalar -> see R/invariance_lavaan.R
P("\nMetric/scalar invariance is NOT computed here (semopy has no multigroup constraints). Use R/invariance_lavaan.R.")
out.close()
