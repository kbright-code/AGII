"""Shared definitions for the A-GII analysis code.
Item order, domain membership and pathway tags follow Annexure A of the manuscript.
A = augmentation-oriented item, D = dependence-oriented item (reverse-coded before scoring)."""
import numpy as np, pandas as pd
DOMAINS = ["COG", "ACA", "CRE", "SOC", "PRO"]
DOMAIN_NAMES = dict(COG="Cognitive", ACA="Academic", CRE="Creative", SOC="Social", PRO="Professional")
PATHWAY = {"COG": "AADDA", "ACA": "AADDA", "CRE": "AADDA", "SOC": "AADDA", "PRO": "AADDA"}
ITEMS = {d: [f"{d}{i}" for i in range(1, 6)] for d in DOMAINS}
ALL_ITEMS = [c for d in DOMAINS for c in ITEMS[d]]
A_ITEMS = [f"{d}{i+1}" for d in DOMAINS for i, p in enumerate(PATHWAY[d]) if p == "A"]
D_ITEMS = [f"{d}{i+1}" for d in DOMAINS for i, p in enumerate(PATHWAY[d]) if p == "D"]
assert len(A_ITEMS) == 15 and len(D_ITEMS) == 10
# Entropy weights reported in the manuscript (Table 8) - used only by the reported-values check
REPORTED_WEIGHTS = dict(COG=.263, ACA=.168, CRE=.192, SOC=.139, PRO=.238)

def load(path):
    df = pd.read_csv(path)
    missing = [c for c in ALL_ITEMS if c not in df.columns]
    if missing: raise SystemExit(f"Missing item columns: {missing}")
    bad = df[ALL_ITEMS].apply(lambda s: ~s.between(1, 5)).any(axis=None)
    if bad: raise SystemExit("Item responses must be integers 1-5 (no missing values).")
    return df

def score(df):
    """Reverse-code D items (6 - x) and return item matrix 'X' with all items oriented so that higher = more augmented."""
    X = df[ALL_ITEMS].astype(float).copy()
    for c in D_ITEMS: X[c] = 6 - X[c]
    return X

def domain_scores(X):
    return pd.DataFrame({d: X[ITEMS[d]].mean(axis=1) for d in DOMAINS})
