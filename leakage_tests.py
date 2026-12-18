# -*- coding: utf-8 -*-
"""A diagnostic battery for data leakage and circularity in tabular ML pipelines.

Six executable tests (T1-T6), each with an explicit decision rule, exercised on
five synthetic scenarios: one clean control and four deliberately corrupted.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("LEAKAGE_OUT", ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score

SEED = 20261206
rng = np.random.default_rng(SEED)
J = 8
NAMES = [f"x{j+1}" for j in range(J)]

def base_cohort(n=1000, noise=1.0, seed=SEED):
    r = np.random.default_rng(seed)
    X = pd.DataFrame(r.normal(0, 1, (n, J)), columns=NAMES)
    beta = np.array([0.9, -0.7, 0.5, 0.0, 0.0, 0.0, 0.3, 0.0])
    lin = X.to_numpy() @ beta
    p = 1/(1+np.exp(-(lin + r.normal(0, noise, n) - 0.8)))
    y = (r.uniform(size=n) < p).astype(int)
    return X, pd.Series(y, name="y")

# --------- scenarios ---------
def S_clean():
    return (*base_cohort(), None, "S1 — toza ma'lumot (nazorat)")

def S_circular():
    """S2: the target is derived deterministically from two features -- circularity."""
    X, _ = base_cohort()
    score = X["x1"]/np.maximum(np.abs(X["x2"]) + 0.5, 1e-6)
    y = (score > np.median(score)).astype(int)
    return X, pd.Series(y, name="y"), None, "S2 — sirkulyar nishon"

def S_prep_leak():
    """S3: feature selection performed on the whole dataset, outside the CV loop."""
    X, y = base_cohort(n=300)
    r = np.random.default_rng(SEED+1)
    Xn = pd.concat([X, pd.DataFrame(r.normal(0,1,(len(X),300)),
                    columns=[f"n{i}" for i in range(300)])], axis=1)
    return Xn, y, "prep", "S3 — CV dan tashqarida belgi tanlash"

def S_duplicate():
    """S4: the same subject appears in both the training and the test split."""
    X, y = base_cohort(n=500)
    X2 = pd.concat([X, X + np.random.default_rng(3).normal(0,0.01,X.shape)], ignore_index=True)
    y2 = pd.concat([y, y], ignore_index=True)
    return X2, y2, None, "S4 — takroriy yozuvlar"

def S_temporal():
    """S5: concept drift -- the feature-target relation reverses halfway through.

    A random split mixes the two regimes and hides the drift entirely.
    """
    r = np.random.default_rng(SEED+7)
    n = 1200
    X = pd.DataFrame(r.normal(0, 1, (n, J)), columns=NAMES)
    t = np.arange(n)
    half = n // 2
    b1 = np.array([1.2, -0.8, 0.5, 0, 0, 0, 0.3, 0])     # birinchi davr
    b2 = np.array([-1.2, 0.8, 0.5, 0, 0, 0, 0.3, 0])     # ikkinchi davr: bog'liqlik teskari
    lin = np.where(t < half, X.to_numpy() @ b1, X.to_numpy() @ b2)
    p = 1/(1+np.exp(-(lin + r.normal(0, 0.8, n) - 0.5)))
    y = pd.Series((r.uniform(size=n) < p).astype(int), name="y")
    return X, y, ("time", t), "S5 — konsept siljishi (vaqt bo'yicha)"

# --------- tests ---------
def cv_auc(X, y, model=None, k=5, seed=SEED):
    m = model or make_pipeline(SimpleImputer(), StandardScaler(),
                               LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(k, shuffle=True, random_state=seed)
    return float(np.mean(cross_val_score(m, X, y, cv=cv, scoring="roc_auc")))

def T1_reconstruction(X, y):
    """T1: can a shallow tree recover the target almost exactly from the features?"""
    return cv_auc(X, y, DecisionTreeClassifier(max_depth=4, random_state=SEED))

def T2_stump(X, y):
    """T2: how far does one feature split on a single threshold get?"""
    return cv_auc(X, y, DecisionTreeClassifier(max_depth=1, random_state=SEED))

def T3_permutation(X, y, reps=20):
    """T3: with the target permuted, does AUC fall back to 0.5?"""
    out = []
    for i in range(reps):
        ys = pd.Series(np.random.default_rng(SEED+i).permutation(y.to_numpy()))
        out.append(cv_auc(X, ys, seed=SEED+i))
    return float(np.mean(out)), float(np.std(out, ddof=1))

def T4_prep_placement(X, y, k_best=10):
    """T4: preprocessing inside vs outside the CV loop; the gap measures the leak."""
    sel = SelectKBest(f_classif, k=min(k_best, X.shape[1])).fit(X, y)   # NOTO'G'RI
    outside = cv_auc(pd.DataFrame(sel.transform(X)), y)
    inside = cv_auc(X, y, make_pipeline(SimpleImputer(), StandardScaler(),
                   SelectKBest(f_classif, k=min(k_best, X.shape[1])),
                   LogisticRegression(max_iter=3000)))                   # TO'G'RI
    return outside, inside, outside - inside

def T5_duplicates(X):
    """T5: share of duplicate or near-duplicate records."""
    r = X.round(1)
    return float(r.duplicated().mean())

def T6_temporal(X, y, t):
    """T6: difference between a random split and a temporal split."""
    m = lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000))
    itr, ite = train_test_split(np.arange(len(X)), test_size=0.3,
                                random_state=SEED, stratify=y)
    a = m().fit(X.iloc[itr], y.iloc[itr])
    rand = roc_auc_score(y.iloc[ite], a.predict_proba(X.iloc[ite])[:,1])
    cut = int(0.7*len(X)); o = np.argsort(t)
    itr2, ite2 = o[:cut], o[cut:]
    b = m().fit(X.iloc[itr2], y.iloc[itr2])
    temp = roc_auc_score(y.iloc[ite2], b.predict_proba(X.iloc[ite2])[:,1])
    return float(rand), float(temp), float(rand - temp)

# ───────── bajarish ─────────
res = {}
for fn in (S_clean, S_circular, S_prep_leak, S_duplicate, S_temporal):
    X, y, extra, label = fn()
    r = {"n": int(len(X)), "belgilar": int(X.shape[1]),
         "musbat_%": round(float(y.mean()*100), 1)}
    r["AUC_asosiy"] = round(cv_auc(X, y), 4)
    r["T1_daraxt_d4"] = round(T1_reconstruction(X, y), 4)
    r["T2_stump_d1"] = round(T2_stump(X, y), 4)
    m, s = T3_permutation(X, y); r["T3_permutatsiya"] = round(m, 4); r["T3_sd"] = round(s, 4)
    if extra == "prep":
        o, i, d = T4_prep_placement(X, y)
        r["T4_tashqarida"] = round(o, 4); r["T4_ichida"] = round(i, 4); r["T4_farq"] = round(d, 4)
    r["T5_takror_%"] = round(T5_duplicates(X)*100, 1)
    if isinstance(extra, tuple) and extra[0] == "time":
        a, b, d = T6_temporal(X, y, extra[1])
        r["T6_tasodifiy"] = round(a, 4); r["T6_vaqt"] = round(b, 4); r["T6_farq"] = round(d, 4)
    res[label] = r
    print(f"\n{label}")
    for k, v in r.items(): print(f"   {k:18s} {v}")

json.dump(res, open(OUT_DIR / "results.json", "w"), indent=1, ensure_ascii=False)
print(f"\nwritten: {OUT_DIR / 'results.json'}")
