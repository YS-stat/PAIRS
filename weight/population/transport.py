"""Distribution-shift correction of an unlabelled source (one arm) towards the labelled cohort (same arm).

Base weights: density ratio from cross-fitted classifiers (histogram gradient boosting and logistic regression, folds
by person), two-sided clipping over a grid, tolerance entropy balancing so that every balance-set feature has
|SMD| <= SMD_TOLERANCE, and the candidate with the largest effective sample size among those passing max |SMD| <=
SMD_GATE and a weighted classifier AUC <= TRANSPORT_AUC_GATE.

Balance set: every predictor feature except the surrogate-value summaries, quintile indicators of BIN_FEATURES, and the
overlap-weight feature with its quintile indicators. The surrogate-value summaries carry most of the prediction and are only
added when they stay imbalanced beyond chance after weighting (guard: |z| > GUARD_Z, at most GUARD_MAX features, value
plus quintile indicators); the transport is then recomputed with the enlarged balance set.
A value feature also joins when its weighted |SMD| exceeds GUARD_SMD, so that the guard aims at the validity limit.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (BIN_FEATURES, CLIP_GRID, SURROGATE_VALUE_FEATURES, GUARD_MAX, GUARD_SMD,
                    GUARD_Z, SEED, SMD_GATE, SMD_TOLERANCE,
                    TOLERANCE_MARGIN, TRANSPORT_AUC_GATE)
from features import person_folds


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and w.sum() > 0 else 0.0


def tolerance_tilt(w0, Zs, delta):
    """Entropy balancing with tolerances: the weights closest to w0 (in Kullback-Leibler divergence) whose weighted mean
    of every standardized column of Zs lies within +/- delta of zero."""
    k = Zs.shape[1]
    dv = np.broadcast_to(np.asarray(delta, dtype=float), (k,))

    def dual(x):
        v = Zs @ (x[:k] - x[k:])
        mx = v.max()
        e = w0 * np.exp(v - mx)
        sm = e.sum()
        g = (e @ Zs) / sm
        return np.log(sm) + mx + dv @ (x[:k] + x[k:]), np.concatenate([g + dv, dv - g])
    r = minimize(dual, np.zeros(2 * k), jac=True, method='L-BFGS-B', bounds=[(0, None)] * (2 * k),
                 options=dict(maxiter=10000, ftol=1e-14, gtol=1e-10))
    v = Zs @ (r.x[:k] - r.x[k:])
    e = w0 * np.exp(v - v.max())
    return e / e.mean()


def weighted_auc(XL, XP, w, person_l, person_p, seed):
    """Cross-fitted AUC of a gradient-boosting classifier separating labelled rows from weighted pool rows (0.5 = no
    remaining difference)."""
    nL = len(XL)
    X = np.vstack([XL, XP])
    y = np.r_[np.ones(nL, int), np.zeros(len(XP), int)]
    sw = np.r_[np.ones(nL), w * nL / w.sum()]
    fold = person_folds(np.r_[person_l, person_p], seed=seed)
    p = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingClassifier(learning_rate=.05, max_iter=260, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=3.0, random_state=seed + k)
        p[te] = m.fit(X[tr], y[tr], sample_weight=sw[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p, sample_weight=sw))


def transport_weights(BL, BP, person_l, person_p, seed):
    """Base transport of pool rows BP towards labelled rows BL on the balance set. Returns the chosen candidate
    (weights w, classifier, clip, maxsmd, ess, auc), whether any candidate passed the SMD gate, the usable columns, and
    the labelled column means and SDs used for standardization."""
    nL, nP = len(BL), len(BP)
    mu, sd = BL.mean(0), BL.std(0)
    ok = sd > 1e-8
    B = np.vstack([BL, BP])
    y = np.r_[np.ones(nL, int), np.zeros(nP, int)]
    fold = person_folds(np.r_[person_l, person_p], seed=seed)
    Zs = (BP[:, ok] - mu[ok]) / sd[ok]
    lo, hi = Zs.min(0), Zs.max(0)
    floor = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    tol = np.maximum(SMD_TOLERANCE, floor + TOLERANCE_MARGIN)
    candidates = []
    for name in ('histgb', 'logistic'):
        p = np.zeros(len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            m = (HistGradientBoostingClassifier(learning_rate=.05, max_iter=260, max_leaf_nodes=15, min_samples_leaf=40,
                                                l2_regularization=3.0, random_state=seed + k) if name == 'histgb'
                 else make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=4000)))
            p[te] = m.fit(B[tr], y[tr]).predict_proba(B[te])[:, 1]
        q = np.clip(p[nL:], .005, .995)
        r = q / (1 - q) * (nP / nL)
        for a_, b_ in CLIP_GRID:
            w = np.clip(r, np.quantile(r, a_), np.quantile(r, b_))
            w = w / w.mean()
            d = np.abs(w @ Zs / w.sum())
            if (d > tol).any():
                w = tolerance_tilt(w, Zs, tol)
                d = np.abs(w @ Zs / w.sum())
            candidates.append(dict(model=name, clip='%g-%g' % (a_, b_), w=w, maxsmd=float(d.max()), ess=ess(w)))
    good = sorted([c for c in candidates if c['maxsmd'] <= SMD_GATE], key=lambda c: -c['ess'])
    checked = []
    for c in good[:4]:
        c['auc'] = weighted_auc(BL, BP, c['w'], person_l, person_p, seed + 101)
        checked.append(c)
        if c['auc'] <= TRANSPORT_AUC_GATE:
            break
    passing = [c for c in checked if c['auc'] <= TRANSPORT_AUC_GATE]
    best = (passing[0] if passing else min(checked, key=lambda c: c['auc'])) if checked else \
        min(candidates, key=lambda c: c['maxsmd'])
    return best, bool(good), ok, mu, sd


def quintile_bins(xl, xp, k=5):
    """Quintile indicators (bins 2..k) from the labelled quantiles."""
    qs = np.unique(np.quantile(xl, np.linspace(0, 1, k + 1)[1:-1]))
    if len(qs) == 0:
        return np.zeros((len(xl), 0)), np.zeros((len(xp), 0))
    bl, bp = np.digitize(xl, qs), np.digitize(xp, qs)
    return (np.column_stack([bl == j for j in range(1, len(qs) + 1)]).astype(float),
            np.column_stack([bp == j for j in range(1, len(qs) + 1)]).astype(float))


def balance_set(names, XL, XP, ow_l, ow_p, extra=()):
    """Balance-set columns for labelled rows XL and pool rows XP; extra = indices of surrogate-value features added by the
    guard (value plus quintile indicators)."""
    base = [i for i, n in enumerate(names) if n not in SURROGATE_VALUE_FEATURES]
    BL, BP = [XL[:, base], ow_l[:, None]], [XP[:, base], ow_p[:, None]]
    for name in BIN_FEATURES:
        if name in names:
            j = names.index(name)
            bl, bp = quintile_bins(XL[:, j], XP[:, j])
            BL.append(bl)
            BP.append(bp)
    bl, bp = quintile_bins(ow_l, ow_p)
    BL.append(bl)
    BP.append(bp)
    BL, BP = np.hstack(BL).astype(float), np.hstack(BP).astype(float)
    for j in extra:
        bl, bp = quintile_bins(XL[:, j], XP[:, j])
        BL, BP = np.hstack([BL, XL[:, [j]], bl]), np.hstack([BP, XP[:, [j]], bp])
    return BL, BP


def surrogate_value_imbalance(XL, XP, w, value_idx):
    """Weighted SMD of the surrogate-value features and its z statistic (SMD / sqrt(1/ESS + 1/n_labelled))."""
    sd = XL[:, value_idx].std(0)
    live = sd > 1e-8
    smd = np.zeros(len(value_idx))
    smd[live] = (w @ XP[:, value_idx][:, live] / w.sum() - XL[:, value_idx][:, live].mean(0)) / sd[live]
    return smd, smd / np.sqrt(1 / ess(w) + 1 / len(XL))


def guarded_transport(names, XL, XP, ow_l, ow_p, person_l, person_p, seed):
    """Base transport, then the surrogate-value guard. Returns the balance set actually used (BL, BP), the transport result
    and the names of the guarded surrogate-value features."""
    value_idx = np.array([i for i, n in enumerate(names) if n in SURROGATE_VALUE_FEATURES])
    BL, BP = balance_set(names, XL, XP, ow_l, ow_p)
    result = transport_weights(BL, BP, person_l, person_p, seed)
    smd, z = surrogate_value_imbalance(XL, XP, result[0]['w'], value_idx)
    flag = (np.abs(z) > GUARD_Z) | (np.abs(smd) > GUARD_SMD)
    added = [int(value_idx[j]) for j in np.argsort(-np.abs(z)) if flag[j]][:GUARD_MAX]
    if added:
        BL, BP = balance_set(names, XL, XP, ow_l, ow_p, extra=added)
        result = transport_weights(BL, BP, person_l, person_p, seed)
    return BL, BP, result, [names[j] for j in added]


def transport_seed(arm, source):
    return SEED + 11 * arm + 100 * source
