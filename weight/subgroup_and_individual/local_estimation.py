"""Shared functions of the subgroup and risk-localized analyses.

- population run outputs: labelled rows, the unlabelled pool and the cohort tables of weight/population;
- fit_design: the cohort code's X assembly and propensity-score fit refitted on any subset of the labelled cohort, with
  its balance assertions captured as the design gate;
- weighted_effect / contrast / weighted_log_rr: overlap- or kernel-weighted difference (target minus comparator) in the probability of reaching the weight-loss
  target by the horizon, influence
  contributions, person-aligned contrasts and the local risk ratio (estimation_core.km / summary / km_arm);
- localization coordinates: the outcome-free PCA / t-SNE sensitivity coordinates (the main coordinate, baseline
  BMI, is in bmi.py); inverse-probability-of-censoring weights of the coordinate diagnostics;
- localized_controls / transport records: the population predictions rescaled to a kernel-localized estimand, and the
  transports kept between steps.
"""
import ast
import contextlib
import io
import math
import pickle
import random

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.manifold import TSNE
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from protocol import (GATE_MAX_SMD, GATE_MIN_ESSFR, PCA_COMPONENTS, POPULATION_DIR, TSNE as TSNE_PARAMS, WORK_DIR,
                      pair_of)

import estimation_core as NC  # noqa: E402  (weight/population, on the path through protocol)
from config import FRAME_NAMES, HORIZON_DAYS, POOL_SOURCES, WORK_DIR as POPULATION_WORK  # noqa: E402
from features import assembly_state, comparison_assembly_source  # noqa: E402
from transport import balance_set  # noqa: E402

NO_SUPPORT = 'No arm risk-set support at horizon'      # estimation_core.km's message when an arm has no risk set


def cohort_constants(names=('X_ASSEMBLY_SOURCE', 'PS_FIT_SOURCE', 'PS_CLIP', 'RANDOM_STATE')):
    """Literal constants of the cohort code (weight/population/cohort.py), read without executing it."""
    found = {}
    for node in ast.walk(ast.parse((POPULATION_DIR / 'cohort.py').read_text())):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            assert node.targets[0].id not in found, ('assigned more than once', node.targets[0].id)
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(found) == set(names), sorted(set(names) - set(found))
    return found


COHORT = cohort_constants()


def population_inputs(comparison):
    """Row-level outputs of weight/population for one comparison. Labelled rows and pool rows in the order of
    analysis_<comparison>.npz; pool episode ids rebuilt from the source-1 and CDR v9 files."""
    L = dict(np.load(POPULATION_WORK / ('labelled_%s.npz' % comparison)))
    D = dict(np.load(POPULATION_WORK / ('analysis_%s.npz' % comparison)))
    S1 = np.load(POPULATION_WORK / ('cohort_unlabelled_%s.npz' % pair_of(comparison)))
    U = np.load(POPULATION_WORK / ('unlabelled_%s.npz' % pair_of(comparison)))
    v9 = np.isin(U['source'], POOL_SOURCES)
    assert (L['person_id'] == D['person_id']).all() and (L['A'] == D['A']).all()
    assert (np.r_[S1['person_id'], U['person_id'][v9]] == D['person_pool']).all()
    assert (np.r_[S1['A'], U['A'][v9]] == D['A_pool']).all()
    D['episode_pool'] = np.r_[S1['episode_id'], U['episode_id'][v9]]
    D['X_pool'] = np.vstack([S1['X_ps'], U['X_ps'][v9]])
    return L, D


def cohort_table(run):
    """Cohort table (raw baseline columns) of the labelled or unlabelled run of weight/population."""
    return pd.read_parquet(POPULATION_WORK / ('cohort_%s' % run) / 'baseline_X.parquet')


def base_namespace():
    """What the cohort code's X assembly and propensity-score sources need besides their inputs."""
    return dict(np=np, pd=pd, math=math, random=random, StandardScaler=StandardScaler,
                LogisticRegressionCV=LogisticRegressionCV,
                StratifiedKFold=StratifiedKFold, brier_score_loss=brier_score_loss, log_loss=log_loss,
                roc_auc_score=roc_auc_score, PS_CLIP=COHORT['PS_CLIP'], RANDOM_STATE=COHORT['RANDOM_STATE'],
                display=lambda *a, **k: None)


def fit_design(d, comparison):
    """The cohort code's X assembly and propensity-score fit (with the cohort code's penalty: the smallest C whose
    overlap weights pass the balance gate) on the rows d of one comparison. The fit's balance assertions are captured:
    they are the design gate a level may fail; numerical validity is re-checked and never swallowed. Returns the
    namespace, the gate, the assembly state, the design matrix and the propensity model (to apply the level's fit to
    unlabelled rows). Nullable integer columns with missing values
    are cast to float first (inside a level their median imputation can be fractional)."""
    ns = base_namespace()
    d = d.copy()
    for c in [c for c in d.columns if str(d[c].dtype) in ('Int8', 'Int16', 'Int32', 'Int64') and d[c].isna().any()]:
        d[c] = d[c].astype('float64')         # a 0/1 flag with missing values can have median 0.5 in a level
    ns['primary_outcome_df'] = d
    for f in FRAME_NAMES:
        ns[f] = d[['episode_id']].copy()
    assert_error = None
    with contextlib.redirect_stdout(io.StringIO()):
        exec(comparison_assembly_source(COHORT['X_ASSEMBLY_SOURCE'], comparison), ns)
        order = ns['analysis_df'].episode_id.to_numpy().copy()
        X = np.asarray(ns['X_ps'], dtype=np.float32).copy()
        state = assembly_state(ns)
        try:
            exec(COHORT['PS_FIT_SOURCE'], ns)
        except AssertionError as e:
            assert_error = str(e) or 'unnamed assertion'
    for need in ('analysis_df', 'ow_smd_df', 'ess_df', 'ps_model'):
        if need not in ns:
            raise RuntimeError('propensity fit produced no %s (assertion: %s)' % (need, assert_error))
    ns['analysis_df'] = ns['analysis_df'].reset_index(drop=True)
    assert (ns['analysis_df'].episode_id.to_numpy() == order).all()
    ps = ns['analysis_df'].propensity_score.to_numpy(float)
    ow = ns['analysis_df'].overlap_weight.to_numpy(float)
    if not (np.isfinite(ps).all() and np.isfinite(ow).all() and (ow > 0).all()):
        raise RuntimeError('invalid propensity score or overlap weight (assertion: %s)' % assert_error)
    max_smd = float(ns['ow_smd_df'].smd.abs().max())
    ess_fr = float(ns['ess_df'].ESS_fraction.min())
    passed = bool(max_smd < GATE_MAX_SMD and ess_fr >= GATE_MIN_ESSFR)
    if assert_error is not None and passed:
        raise RuntimeError('propensity assertion fired but the balance/ESS gate does not explain it: %s' % assert_error)
    m = ns['ps_model']
    model = dict(coef=[float(x) for x in m.coef_[0]], intercept=float(m.intercept_[0]),
                 clip=[float(x) for x in COHORT['PS_CLIP']], selected_C=float(m.C_[0]))
    gate = dict(selected_C=model['selected_C'], n_features=int(X.shape[1]), max_abs_SMD=max_smd,
                ESS_fraction_min=ess_fr, gate_passed=passed, parent_assert_error=assert_error)
    t = ns['ow_smd_df']
    a = t.smd.abs()
    if a.notna().sum():
        i = a.idxmax()
        lab = [c for c in t.columns if c != 'smd' and t[c].dtype == object]
        gate.update(worst_covariate=str(t.loc[i, lab[0]]) if lab else str(i),
                    n_covariates_smd_ge_gate=int((a >= GATE_MAX_SMD).sum()))
    return ns, gate, state, X, model


def risk_set(t, A, w, H):
    out = {}
    for arm in (0, 1):
        m = (A == arm) & (t >= H)
        wr = w[m]
        s, q = float(wr.sum()), float(wr @ wr)
        out['rs_n_A%d' % arm] = int(m.sum())
        out['rs_ess_A%d' % arm] = (s * s / q) if q > 0 else 0.0
    return out


def weighted_effect(time_days, event, A, person, w, H=HORIZON_DAYS):
    """Overlap- or kernel-weighted product-limit difference (target minus comparator) in the probability of reaching
    the weight-loss target by the horizon, with its person-cluster SE (estimation_core km and summary). Returns the
    summary row and the fit (influence contributions, persons, effect), or None when an arm has no risk set at the
    horizon."""
    t, e, A, w = np.asarray(time_days, float), np.asarray(event, int), np.asarray(A, int), np.asarray(w, float)
    base = dict(n_A1=int((A == 1).sum()), n_A0=int((A == 0).sum()), events_A1=int(e[A == 1].sum()),
                events_A0=int(e[A == 0].sum()), ess_A1=float(NC.ess(w[A == 1])), ess_A0=float(NC.ess(w[A == 0])),
                **risk_set(t, A, w, H))
    try:
        theta, infl, r0, r1 = NC.km(t, e, A, w, H)
        theta, infl = -theta, -np.asarray(infl, float)       # target minus comparator: reaching the target
    except ValueError as err:
        if str(err) != NO_SUPPORT:
            raise
        base.update(status='NOT_ESTIMABLE_FOLLOWUP_SUPPORT')
        return base, None
    s = NC.summary(theta, infl, person)
    base.update(status='OK', control_risk=float(r0), treatment_risk=float(r1), effect_pp=100 * s['effect'],
                se_pp=100 * s['se'], lo_pp=100 * s['lo'], hi_pp=100 * s['hi'], p=s['p'])
    return base, dict(infl=np.asarray(infl, float), person=np.asarray(person), theta=float(s['effect']),
                      se=float(s['se']))


def contrast(des_infl, des_person, des_theta, ref_infl, ref_person, ref_theta):
    """designated - reference. The influence contributions are stacked with opposite signs and clustered on the
    concatenated person ids, so a person in both levels contributes the difference of their two person sums."""
    d = np.concatenate([des_infl, -np.asarray(ref_infl)])
    p = np.concatenate([des_person, ref_person])
    s = NC.summary(des_theta - ref_theta, d, p)
    return dict(interaction_pp=100 * s['effect'], se_pp=100 * s['se'], lo_pp=100 * s['lo'], hi_pp=100 * s['hi'],
                p=s['p'])


def weighted_log_rr(time_days, event, A, person, w, H=HORIZON_DAYS):
    """Local risk ratio r1/r0 at the horizon with a person-cluster SE from the two arm influence curves
    (estimation_core.km_arm): eta = log(r1/r0), d_eta = d1/r1 - d0/r0. A risk ratio at a fixed horizon, not a hazard
    ratio."""
    t, e, A, w = np.asarray(time_days, float), np.asarray(event, int), np.asarray(A, int), np.asarray(w, float)
    for k in (0, 1):
        if np.sum(w[(A == k) & (t >= H)]) <= 1e-10:
            return dict(rr_status='NOT_ESTIMABLE_FOLLOWUP_SUPPORT')
    r0, d0 = NC.km_arm(t, e, w, 0, H, A)
    r1, d1 = NC.km_arm(t, e, w, 1, H, A)
    if not (r0 > 0 and r1 > 0):
        return dict(rr_status='RR_UNDEFINED_ZERO_ARM_RISK')
    eta = float(np.log(r1 / r0))
    se = float(NC.cluster_se(d1 / r1 - d0 / r0, person))
    return dict(rr_status='OK', local_RR=float(np.exp(eta)), local_RR_lo=float(np.exp(eta - 1.96 * se)),
                local_RR_hi=float(np.exp(eta + 1.96 * se)),
                log_RR_p=float(2 * norm.sf(abs(eta / se))) if se > 0 else None)


def coordinate_core():
    """estimation_core with the corrected censoring denominator, for the inverse-probability-of-censoring weights of the
    coordinate diagnostics: at-risk rows use the left limit G(tau-), as the event rows already do (the archived
    denominator gives every event-free row the ceiling weight because the whole risk set is censored at the horizon).
    Exactly one line differs."""
    src = (POPULATION_DIR / 'estimation_core.py').read_text()
    old, new = 'at_g(np.full(len(time),tau))', 'at_g(np.full(len(time),tau),True)'
    assert src.count(old) == 1, 'the at-risk censoring denominator call is not unique'
    ns = {'__name__': 'estimation_core_coordinate'}
    exec(compile(src.replace(old, new), 'estimation_core_coordinate', 'exec'), ns)
    return ns


def latent_coordinates(X, X_pool):
    """Outcome-free sensitivity coordinates: the first principal component of the standardized design matrix (fitted on
    the labelled rows), and a one-dimensional t-SNE embedding of its first PCA_COMPONENTS principal components (labelled
    and unlabelled rows embedded together). Returns {name: (labelled, unlabelled)} and PC1's share of the variance."""
    scaler = StandardScaler().fit(X)
    Xs, Xp = scaler.transform(X), scaler.transform(X_pool)
    pca = PCA(n_components=min(PCA_COMPONENTS, Xs.shape[1]), random_state=TSNE_PARAMS['random_state']).fit(Xs)
    P, Pp = pca.transform(Xs), pca.transform(Xp)
    emb = TSNE(**TSNE_PARAMS).fit_transform(np.vstack([P, Pp]))[:, 0]
    return (dict(pca1=(P[:, 0], Pp[:, 0]), tsne1=(emb[:len(X)], emb[len(X):])),
            float(pca.explained_variance_ratio_[0]))


def localized_controls(psi, w, v, A, W, V):
    """Population predictions psi (rows x predictors) of the influence contributions rescaled to a localized estimand
    with weights v (population weights w): psi * (v / w) * (W_a / V_a) for a row of arm a, where W_a and V_a are the
    labelled arm totals of w and v. Any fixed function of the features is a valid control; the rescaling matches the
    scale of the localized influence contributions."""
    scale = np.where(np.asarray(A) == 1, W[1] / V[1], W[0] / V[0])
    return np.asarray(psi, float) * (np.asarray(v, float) / np.asarray(w, float) * scale)[:, None]


def transport_record(result):
    """What is kept of a guarded transport: the weights, the chosen candidate and the guarded features."""
    _, _, (best, passed, _, _, _), guarded = result
    return dict(w=np.asarray(best['w'], float), model=best['model'], clip=best['clip'], maxsmd=float(best['maxsmd']),
                ess=float(best['ess']), passed=bool(passed), guarded=list(guarded))


def rebuild_transport(names, XL, XP, ow_l, ow_p, record):
    """The guarded transport tuple of transport.guarded_transport, rebuilt from its record (the balance set is
    recomputed exactly as transport.transport_weights does)."""
    BL, BP = balance_set(names, XL, XP, ow_l, ow_p, extra=[names.index(g) for g in record['guarded']])
    mu, sd = BL.mean(0), BL.std(0)
    best = dict(w=record['w'], model=record['model'], clip=record['clip'], maxsmd=record['maxsmd'], ess=record['ess'])
    return BL, BP, (best, record['passed'], sd > 1e-8, mu, sd), list(record['guarded'])


def save(obj, name):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORK_DIR / name, 'wb') as f:
        pickle.dump(obj, f, protocol=4)


def load(name):
    with open(WORK_DIR / name, 'rb') as f:
        return pickle.load(f)


def level_key(modifier, level):
    return '%s=%s' % (modifier, level)
