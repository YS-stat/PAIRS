"""Step 4: cross-fitted predictions of the influence contributions of the labelled noPP estimate.

  ~/eval_env/bin/python predict.py lightgbm
  ~/tab_env/bin/python predict.py tabicl

Per comparison and arm, five person folds: the model is trained on the labelled rows of the other folds and predicts
the held-out labelled rows (out of fold); pool rows of the arm get the mean prediction of the five fold models.
Predictions are clipped to the 0.25 / 99.75 % quantiles of the training targets.
  lightgbm: the number of trees is chosen by an inner person-grouped 5-fold CV (early stopping), then refitted.
  tabicl:   TabICL regressor (8 estimators) on the target standardized with the training rows' mean and SD.
Outputs: WORK_DIR/predictions_<model>_<comparison>.npz, results/predictor_r2_<model>.csv.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from config import COMPARISONS, N_FOLDS, RESULTS_DIR, SEED, WORK_DIR

PREDICT_CHUNK = 4000          # pool rows per TabICL prediction call


def lightgbm_fold_model(X, y, person, seed):
    import lightgbm as lgb
    params = dict(objective='regression', learning_rate=0.03, num_leaves=31, bagging_fraction=0.8, bagging_freq=1,
                  feature_fraction=0.8, seed=seed, verbose=-1)
    persons = np.unique(person)
    group = dict(zip(persons[np.random.default_rng(seed).permutation(len(persons))], np.arange(len(persons)) % 5))
    g = np.array([group[p] for p in person])
    inner = [(np.flatnonzero(g != j), np.flatnonzero(g == j)) for j in range(5)]
    cv = lgb.cv(params, lgb.Dataset(X, y), num_boost_round=3000, folds=inner,
                callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = len(cv[[c for c in cv if c.endswith('-mean')][0]])
    model = lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)
    return model.predict


def tabicl_fold_model(X, y, person, seed):
    import torch
    from tabicl import TabICLRegressor
    np.random.seed(seed)
    torch.manual_seed(seed)
    (WORK_DIR / 'tabicl_offload').mkdir(exist_ok=True)
    mu, sd = y.mean(), y.std()
    model = TabICLRegressor(n_estimators=8, device='cuda', random_state=seed, allow_auto_download=True,
                            use_amp='auto', use_fa3='auto', offload_mode='auto' if X.shape[1] <= 400 else 'disk',
                            disk_offload_dir=str(WORK_DIR / 'tabicl_offload'), n_jobs=4, verbose=False)
    model.fit(X, ((y - mu) / sd).astype(np.float32))

    def predict(Xq):
        return np.asarray(model.predict(Xq), dtype=float).reshape(-1) * sd + mu
    return predict


def release_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def predict_comparison(comparison, model_name):
    t0 = time.time()
    d = np.load(WORK_DIR / ('analysis_%s.npz' % comparison), allow_pickle=True)
    Z, y, fold, A, person = d['Z'], d['influence'].astype(float), d['fold'].astype(int), d['A'].astype(int), \
        d['person_id']
    Z_pool, A_pool = d['Z_pool'], d['A_pool'].astype(int)
    fit = {'lightgbm': lightgbm_fold_model, 'tabicl': tabicl_fold_model}[model_name]
    oof = np.full(len(y), np.nan)
    pool_by_fold = np.full((N_FOLDS, len(Z_pool)), np.nan)
    for k in range(N_FOLDS):
        for a in (0, 1):
            train = np.flatnonzero((fold != k) & (A == a))
            test = np.flatnonzero((fold == k) & (A == a))
            seed = SEED + 10 * k + a
            lo, hi = np.quantile(y[train], [0.0025, 0.9975])
            predict = fit(Z[train], y[train], person[train], seed)
            oof[test] = np.clip(predict(Z[test]), lo, hi)
            pool = np.flatnonzero(A_pool == a)
            pool_by_fold[k, pool] = np.clip(np.concatenate([predict(Z_pool[pool[s:s + PREDICT_CHUNK]])
                                                            for s in range(0, len(pool), PREDICT_CHUNK)]), lo, hi)
            del predict
            release_gpu()
        print(comparison, model_name, 'fold', k, round(time.time() - t0), 's', flush=True)
    assert np.isfinite(oof).all() and np.isfinite(pool_by_fold).all()
    np.savez_compressed(WORK_DIR / ('predictions_%s_%s.npz' % (model_name, comparison)), oof=oof,
                        pool=pool_by_fold.mean(0), pool_by_fold=pool_by_fold)
    r2 = float(r2_score(y, oof))
    print('R2', json.dumps(dict(comparison=comparison, model=model_name, r2=round(r2, 4),
                                seconds=round(time.time() - t0))), flush=True)
    return dict(comparison=comparison, model=model_name, oof_r2=r2, **package_versions(model_name))


def package_versions(model_name):
    import platform
    if model_name == 'lightgbm':
        import lightgbm
        return dict(python=platform.python_version(), lightgbm=lightgbm.__version__)
    import tabicl
    import torch
    return dict(python=platform.python_version(), tabicl=getattr(tabicl, '__version__', 'unknown'),
                torch=torch.__version__)


if __name__ == '__main__':
    name = sys.argv[1]
    assert name in ('lightgbm', 'tabicl'), name
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([predict_comparison(c, name) for c in COMPARISONS]).to_csv(
        RESULTS_DIR / ('predictor_r2_%s.csv' % name), index=False)
