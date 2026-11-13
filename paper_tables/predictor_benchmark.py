"""Predictor benchmark for the prediction-powered estimator (aggregate output).

Out-of-fold R2 of alternative machine-learning models (ridge regression, random forest, ExtraTrees, histogram gradient
boosting, multilayer perceptron, FT-Transformer) and tabular foundation models (TabPFN v2, TabDPT) for the influence
contributions of the population estimate, alone and combined with the two production predictors (LightGBM and TabICL).

Everything except the model follows population/predict.py of each outcome: the same targets and predictor features
(WORK_DIR/analysis_<comparison>.npz), the same five person folds, training per arm on the other folds, predictions
clipped to the 0.25 / 99.75 % quantiles of the training targets, and R2 over all cohort episodes. The LightGBM and
TabICL predictions are read from the production runs (WORK_DIR/predictions_<model>_<comparison>.npz), not refitted.
Combinations: linear stacking of the out-of-fold predictions with an intercept, fitted per arm on four folds and
applied to the fifth (cross-fitted). Weight loss: the >=15% target of the main analysis.

Writes results/predictor_benchmark.csv (R2 and run time only). Out-of-fold predictions of the new models are cached
per comparison in ~/predictor_benchmark_work/ (row level; stays on the Researcher Workbench).
Run from AoU_GLP1_analysis/: ~/tab_env/bin/python -B paper_tables/predictor_benchmark.py [model ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

RESULTS = Path(__file__).resolve().parent / 'results'
CACHE = Path.home() / 'predictor_benchmark_work'
WORK = {o: Path.home() / ('%s_population_work' % o) for o in ('kidney', 'cvd', 'weight')}
KC = ['GLP1_vs_DPP4_SU', 'GLP1_vs_SGLT2', 'SGLT2_vs_DPP4_SU']
COMPARISONS = {'kidney': KC, 'cvd': KC,
               'weight': ['SEMAGLUTIDE_vs_LIRAGLUTIDE_ge15', 'SEMAGLUTIDE_vs_DULAGLUTIDE_ge15',
                          'SEMAGLUTIDE_vs_PHENTERMINE_ge15', 'LIRAGLUTIDE_vs_PHENTERMINE_ge15']}
PRODUCTION = ('lightgbm', 'tabicl')
N_FOLDS = 5
SEED = 20261030
TABPFN_CKPT = Path.home() / '.cache' / 'tabpfn' / 'tabpfn-v2-regressor.ckpt'


def standardized(X, Xq):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    return sc.transform(X), sc.transform(Xq)


def ridge(X, y, Xq, seed):
    from sklearn.linear_model import RidgeCV
    Xs, Xqs = standardized(X, Xq)
    return RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xs, y).predict(Xqs)


def random_forest(X, y, Xq, seed):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.33, n_jobs=-1,
                                 random_state=seed).fit(X, y).predict(Xq)


def extra_trees(X, y, Xq, seed):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.33, n_jobs=-1,
                               random_state=seed).fit(X, y).predict(Xq)


def hist_gradient_boosting(X, y, Xq, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=2000, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=50,
                                         random_state=seed).fit(X, y).predict(Xq)


def mlp(X, y, Xq, seed):
    from sklearn.neural_network import MLPRegressor
    Xs, Xqs = standardized(X, Xq)
    mu, sd = y.mean(), y.std()
    m = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=1e-3, batch_size=256,
                     early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, max_iter=500,
                     random_state=seed).fit(Xs, (y - mu) / sd)
    return m.predict(Xqs) * sd + mu


def tabpfn(X, y, Xq, seed):
    import torch
    from tabpfn import TabPFNRegressor
    mu, sd = y.mean(), y.std()
    m = TabPFNRegressor(n_estimators=8, device='cuda', random_state=seed, model_path=str(TABPFN_CKPT),
                        ignore_pretraining_limits=True)
    m.fit(X.astype(np.float32), ((y - mu) / sd).astype(np.float32))
    out = np.concatenate([np.asarray(m.predict(Xq[s:s + 2000].astype(np.float32)), dtype=float).reshape(-1)
                          for s in range(0, len(Xq), 2000)])
    del m
    torch.cuda.empty_cache()
    return out * sd + mu


def tabdpt(X, y, Xq, seed):
    import torch
    from tabdpt import TabDPTRegressor
    mu, sd = y.mean(), y.std()
    m = TabDPTRegressor(device='cuda', use_flash=False, compile=False, verbose=False)
    m.fit(X.astype(np.float32), ((y - mu) / sd).astype(np.float32))
    out = np.asarray(m.predict(Xq.astype(np.float32), n_ensembles=8, seed=seed), dtype=float).reshape(-1)
    del m
    torch.cuda.empty_cache()
    return out * sd + mu


def ft_transformer(X, y, Xq, seed):
    """FT-Transformer (rtdl default architecture, 2 blocks) trained from scratch: quantile-normal inputs, standardized
    target, AdamW defaults, batch 256, early stopping on a random 10% of the training rows (patience 10, at most 100
    epochs)."""
    import torch
    from rtdl_revisiting_models import FTTransformer
    from sklearn.preprocessing import QuantileTransformer
    torch.manual_seed(seed)
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(1000, len(X)), subsample=10 ** 9,
                             random_state=seed).fit(X)
    Xt = torch.as_tensor(qt.transform(X), dtype=torch.float32, device='cuda')
    Xqt = torch.as_tensor(qt.transform(Xq), dtype=torch.float32, device='cuda')
    mu, sd = y.mean(), y.std()
    yt = torch.as_tensor((y - mu) / sd, dtype=torch.float32, device='cuda')
    perm = np.random.default_rng(seed).permutation(len(X))
    val = torch.as_tensor(perm[:len(X) // 10], device='cuda')
    train = torch.as_tensor(perm[len(X) // 10:], device='cuda')
    model = FTTransformer(n_cont_features=X.shape[1], cat_cardinalities=[], d_out=1,
                          **FTTransformer.get_default_kwargs(n_blocks=2)).cuda()
    opt = model.make_default_optimizer()
    best, best_state, bad = np.inf, None, 0
    for _ in range(100):
        model.train()
        for b in train[torch.randperm(len(train), device='cuda')].split(256):
            loss = torch.nn.functional.mse_loss(model(Xt[b], None).squeeze(-1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(model(Xt[val], None).squeeze(-1), yt[val]).item()
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(Xqt[s:s + 512], None).squeeze(-1) for s in range(0, len(Xqt), 512)])
    out = out.float().cpu().numpy()
    del model, Xt, Xqt
    torch.cuda.empty_cache()
    return out * sd + mu


MODELS = {'ridge': ridge, 'random_forest': random_forest, 'extra_trees': extra_trees,
          'hist_gradient_boosting': hist_gradient_boosting, 'mlp': mlp, 'tabpfn': tabpfn, 'tabdpt': tabdpt,
          'ft_transformer': ft_transformer}


def load(outcome, comparison):
    d = np.load(WORK[outcome] / ('analysis_%s.npz' % comparison), allow_pickle=True)
    return d['Z'].astype(float), d['influence'].astype(float), d['fold'].astype(int), d['A'].astype(int)


def out_of_fold(outcome, comparison, name):
    """Out-of-fold predictions of one model; production models are read, new models fitted once and cached."""
    if name in PRODUCTION:
        return np.load(WORK[outcome] / ('predictions_%s_%s.npz' % (name, comparison)))['oof'], np.nan
    path = CACHE / ('oof_%s_%s_%s.npz' % (name, outcome, comparison))
    if path.exists():
        f = np.load(path)
        return f['oof'], float(f['seconds'])
    Z, y, fold, A = load(outcome, comparison)
    oof, t0 = np.full(len(y), np.nan), time.time()
    for k in range(N_FOLDS):
        for a in (0, 1):
            train, test = np.flatnonzero((fold != k) & (A == a)), np.flatnonzero((fold == k) & (A == a))
            lo, hi = np.quantile(y[train], [0.0025, 0.9975])
            oof[test] = np.clip(MODELS[name](Z[train], y[train], Z[test], SEED + 10 * k + a), lo, hi)
    assert np.isfinite(oof).all()
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, oof=oof, seconds=time.time() - t0)
    return oof, time.time() - t0


def stacked_r2(y, fold, A, preds):
    """R2 of a linear combination (with intercept) fitted per arm on four folds and applied to the fifth."""
    P, out = np.column_stack(preds), np.full(len(y), np.nan)
    for a in (0, 1):
        for k in range(N_FOLDS):
            train, test = (A == a) & (fold != k), (A == a) & (fold == k)
            beta = np.linalg.lstsq(np.column_stack([np.ones(train.sum()), P[train]]), y[train], rcond=None)[0]
            out[test] = np.column_stack([np.ones(test.sum()), P[test]]) @ beta
    return float(r2_score(y, out))


def main(names):
    rows = []
    for outcome, comparisons in COMPARISONS.items():
        for c in comparisons:
            _, y, fold, A = load(outcome, c)
            pred = {}
            for name in PRODUCTION + tuple(names):
                pred[name], sec = out_of_fold(outcome, c, name)
                rows.append(dict(outcome=outcome, comparison=c, predictors=name, n_models=1, combined='no',
                                 r2=float(r2_score(y, pred[name])), seconds=sec))
            pair = [pred[m] for m in PRODUCTION]
            sets = [('lightgbm+tabicl', pair)] + [('lightgbm+tabicl+' + n, pair + [pred[n]]) for n in names]
            sets += [('all', [pred[m] for m in pred])] if len(names) > 1 else []
            for label, preds in sets:
                rows.append(dict(outcome=outcome, comparison=c, predictors=label, n_models=len(preds),
                                 combined='stacked', r2=stacked_r2(y, fold, A, preds), seconds=np.nan))
            t = pd.DataFrame([r for r in rows if r['comparison'] == c and r['outcome'] == outcome])
            print('%-6s %-32s %s' % (outcome, c, ' | '.join('%s %.3f' % (p, v) for p, v in zip(t.predictors, t.r2))),
                  flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / 'predictor_benchmark.csv', index=False)


if __name__ == '__main__':
    chosen = sys.argv[1:] or list(MODELS)
    assert all(n in MODELS for n in chosen), chosen
    main(chosen)
