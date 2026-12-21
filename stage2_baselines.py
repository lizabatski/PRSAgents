"""Stage 2 reference check using five fixed VIPRS experts and PC-only EM.

All tuning uses training CV. Validation is assessed once; test labels are never
loaded. Students use the provided model; implementing EM from scratch is not required.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from harness import Dataset
from models import incremental_r2
from moeprs import MoEPRS


def load_experts(d, scores=None):
    names = [name for name in d.panel if name.endswith('_viprs')]
    if len(names) != 5:
        raise ValueError('Expected five VIPRS columns')
    columns = [d.panel.index(name) for name in names]
    old_k = len(d.panel)
    d.Z = d.Z[:, [w*old_k+k for w in range(d.n_windows) for k in columns]]
    d.source_weights = d.source_weights[columns]
    if scores:
        frame = pd.read_csv(scores).set_index('iid')
        d.S = frame.loc[np.arange(len(d.C)), names].to_numpy(float)
    else:
        d.S = d.S[:, columns]
    d.panel = names
    return d


def standardized_scores(dosage, weights, fit_rows):
    genotype_scaler = StandardScaler().fit(dosage[fit_rows])
    raw_scores = genotype_scaler.transform(dosage) @ weights.T
    return StandardScaler().fit(raw_scores[fit_rows]).transform(raw_scores)


def expert_weights(d, scores, dosage):
    if scores is None:
        return d.source_weights
    path = Path(scores).with_name('source_weights.npz')
    with np.load(path) as archive:
        names = [f'{pop}_viprs' for pop in archive['populations']]
        weights = archive['weights'][[names.index(name) for name in d.panel]]
    # Check the export's provenance before discarding its precomputed scaling.
    train = d.idx_train
    rebuilt = standardized_scores(dosage[train], weights, slice(None))
    if not np.allclose(rebuilt, d.S[train], atol=1e-6):
        raise ValueError(f'Stage 1 scores and weights do not match this training cohort: {scores}')
    return weights


def fit_score_baselines(S, C, y, folds):
    # Preserve the pooled out-of-fold MSE for single-score selection and the
    # mean of fold MSEs (GridSearchCV's criterion) for MultiPRS.
    alphas = np.logspace(-1, 3, 9)
    single_predictions = np.empty_like(S)
    stack_losses = []
    for train, held, fold_scores in folds:
        train_design = np.column_stack([C[train], fold_scores[train]])
        held_design = np.column_stack([C[held], fold_scores[held]])
        for k in range(S.shape[1]):
            columns = [*range(C.shape[1]), C.shape[1] + k]
            single = LinearRegression().fit(train_design[:, columns], y[train])
            single_predictions[held, k] = single.predict(held_design[:, columns])
        scaler = StandardScaler().fit(train_design)
        train_scaled = scaler.transform(train_design)
        held_scaled = scaler.transform(held_design)
        losses = []
        for alpha in alphas:
            pred = Ridge(alpha=alpha).fit(train_scaled, y[train]).predict(held_scaled)
            losses.append(np.mean((y[held] - pred)**2))
        stack_losses.append(losses)

    best_k = int(np.argmin(np.mean((y[:, None] - single_predictions)**2, axis=0)))
    best_alpha = alphas[np.argmin(np.mean(stack_losses, axis=0))]
    single = LinearRegression().fit(np.column_stack([C, S[:, best_k]]), y)
    stack = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)).fit(np.column_stack([C, S]), y)
    return single, best_k, stack


def run(data, out, scores=None, train_size=None, replicate=0, *, replay_archived=False):
    d = load_experts(Dataset(str(data), replicate), scores)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fit_rows = d.idx_train
    if train_size:
        if train_size > len(fit_rows) or train_size < 10:
            raise ValueError('Invalid training subset size')
        take = np.random.default_rng(0).permutation(len(fit_rows))[:train_size]
        fit_rows = fit_rows[take]
    C, y = d.C[fit_rows], d.y[fit_rows]
    dosage_all = d.dosage.astype(float)
    dosage = dosage_all[fit_rows]
    cv = KFold(3, shuffle=True, random_state=0)
    if replay_archived:
        all_scores = d.S
        folds = [(train, held, all_scores[fit_rows]) for train, held in cv.split(dosage)]
    else:
        weights = expert_weights(d, scores, dosage_all)
        folds = [(train, held, standardized_scores(dosage, weights, train))
                 for train, held in cv.split(dosage)]
        all_scores = standardized_scores(dosage_all, weights, fit_rows)
    S = all_scores[fit_rows]
    single, best_k, stack = fit_score_baselines(S, C, y, folds)
    # Scaling of variants/covariates is refit inside each tuning fold.
    ridge = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                         {'ridge__alpha': np.logspace(1, 5, 5)},
                         scoring='neg_mean_squared_error', cv=cv)
    ridge.fit(np.column_stack([C, dosage]), y)
    moe = MoEPRS(n_pc=10, l2_gate=0.01).fit(S, C, y)
    pd.DataFrame({'iteration': np.arange(len(moe.loglik_history_)),
                  'training_log_likelihood': moe.loglik_history_}).to_csv(out/'moe_training_loglik.csv', index=False)
    (out/'stage2_config.json').write_text(json.dumps({
        'implementation': 'provided compact teaching MoEPRS (moeprs.py)',
        'n_pc': 10, 'l2_gate': 0.01, 'n_em': moe.n_em, 'seed': moe.seed,
        'n_iter': moe.n_iter_, 'shared_residual_variance': moe.sigma2,
        'experts': d.panel, 'n_train': len(y),
        'score_scaling': 'archived' if replay_archived else 'fitting_rows',
        'best_single': d.panel[best_k], 'multiprs_alpha': stack.named_steps['ridge'].alpha,
    }, indent=2) + '\n')
    models = {
        'best_single': lambda s, c, x: single.predict(np.column_stack([c, s[:, best_k]])),
        'multiprs': lambda s, c, x: stack.predict(np.column_stack([c, s])),
        'genotype_ridge': lambda s, c, x: ridge.predict(np.column_stack([c, x])),
        'stage2_moe': lambda s, c, x: moe.predict(s, c),
    }
    iv, it = d.idx_val, d.idx_test
    Sv, Cv, yv = all_scores[iv], d.C[iv], d.y[iv]
    St, Ct = all_scores[it], d.C[it]
    rows=[]
    for name, predict in models.items():
        pv = predict(Sv, Cv, dosage_all[iv])
        pt = predict(St, Ct, dosage_all[it])
        rows.append({'method': name, 'validation_incremental_r2': incremental_r2(yv,pv,Cv),
                     'validation_mse': np.mean((yv-pv)**2), 'n_train': len(y)})
        pd.DataFrame({'iid': iv, 'prediction': pv}).to_csv(
            out / f'{name}_validation_predictions.csv', index=False)
        pd.DataFrame({'iid': it, 'prediction': pt}).to_csv(out/f'{name}_predictions.csv',index=False)
    result=pd.DataFrame(rows); result.to_csv(out/'validation_metrics.csv',index=False)
    # A plotting-ready gate table; actual plotting remains student work.
    weights=moe.mixing(Cv)
    gate=pd.DataFrame(weights,columns=d.panel)
    gate.insert(0,'iid',iv); gate['PC1']=Cv[:,2]; gate['PC2']=Cv[:,3]
    gate.to_csv(out/'validation_gate_weights.csv',index=False)
    print(result.to_string(index=False))
    print('Best single source selected using training CV:',d.panel[best_k])
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data',nargs='?',default='data/shared_effects')
    ap.add_argument('--replicate', type=int, default=0)
    ap.add_argument('--out',default='outputs/stage2_demo')
    ap.add_argument('--scores', help='Stage 1 target_scores.csv beside source_weights.npz')
    ap.add_argument('--train-size',type=int)
    args=ap.parse_args()
    run(args.data,args.out,args.scores,args.train_size,args.replicate)
