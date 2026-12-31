"""Nine ordinary model families, fitted the three ways people usually fit them.

'log loss'  settings chosen by 3-fold cross-validated log loss (the careful way, and the one the main rule uses)
'accuracy'  the same search, settings chosen by the error rate
'defaults'  the library's own settings, no search

Boosting and the neural net stop early in both tuned versions. Nothing here is over-trained on purpose.
"""
import warnings

import numpy as np

from .losses import CLIP

ARMS = ('log loss', 'accuracy', 'defaults')
TRIES = 12


def _pieces(categorical, width):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric = [i for i in range(width) if i not in categorical]
    steps = [('numbers', StandardScaler(), numeric)]
    if categorical:
        steps.append(('codes', OneHotEncoder(min_frequency=30, handle_unknown='infrequent_if_exist', sparse_output=False), list(categorical)))
    return ColumnTransformer(steps)


def families(categorical, width):
    """name -> (needs one-hot codes and scaling, tuned estimator, search grid, default estimator)"""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier
    leaves = {'min_samples_leaf': [1, 2, 3, 5, 10, 20], 'max_features': ['sqrt', .3, .5]}
    return {
        'base rate': (False, DummyClassifier(strategy='prior'), {}, DummyClassifier(strategy='prior')),
        'logistic regression': (True, LogisticRegression(max_iter=1000), {'C': list(np.logspace(-4, 2, 13))}, LogisticRegression(max_iter=1000)),
        'naive Bayes': (False, GaussianNB(), {'var_smoothing': list(np.logspace(-9, 0, 10))}, GaussianNB()),
        'nearest neighbours': (True, KNeighborsClassifier(), {'n_neighbors': [5, 10, 15, 25, 40, 60, 100, 150, 250]}, KNeighborsClassifier()),
        'decision tree': (False, DecisionTreeClassifier(random_state=0),
                          {'max_depth': [3, 4, 5, 6, 8, 10, None], 'min_samples_leaf': [5, 10, 20, 50, 100, 200]}, DecisionTreeClassifier(random_state=0)),
        'random forest': (False, RandomForestClassifier(300, random_state=0), leaves, RandomForestClassifier(random_state=0)),
        'extra trees': (False, ExtraTreesClassifier(300, random_state=0), leaves, ExtraTreesClassifier(random_state=0)),
        'boosting': (False, HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, validation_fraction=.15, n_iter_no_change=15, random_state=0),
                     {'learning_rate': [.02, .05, .1, .2], 'max_leaf_nodes': [7, 15, 31, 63], 'min_samples_leaf': [10, 20, 50], 'l2_regularization': [0, 1, 10]},
                     HistGradientBoostingClassifier(random_state=0)),
        'neural net': (True, MLPClassifier(early_stopping=True, validation_fraction=.15, n_iter_no_change=10, max_iter=300, random_state=0),
                       {'hidden_layer_sizes': [(32,), (64,), (64, 64), (128, 64)], 'alpha': [1e-4, 1e-3, 1e-2, 1e-1], 'learning_rate_init': [1e-3, 3e-3]},
                       MLPClassifier(random_state=0)),
    }


NAMES = ('base rate', 'logistic regression', 'naive Bayes', 'nearest neighbours', 'decision tree', 'random forest', 'extra trees', 'boosting', 'neural net')


def _mean_log_loss(y, p):
    p = np.clip(p[:, 1] if p.ndim == 2 else p, CLIP, 1 - CLIP)
    return float(-np.where(y == 1, np.log(p), np.log(1 - p)).mean())


def _best(estimator, grid, X, y, tries):
    """One search, two answers: the settings with the lowest log loss and those with the lowest error rate."""
    from sklearn.metrics import make_scorer
    from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold
    if not grid:
        return {'log loss': {}, 'accuracy': {}}
    n = min(tries, len(ParameterGrid(grid)))
    s = RandomizedSearchCV(estimator, grid, n_iter=n, cv=StratifiedKFold(3, shuffle=True, random_state=0), random_state=0, refit=False, n_jobs=1,
                           scoring={'log loss': make_scorer(_mean_log_loss, response_method='predict_proba', greater_is_better=False), 'accuracy': 'accuracy'})
    s.fit(X, y)
    r = s.cv_results_
    return {k: r['params'][int(np.argmax(r[f'mean_test_{k}']))] for k in ('log loss', 'accuracy')}


def predict(data, others=(), tries=TRIES, only=NAMES):
    """Fit every family in every arm on the training rows. -> {arm: (calibration rows x families, held-out rows x families)}, chosen settings.
    `others` are further pools of rows (for example another state); their predictions are appended to each tuple."""
    from sklearn.base import clone
    warnings.filterwarnings('ignore')
    a = data.train
    coder = _pieces(data.categorical, a.X.shape[1]).fit(a.X)
    pools = [data.calibrate.X, data.held.X, *(p.X for p in others)]
    raw, coded = [a.X, *pools], [coder.transform(X) for X in (a.X, *pools)]
    out, chosen = {arm: [np.empty((len(X), len(only)), np.float32) for X in pools] for arm in ARMS}, {arm: {} for arm in ARMS}
    for k, name in enumerate(only):
        scaled, tuned, grid, default = families(data.categorical, a.X.shape[1])[name]
        Z = coded if scaled else raw
        best = _best(tuned, grid, Z[0], a.y, tries)
        fitted = {}
        for arm in ARMS:
            settings = best.get(arm, {})
            key = repr(sorted(settings.items())) if arm != 'defaults' else 'defaults'
            if key not in fitted:                                          # both searches often pick the same settings
                m = clone(default) if arm == 'defaults' else clone(tuned).set_params(**settings)
                m.fit(Z[0], a.y)
                fitted[key] = [m.predict_proba(X)[:, 1] for X in Z[1:]]
            for block, p in zip(out[arm], fitted[key]):
                block[:, k] = p
            chosen[arm][name] = {s: (list(v) if isinstance(v, tuple) else v) for s, v in settings.items()}
    return {arm: tuple(v) for arm, v in out.items()}, chosen
