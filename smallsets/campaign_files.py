"""Advertising views: reads the Criteo attribution data and trains ten ordinary models on it.

views   16.5 million banner views in 30 days -> days, outcomes, campaigns, and what was known when each banner was shown
train   one family of models: a few settings, chosen by day 20 -> its probabilities for days 21 to 30

Which days, models, scores and sizes count stands in `campaigns.py` and CRITERIA.md.
Left out, because they are only known after a purchase: its time and number, attribution, clicks before it, cost per order; and the click on the view itself.
"""
import itertools

import numpy as np
import pandas as pd

from . import store
from .campaigns import CALIBRATE, CHOOSE, CLIP, FIT, HELD, TRIES

CODE = {'views': ('campaign_files', 'campaigns'), 'train': ('campaign_files', 'campaigns')}
PREPARES = ('views', 'train')
CATEGORIES = ('campaign', *(f'cat{k}' for k in range(1, 10)))
SEEN = 10                                       # a category seen less often in the fitting days counts as "rare"
STEPS = np.array([1, 2, 3, 4, 5, 8, 13, 21, 50, 100])            # buckets for counts
BATCH, EPOCHS, PATIENCE = 10_000, 8, 4          # evaluated twice per epoch; training stops after PATIENCE evaluations without a gain in either measure


def views(name, path):
    """-> arrays, one row per view in the order of time"""
    import pyarrow as pa
    from pyarrow import csv, parquet
    use = ['timestamp', 'uid', 'conversion', 'click', 'cost', 'time_since_last_click', *CATEGORIES]
    if str(path).endswith('.parquet'):
        t = parquet.read_table(path, columns=use)
    else:
        kinds = {c: pa.float32() if c == 'cost' else pa.int32() for c in use}                              # half the memory; a number that does not fit is an error
        t = csv.read_csv(path, parse_options=csv.ParseOptions(delimiter='\t'), convert_options=csv.ConvertOptions(include_columns=use, column_types=kinds))
    take = lambda c, kind: t.column(c).to_numpy().astype(kind, copy=False)
    time = take('timestamp', np.int64)
    if (np.diff(time) < 0).any():
        t = t.take(np.argsort(time, kind='stable'))
        time = take('timestamp', np.int64)
    day = (time // 86400).astype(np.int16)
    fit, N = np.isin(day, FIT), len(time)
    y, click, campaign = take('conversion', np.int8), take('click', np.int8), take('campaign', np.int64)
    user = pd.Series(click.astype(np.int32)).groupby(take('uid', np.int64))
    earlier, clicks = user.cumcount().to_numpy(np.int32), user.cumsum().to_numpy(np.int32) - click
    del user
    codes, sizes = np.empty((N, len(CATEGORIES) + 6), np.int32), []
    for j, c in enumerate(CATEGORIES):
        v = take(c, np.int64)
        kind, count = np.unique(v[fit], return_counts=True)
        kind = kind[count >= SEEN]
        k = np.minimum(np.searchsorted(kind, v), len(kind) - 1)
        codes[:, j] = np.where(kind[k] == v, k + 1, 0)
        sizes.append(len(kind) + 1)
    since, cost = take('time_since_last_click', np.float32), take('cost', np.float32)
    edges = np.unique(np.quantile(cost[fit], np.arange(1, 20) / 20))
    more = (lambda: (time // 3600) % 24, lambda: day % 7, lambda: np.where(since < 0, 0, 1 + np.floor(np.log2(np.maximum(since, 1)))), lambda: np.searchsorted(edges, cost),
            lambda: np.searchsorted(STEPS, earlier, side='right'), lambda: np.searchsorted(STEPS, clicks, side='right'))
    for j, v in enumerate(more, len(CATEGORIES)):
        codes[:, j] = v()
        sizes.append(int(codes[:, j].max()) + 1)
    numbers = np.empty((N, 5), np.float32)
    for j, v in enumerate((lambda: (time / 3600) % 24, lambda: since, lambda: cost, lambda: earlier, lambda: clicks)):
        numbers[:, j] = v()
    a = dict(day=day, y=y, campaign=pd.factorize(campaign)[0].astype(np.int32), codes=codes, sizes=np.array(sizes), numbers=numbers)
    by_day = pd.Series(y).groupby(day).agg(['size', 'mean'])
    return a, {'views': N, 'share with a purchase': float(y.mean()), 'campaigns': int(a['campaign'].max()) + 1, 'categories kept': dict(zip(CATEGORIES, sizes)),
               'views per day': by_day['size'].tolist(), 'share per day': by_day['mean'].round(5).tolist()}


# ---------------------------------------------------------------- measures

def log_loss(p, y):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return float(-np.where(y == 1, np.log(p), np.log1p(-p)).mean())


def auc(p, y):
    from scipy.stats import rankdata
    r, k = rankdata(p), y.sum()
    return float((r[y == 1].sum() - k * (k + 1) / 2) / (k * (len(y) - k)))


class Best:
    """Remembers what gave the smallest log loss and what gave the largest AUC on the choosing day."""

    def __init__(self):
        self.value = {'log loss': np.inf, 'AUC': np.inf}
        self.what, self.how = {}, {}

    def offer(self, p, y, what, how):
        now, won = {'log loss': log_loss(p, y), 'AUC': -auc(p, y)}, False
        for k, v in now.items():
            if v < self.value[k]:
                self.value[k], self.what[k], self.how[k], won = v, what() if callable(what) else what, how | {'log loss': round(now['log loss'], 6), 'AUC': round(-now['AUC'], 5)}, True
        return won


# ---------------------------------------------------------------- models

def rates(s, y, fit, choose, kind):
    """The overall share of purchases, or one share per campaign pulled towards it."""
    best, c = Best(), s['campaign']
    overall = y[fit].mean()
    for a in (1, 10, 100, 1000, 10_000) if kind == 'campaign rate' else (np.inf,):
        k = c.max() + 1
        won, seen = np.bincount(c[fit], y[fit], k), np.bincount(c[fit], minlength=k)
        r = (won + a * overall) / (seen + a) if np.isfinite(a) else np.full(k, overall)
        best.offer(r[c[choose]] + 0., y[choose], r, {'pull': a})
    return best, lambda r, rows: r[c[rows]]


def past_rates(codes, y, day, last=FIT[-1], pull=100):
    """Share of purchases of each category on earlier days, pulled towards the overall share. Days after `last` know no more than the days up to it."""
    X = np.empty(codes.shape, np.float32)
    for j in range(codes.shape[1]):
        k = int(codes[:, j].max()) + 1
        won, seen = np.zeros(k), np.zeros(k)
        for d in range(int(day.max()) + 1):
            here = day == d
            if d <= last + 1:
                r = (won + pull * (won.sum() + 1) / (seen.sum() + 1000)) / (seen + pull)
            X[here, j] = r[codes[here, j]]
            if d <= last:
                won, seen = won + np.bincount(codes[here, j], y[here], k), seen + np.bincount(codes[here, j], minlength=k)
    return X


def boosting(s, y, fit, choose, kind, tries, threads):
    """LightGBM on the raw numbers. Categories go in as they are, or as the share of purchases on earlier days."""
    import lightgbm as lgb
    codes, day = s['codes'][:, :len(CATEGORIES)], s['day']
    if kind == 'boosting, past rates':
        X, names = past_rates(codes, y, day), []
    else:
        X, names = codes.astype(np.float32), list(range(len(CATEGORIES)))
    X = np.column_stack([X, s['numbers']])
    grid = [dict(num_leaves=a, learning_rate=b, min_data_in_leaf=c, lambda_l2=d) for a, b, c, d in itertools.product((31, 63, 127, 255), (.05, .1), (100, 500, 2000), (0., 1., 10.))]
    base = dict(objective='binary', metric=['binary_logloss', 'auc'], num_threads=threads, verbosity=-1, seed=0, max_bin=255, cat_smooth=100., feature_pre_filter=False)
    data = lgb.Dataset(X[fit], y[fit], categorical_feature=names, params={**base, 'min_data_in_leaf': 100}, free_raw_data=False)
    check = lgb.Dataset(X[choose], y[choose], reference=data, categorical_feature=names, params=base, free_raw_data=False)
    best = Best()
    for k in np.random.default_rng(0).permutation(len(grid))[:tries]:
        log = {}
        m = lgb.train(base | grid[k], data, 600, valid_sets=[check], valid_names=['choose'], callbacks=[lgb.early_stopping(25, first_metric_only=False, verbose=False), lgb.record_evaluation(log)])
        for at in {int(np.argmin(log['choose']['binary_logloss'])) + 1, int(np.argmax(log['choose']['auc'])) + 1}:
            best.offer(m.predict(X[choose], num_iteration=at), y[choose], (m, at), grid[k] | {'trees': at})
    return best, lambda w, rows: w[0].predict(X[rows], num_iteration=w[1], num_threads=threads)


def network(kind, sizes, width=16, layers=(256, 128), dropout=0.):
    """The usual networks for clicks and purchases, over one embedding per category."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            n, f = int(sum(sizes)), len(sizes)
            self.register_buffer('start', torch.tensor(np.r_[0, np.cumsum(sizes)[:-1]], dtype=torch.long))
            self.one, self.bias = nn.Embedding(n, 1), nn.Parameter(torch.zeros(1))
            nn.init.zeros_(self.one.weight)
            if kind != 'logistic regression':
                self.many = nn.Embedding(n, width)
                nn.init.normal_(self.many.weight, std=.01)
            d = f * width
            if kind in ('plain network', 'wide and deep', 'DeepFM', 'deep and cross'):
                steps, a = [], d
                for b in layers:
                    steps += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
                    a = b
                self.deep = nn.Sequential(*steps, *([] if kind == 'deep and cross' else [nn.Linear(a, 1)]))
            if kind == 'deep and cross':
                self.cross = nn.ModuleList(nn.Linear(d, d) for _ in range(3))
                self.last = nn.Linear(d + layers[-1], 1)

        def forward(self, c):
            c = c + self.start
            z = self.bias
            if kind != 'plain network' and kind != 'deep and cross':
                z = z + self.one(c).sum((1, 2))
            if kind == 'logistic regression':
                return z
            e = self.many(c)
            if kind in ('factorization machine', 'DeepFM'):
                z = z + .5 * (e.sum(1) ** 2 - (e ** 2).sum(1)).sum(1)
            if kind == 'factorization machine':
                return z
            x = e.flatten(1)
            if kind == 'deep and cross':
                v = x
                for layer in self.cross:
                    v = x * layer(v) + v
                return z + self.last(torch.cat([v, self.deep(x)], 1))[:, 0]
            return z + self.deep(x)[:, 0]
    return Net()


def networks(s, y, fit, choose, kind, tries):
    import torch
    where = 'cuda' if torch.cuda.is_available() else 'cpu'
    codes, target, sizes = torch.as_tensor(s['codes'], device=where), torch.as_tensor(y, dtype=torch.float32, device=where), s['sizes']
    rows = torch.as_tensor(np.flatnonzero(fit), device=where)
    start = float(np.log(y[fit].mean() / (1 - y[fit].mean())))
    deep = kind in ('plain network', 'wide and deep', 'DeepFM', 'deep and cross')
    grid = [dict(lr=a, decay=b, dropout=c) for a, b, c in itertools.product((3e-4, 1e-3, 3e-3), (0., 1e-6, 1e-5), (0., .2) if deep else (0.,))]

    @torch.no_grad()
    def says(net, r):
        net.eval()
        return np.concatenate([torch.sigmoid(net(codes[q].long())).double().cpu().numpy() for q in torch.as_tensor(r, device=where).split(200_000)])
    best, check = Best(), np.flatnonzero(choose)
    for k in np.random.default_rng(0).permutation(len(grid))[:tries]:
        torch.manual_seed(0)
        g = grid[k]
        net = network(kind, sizes, dropout=g['dropout']).to(where)
        with torch.no_grad():
            net.bias.fill_(start)
        opt = torch.optim.Adam(net.parameters(), lr=g['lr'])
        embedded = [p for n, p in net.named_parameters() if n.startswith(('one', 'many'))]
        seen, mine = 0, Best()                                                               # `mine` decides when this setting stops, `best` which one is kept
        for half in range(2 * EPOCHS):
            if half % 2 == 0:
                order = rows[torch.randperm(len(rows), device=where)]
            net.train()
            part = order[len(order) // 2:] if half % 2 else order[:len(order) // 2]
            for b in part.split(BATCH):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(codes[b].long()), target[b])
                if g['decay']:
                    loss = loss + g['decay'] * sum((p ** 2).sum() for p in embedded) / 2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            p = says(net, check)
            best.offer(p, y[choose], lambda: (g, {n: v.detach().cpu().clone() for n, v in net.state_dict().items()}), g | {'epochs': (half + 1) / 2})
            seen = 0 if mine.offer(p, y[choose], None, {}) else seen + 1
            if seen >= PATIENCE:
                break

    def predict(what, r):
        net = network(kind, sizes, dropout=what[0]['dropout']).to(where)
        net.load_state_dict(what[1])
        return says(net, np.flatnonzero(r))
    return best, predict


def train(name, data, kind, tries=TRIES, threads=8):
    """-> probabilities for the calibrating and the test days, once from the settings with the smallest log loss on day 20 and once from those with the largest AUC"""
    z = np.load(store.PREDICTIONS / f'{data}.npz', allow_pickle=False)
    s = {k: z[k] for k in z.files}
    y, (fit, choose, cal, held) = s['y'].astype(int), (np.isin(s['day'], d) for d in (FIT, CHOOSE, CALIBRATE, HELD))
    if kind in ('base rate', 'campaign rate'):
        best, predict = rates(s, y, fit, choose, kind)
    elif kind.startswith('boosting'):
        best, predict = boosting(s, y, fit, choose, kind, tries, threads)
    else:
        best, predict = networks(s, y, fit, choose, kind, tries)
    a = {f'{part}|{arm}': np.asarray(predict(what, rows), np.float32) for arm, what in best.what.items() for part, rows in (('calibrate', cal), ('held', held))}
    return a, {'kind': kind, 'chosen': best.how}
