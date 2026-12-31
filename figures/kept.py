"""Small extracts of the model outputs in store/. Where the outputs are, an extract is worked out and saved in results/figures/kept; where they are not, it is read from there."""
import functools
import json

import pandas as pd

from smallsets import store


def kept(f):
    @functools.wraps(f)
    def g(*a, **k):
        home = store.RESULTS / 'figures/kept'                                            # looked up at every call, so that a test writes into its own folder
        path = home / ('-'.join([f.__name__, *map(str, a), *map(str, k.values())]).replace(' ', '-') + '.json')
        try:
            v = f(*a, **k)
        except FileNotFoundError:
            if not path.exists():
                raise
            v = json.loads(path.read_text())
            return pd.DataFrame(**v['table']) if isinstance(v, dict) and set(v) == {'table'} else v
        home.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'table': v.to_dict('split')} if isinstance(v, pd.DataFrame) else v, default=lambda o: o.item()) + '\n')
        return v
    return g
