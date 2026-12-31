"""Applies the rule of choice (CRITERIA.md) to what OpenML says about the tables of its benchmark suites.   python -m smallsets.sources.make_tables FOLDER_WITH_FACTS"""
import json
import sys
from pathlib import Path

from smallsets import public

SUITES = {99: 'OpenML-CC18', 271: 'AutoML benchmark', 334: 'Grinsztajn, categorical', 337: 'Grinsztajn, numerical', 335: 'Grinsztajn regression, categorical', 336: 'Grinsztajn regression, numerical'}

if __name__ == '__main__':
    home, facts = Path(sys.argv[1]), []
    for i, s in json.loads((home / 'suites.json').read_text()).items():
        q = {v['name']: v['value'] for v in json.loads((home / f'facts/{i}-q.json').read_text())['data_qualities']['quality']}
        d = json.loads((home / f'facts/{i}-d.json').read_text())['data_set_description']
        ignore = d.get('ignore_attribute', []), d.get('row_id_attribute', [])
        facts.append(dict(number=int(i), name=d['name'], version=int(d['version']), rows=int(float(q['NumberOfInstances'])), columns=int(float(q['NumberOfFeatures'])) - 1, suites=[SUITES[k] for k in s],
                          address=d.get('parquet_url') or d.get('minio_url') or d['url'], target=d['default_target_attribute'], md5=d.get('md5_checksum'), licence=d.get('licence'),
                          ignore=[v.strip() for a in ignore for b in ([a] if isinstance(a, str) else a) for v in b.split(',')]))
    t = public.choose(facts)
    public.SOURCE.write_text(json.dumps({'what': 'tables of the OpenML benchmark suites with at least 20,000 rows and at most 200 columns', 'looked at': len(facts), 'tables': t}, indent=1))
    print(len(facts), 'looked at,', len(t), 'kept')
    for f in t:
        print(f"{f['number']:6d} {f['name'][:36]:36s} v{f['version']} {f['rows']:8d} x {f['columns']:3d}  {f['target'][:24]:24s} {', '.join(f['suites'])}")
