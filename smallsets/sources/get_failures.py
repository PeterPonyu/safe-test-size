"""Failure data of five fields, each from its public source -> one table per place, project or fleet, with the column `failed` and the column `block`.

python -m smallsets.sources.get_failures get        downloads what is missing (about 90 MB kept; the drive records are read as a stream of 1 GB of which 60 MB stay)
python -m smallsets.sources.get_failures make       -> data/external/failures/tables/NAME.npz, `failures.json` and `failures-drives.json` with rows, share that failed, columns and checksums

bridges      National Bridge Inventory 2023 (Federal Highway Administration, public domain): is the bridge in poor condition?
water        Water Point Data Exchange, WPdx+ (CC BY 4.0): did the water point give no water when it was visited?
software     changes to three open-source projects (Kamei et al. 2013): did the change introduce a defect?
drives       Backblaze drive records, first quarter of 2024 (free to use with the source named): did a drive that ran on 1 January fail before 1 April?
roads        collisions in Great Britain in 2023 (Department for Transport, Open Government Licence): was somebody killed or seriously injured?

Left out as features: everything that states the outcome or follows from it (condition ratings and posted loads of a bridge, status and history of a water point, counts of casualties).
"""
import os
import hashlib
import http.client
import time
import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(os.environ.get('DATA_FOLDER', 'data')) / 'failures'
RAW, TABLES, LIST = HOME / 'raw', HOME / 'tables', Path(__file__).with_name('failures.json')
STATES = {'TX': 'Texas', 'OH': 'Ohio', 'IL': 'Illinois'}
COUNTRIES = ('Uganda', 'Nigeria', 'Liberia')
PROJECTS = {'mozilla': 'Mozilla', 'platform': 'Eclipse Platform', 'jdt': 'Eclipse JDT'}
DRIVES = 'https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q1_2024.zip'
FILES = {**{f'nbi-{s}.txt': f'https://www.fhwa.dot.gov/bridge/nbi/2023/delimited/{s}23.txt' for s in STATES},
         'jit.zip': 'https://raw.githubusercontent.com/donaldjoe/Effort-Aware-and-Just-in-Time-Defect-Prediction-with-Neural-Network/HEAD/jit_dataset.zip',
         'collisions-2023.csv': 'https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2023.csv'}
WATER = ('lat_deg,lon_deg,report_date,status_id,water_source_clean,water_source_category,water_tech_clean,`_water_tech_category`,facility_type,clean_adm1,clean_adm2,install_year,management_clean,pay_clean,'
         'distance_to_primary,distance_to_secondary,distance_to_tertiary,distance_to_city,distance_to_town,local_population,usage_cap,is_urban,cluster_size')


def ask(url, first=None, last=None, tries=6):
    """The bytes of a page, or of a part of it; a broken connection is taken up again where it broke"""
    got = b''
    for k in range(tries):
        try:
            head = {'User-Agent': 'research-download'}
            if first is not None:
                head['Range'] = f'bytes={first + len(got)}-{last}'
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120) as r:
                got = got + r.read() if first is not None else r.read()
            return got
        except http.client.IncompleteRead as e:
            got = got + e.partial if first is not None else b''
        except urllib.error.HTTPError:
            raise
        except OSError:
            pass
        time.sleep(3 * (k + 1))
    raise SystemExit(f'gave up after {tries} tries: {url[:80]}')


class Remote(io.RawIOBase):
    """A file on a server that answers requests for parts of it"""
    def __init__(self, url):
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-download', 'Range': 'bytes=0-0'}), timeout=60) as r:
            self.size = int(r.headers['Content-Range'].split('/')[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = {0: to, 1: self.at + to, 2: self.size + to}[whence]
        return self.at

    def readinto(self, b):
        n = min(len(b), self.size - self.at)
        if n <= 0:
            return 0
        d = ask(self.url, self.at, self.at + n - 1)
        b[:len(d)] = d
        self.at += len(d)
        return len(d)


def water(country):
    """Every point of a country whose status is known, the newest report of each point"""
    where = f"clean_country_name='{country}' AND (status_id='Yes' OR status_id='No')"
    q = urllib.parse.urlencode({'$select': WATER + ',wpdx_id,is_latest,is_duplicate', '$where': where, '$order': 'row_id', '$limit': 200000})
    return ask(f'https://data.waterpointdata.org/resource/eqje-vguj.csv?{q}')


def drives(at_once=6):
    """The drives in service on 1 January with their readings, and which of them failed by 31 March. Days are fetched one by one and only the rows of failed drives are kept."""
    with zipfile.ZipFile(io.BufferedReader(Remote(DRIVES), 1 << 20)) as z:
        days = sorted((i for i in z.infolist() if i.filename.endswith('.csv') and '__MACOSX' not in i.filename), key=lambda i: i.filename)

    kept = RAW / 'drives-days'                                                  # one small file for each day that has been read
    kept.mkdir(exist_ok=True)

    def day(info):
        name = info.filename[-14:-4]
        if (kept / f'{name}.json').exists():
            return name, json.loads((kept / f'{name}.json').read_text())
        head = ask(DRIVES, info.header_offset, info.header_offset + 29)
        skip = 30 + int.from_bytes(head[26:28], 'little') + int.from_bytes(head[28:30], 'little')
        import zlib
        t = zlib.decompress(ask(DRIVES, info.header_offset + skip, info.header_offset + skip + info.compress_size - 1), -15)
        if info is days[0]:
            (RAW / 'drives-first-day.csv').write_bytes(t)
        d = pd.read_csv(io.BytesIO(t), usecols=['serial_number', 'failure'])
        out = d.serial_number[d.failure == 1].tolist()
        (kept / f'{name}.json').write_text(json.dumps(out))
        return name, out
    with ThreadPoolExecutor(at_once) as pool:
        failed = dict(pool.map(day, days))
    (RAW / 'drives-failed.json').write_text(json.dumps(failed))
    print('drives', len(days), 'days,', sum(map(len, failed.values())), 'failures', flush=True)


def get():
    RAW.mkdir(parents=True, exist_ok=True)
    left = {n: (lambda u=u: ask(u)) for n, u in FILES.items()} | {f'wpdx-{c}.csv': (lambda c=c: water(c)) for c in COUNTRIES}
    for name, load in left.items():
        if not (RAW / name).exists():
            b = load()
            (RAW / f'.{name}').write_bytes(b)
            (RAW / f'.{name}').rename(RAW / name)
            print(name, round(len(b) / 1e6, 1), 'MB', flush=True)
    if not (RAW / 'drives-failed.json').exists():
        drives()


# ---------------------------------------------------------------- one table each
NBI = ['COUNTY_CODE_003', 'ROUTE_PREFIX_005B', 'SERVICE_LEVEL_005C', 'MIN_VERT_CLR_010', 'LAT_016', 'LONG_017', 'DETOUR_KILOS_019', 'TOLL_020', 'MAINTENANCE_021', 'OWNER_022', 'FUNCTIONAL_CLASS_026', 'YEAR_BUILT_027', 'TRAFFIC_LANES_ON_028A',
       'TRAFFIC_LANES_UND_028B', 'ADT_029', 'DESIGN_LOAD_031', 'APPR_WIDTH_MT_032', 'MEDIAN_CODE_033', 'DEGREES_SKEW_034', 'STRUCTURE_FLARED_035', 'HISTORY_037', 'NAVIGATION_038', 'SERVICE_ON_042A', 'SERVICE_UND_042B', 'STRUCTURE_KIND_043A',
       'STRUCTURE_TYPE_043B', 'MAIN_UNIT_SPANS_045', 'APPR_SPANS_046', 'HORR_CLR_MT_047', 'MAX_SPAN_LEN_MT_048', 'STRUCTURE_LEN_MT_049', 'ROADWAY_WIDTH_MT_051', 'DECK_WIDTH_MT_052', 'TRAFFIC_DIRECTION_102', 'YEAR_RECONSTRUCTED_106',
       'DECK_STRUCTURE_TYPE_107', 'SURFACE_TYPE_108A', 'MEMBRANE_TYPE_108B', 'DECK_PROTECTION_108C', 'PERCENT_ADT_TRUCK_109', 'NATIONAL_NETWORK_110']
CODES = ('ROUTE_PREFIX', 'SERVICE_LEVEL', 'TOLL', 'MAINTENANCE', 'OWNER', 'FUNCTIONAL', 'DESIGN_LOAD', 'MEDIAN', 'FLARED', 'HISTORY', 'NAVIGATION', 'SERVICE_ON', 'SERVICE_UND', 'STRUCTURE_KIND', 'STRUCTURE_TYPE_043B', 'DIRECTION', 'DECK_STRUCTURE',
         'SURFACE', 'MEMBRANE', 'DECK_PROTECTION', 'NATIONAL_NETWORK')
CHANGE = ['ns', 'nf', 'entropy', 'la', 'ld', 'lt', 'fix', 'ndev', 'pd', 'npt', 'exp', 'rexp', 'sexp']
ROAD = ['longitude', 'latitude', 'number_of_vehicles', 'day_of_week', 'first_road_class', 'road_type', 'speed_limit', 'junction_detail', 'junction_control', 'second_road_class', 'pedestrian_crossing', 'light_conditions', 'weather_conditions',
        'road_surface_conditions', 'special_conditions_at_site', 'carriageway_hazards', 'urban_or_rural_area', 'trunk_road_flag']


def bridges(state):
    d = pd.read_csv(RAW / f'nbi-{state}.txt', dtype=str, encoding='latin-1', quotechar="'", on_bad_lines='skip', low_memory=False)
    d = d[d['BRIDGE_CONDITION'].isin(['G', 'F', 'P']) & (d['RECORD_TYPE_005A'].str.strip() == '1')]
    t = pd.DataFrame({c: d[c].astype(str).str.strip() if any(k in c for k in CODES) else pd.to_numeric(d[c], errors='coerce') for c in NBI[1:]})
    return t.assign(failed=(d['BRIDGE_CONDITION'] == 'P').astype(int), block=pd.factorize(d['COUNTY_CODE_003'])[0])


def points(country):
    d = pd.read_csv(RAW / f'wpdx-{country}.csv', low_memory=False)
    d = d[d.is_latest.astype(str).str.lower() == 'true'].drop_duplicates('wpdx_id', keep='last')
    when = pd.to_datetime(d.report_date, errors='coerce')
    t = d[[c for c in WATER.replace('`', '').split(',') if c not in ('status_id', 'report_date', 'clean_adm2') and c in d and d[c].notna().any()]].copy()
    t['report_year'] = when.dt.year + (when.dt.dayofyear - 1) / 365
    return t.assign(failed=(d.status_id == 'No').astype(int), block=pd.factorize(d.clean_adm2.astype(str))[0])


def changes(project):
    with zipfile.ZipFile(RAW / 'jit.zip') as z:
        name = next(n for n in z.namelist() if n.lower().endswith(f'{project}.csv') and '__MACOSX' not in n)
        d = pd.read_csv(io.BytesIO(z.read(name)))
    d.columns = [c.strip().lower() for c in d.columns]
    d = d.sort_values('commitdate', kind='stable')
    t = d[[c for c in CHANGE if c in d]].reset_index(drop=True)
    return t.assign(failed=(d.bug.to_numpy() > 0).astype(int), block=np.arange(len(t)) * 200 // len(t))


def disks():
    d = pd.read_csv(RAW / 'drives-first-day.csv', low_memory=False)
    failed = {s for v in json.loads((RAW / 'drives-failed.json').read_text()).values() for s in v}
    keep = [c for c in d if c.startswith('smart_') and d[c].notna().mean() > .5 and d[c].nunique() > 1]
    t = d[['model', 'capacity_bytes', *keep]].copy()
    where = next((c for c in ('vault_id', 'cluster_id', 'datacenter') if c in d and d[c].nunique() > 30), 'model')
    return t.assign(failed=d.serial_number.isin(failed).astype(int), block=pd.factorize(d[where].astype(str))[0])


def roads():
    d = pd.read_csv(RAW / 'collisions-2023.csv', low_memory=False)
    t = d[[c for c in ROAD if c in d]].copy()
    t['hour'] = pd.to_numeric(d.time.str.slice(0, 2), errors='coerce')
    t['month'] = pd.to_numeric(d.date.str.slice(3, 5), errors='coerce')
    for c in t.columns.difference(['longitude', 'latitude', 'number_of_vehicles', 'speed_limit', 'hour', 'month']):
        t[c] = t[c].astype(str)
    return t.assign(failed=(d.collision_severity <= 2).astype(int), block=pd.factorize(d.local_authority_ons_district.astype(str))[0])


MAKERS = {**{f'bridges {n}': (lambda s=s: bridges(s)) for s, n in STATES.items()}, **{f'water {c}': (lambda c=c: points(c)) for c in COUNTRIES},
          **{f'software {n}': (lambda p=p: changes(p)) for p, n in PROJECTS.items()}, 'drives Backblaze': disks, 'roads Great Britain': roads}


def make(only=None):
    """The tables whose sources are on the disk. The drive records take long to read, so they have a list of their own"""
    TABLES.mkdir(parents=True, exist_ok=True)
    for path, names in ((LIST, [n for n in MAKERS if not n.startswith('drives')]), (LIST.with_name('failures-drives.json'), [n for n in MAKERS if n.startswith('drives')])):
        if path.exists() or not all((RAW / f).exists() for f in ('drives-failed.json', 'drives-first-day.csv')) and path != LIST:
            print(path.name, 'exists already' if path.exists() else 'has to wait for its source')
            continue
        out = []
        for name in names:
            t = MAKERS[name]().reset_index(drop=True)
            t = t.loc[:, [c for c in t if c in ('failed', 'block') or t[c].nunique() > 1]]
            y, block, p = t.pop('failed').to_numpy(np.int8), t.pop('block').to_numpy(np.int32), TABLES / f'{name.replace(" ", "-")}.npz'
            codes = [i for i, c in enumerate(t) if not pd.api.types.is_numeric_dtype(t[c]) or t[c].dtype == bool]
            X = np.column_stack([pd.factorize(t[c].astype(str).where(t[c].notna()))[0].astype(float) if i in codes else t[c].to_numpy(float, na_value=np.nan) for i, c in enumerate(t)])   # a missing category is a code of its own
            np.savez_compressed(p, X=X, y=y, block=block, codes=np.array(codes, int), names=np.array([str(c) for c in t]))
            out.append(dict(name=name, field=name.split()[0], file=p.name, rows=len(y), columns=X.shape[1], failed=round(float(y.mean()), 5), blocks=int(len(np.unique(block))), missing=round(float(np.isnan(X).mean()), 4),
                            sha256=hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()))
            print({k: v for k, v in out[-1].items() if k != 'sha256'}, flush=True)
        ours = [p for p in sorted(RAW.iterdir()) if p.is_file() and p.name.startswith('drives') == (path != LIST)]
        where = dict(drives=DRIVES) if path != LIST else dict(FILES, water='https://data.waterpointdata.org/resource/eqje-vguj')
        path.write_text(json.dumps(dict(sources=where, raw={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ours}, tables=out), indent=1) + '\n')


if __name__ == '__main__':
    dict(get=get, make=make)[sys.argv[1]]()
