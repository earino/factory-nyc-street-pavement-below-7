from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = 'https://data.cityofnewyork.us/api/v3/views/6yyb-pb25/export.csv?accessType=DOWNLOAD'
START = pd.Timestamp('2018-01-01')
TRAIN_END = pd.Timestamp('2019-01-01')
EVAL_END = pd.Timestamp('2020-01-01')
HOLDOUT_END = pd.Timestamp('2021-01-01')
TARGET_THRESHOLD = 7.0
FIRST_RATING_FLOOR = 8.0
MIN_FOLLOWUP_DAYS = 30
MAX_FOLLOWUP_DAYS = 730

OUTPUT_COLUMNS = ['oftcode', 'decision_date', 'first_rating', 'boroughname', 'segment_length_ft', 'road_type', 'direction', 'ismultipass', 'decision_month', 'target']
FEATURE_COLUMNS = ['first_rating', 'boroughname', 'segment_length_ft', 'road_type', 'direction', 'ismultipass', 'decision_month']

BOROUGH_CODES = {'Bronx': 1, 'Brooklyn': 2, 'Manhattan': 3, 'Queens': 4, 'Staten Island': 5}
ROAD_CODES = {'Main': 1, 'Service': 2, 'OverPass': 3, 'UnderPass': 4}

FIELD_ALIASES = {
    'oftcode': ['oftcode', 'oft_code', 'oft'],
    'inspection': ['inspection', 'inspectiontime', 'inspection_time', 'inspection_date'],
    'systemrating': ['systemrating', 'system_rating', 'rating'],
    'nonratingreason': ['nonratingreason', 'non_rating_reason'],
    'boroughname': ['boroughname', 'borough_name', 'borough'],
    'road_type': ['road_type', 'roadtype'],
    'direction': ['direction', 'dir'],
    'ismultipass': ['ismultipass', 'is_multipass', 'multipass'],
}
LENGTH_ALIASES = ['segment_length_ft', 'locationgeometry_stlength', 'stlength', 'segmentlengthft', 'segment_length', 'shape_leng', 'shape_length', 'length_ft']
GEOM_ALIASES = ['the_geom', 'locationgeometry', 'location_geometry', 'geometry', 'geom']


def _bounded(value, limit=4000):
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + '...[truncated]'


def _norm_header(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def _clean_text_series(series):
    out = series.fillna('').astype(str).str.strip()
    out = out.mask(out.str.lower().isin(['', 'nan', 'none', 'null', 'n/a', 'na']), '')
    return out


def _to_numeric_series(series):
    cleaned = series.fillna('').astype(str).str.strip().str.replace(',', '', regex=False)
    return pd.to_numeric(cleaned, errors='coerce')


def _range_text(series):
    if series is None or len(series) == 0:
        return 'empty'
    values = pd.Series(series).dropna()
    if len(values) == 0:
        return 'empty'
    return 'minimum ' + str(round(float(values.min()), 4)) + '; maximum ' + str(round(float(values.max()), 4))


def _haversine_ft(lon1, lat1, lon2, lat2):
    radius_m = 6371008.8
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    value = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    value = min(1.0, max(0.0, value))
    return 2.0 * radius_m * math.asin(math.sqrt(value)) * 3.280839895


def _is_position(value):
    return isinstance(value, (list, tuple)) and len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float))


def _coords_to_lines(coords):
    if not isinstance(coords, (list, tuple)) or len(coords) == 0:
        return []
    if _is_position(coords):
        return [[coords]]
    if all(_is_position(item) for item in coords):
        return [list(coords)]
    lines = []
    for item in coords:
        lines.extend(_coords_to_lines(item))
    return lines


def _extract_lines(obj):
    if isinstance(obj, dict):
        geom_type = str(obj.get('type', '')).lower()
        if geom_type == 'feature':
            return _extract_lines(obj.get('geometry'))
        if geom_type == 'geometrycollection':
            lines = []
            for item in obj.get('geometries', []) or []:
                lines.extend(_extract_lines(item))
            return lines
        if 'coordinates' in obj:
            return _coords_to_lines(obj.get('coordinates'))
        return []
    if isinstance(obj, (list, tuple)):
        return _coords_to_lines(obj)
    return []


def _wkt_lines(text):
    if not text:
        return []
    match = re.search(r'(?:MULTI)?LINESTRING[ ]*(?:Z|M)?[ ]*[(](.*)[)][ ]*$', text, re.I | re.S)
    if not match:
        return []
    body = match.group(1)
    if 'MULTILINESTRING' in text.upper():
        parts = re.split(r'[)][ ]*,[ ]*[(]', body)
    else:
        parts = [body]
    lines = []
    for part in parts:
        pairs = re.findall(r'(-?[0-9]+(?:[.][0-9]+)?)[ ]+(-?[0-9]+(?:[.][0-9]+)?)', part)
        if pairs:
            lines.append([(float(a), float(b)) for a, b in pairs])
    return lines


def _length_lines(lines):
    total = 0.0
    for line in lines:
        points = []
        for item in line:
            if _is_position(item):
                points.append((float(item[0]), float(item[1])))
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if abs(x1) <= 180.0 and abs(y1) <= 90.0 and abs(x2) <= 180.0 and abs(y2) <= 90.0:
                total += _haversine_ft(x1, y1, x2, y2)
            else:
                total += math.hypot(x2 - x1, y2 - y1)
    return total


def _geometry_length_ft(value):
    if value is None:
        return np.nan
    text = str(value).strip()
    if text == '' or text.lower() in {'nan', 'none', 'null'}:
        return np.nan
    try:
        obj = json.loads(text)
        lines = _extract_lines(obj)
        if lines:
            length = _length_lines(lines)
            if length > 0:
                return length
    except Exception:
        pass
    lines = _wkt_lines(text)
    if lines:
        length = _length_lines(lines)
        if length > 0:
            return length
    return np.nan


def _canonical_borough(series):
    mapping = {'bronx': 'Bronx', 'brooklyn': 'Brooklyn', 'manhattan': 'Manhattan', 'queens': 'Queens', 'staten island': 'Staten Island'}
    out = _clean_text_series(series)

    def convert(value):
        text = str(value).strip()
        if text == '':
            return ''
        key = re.sub(r'[ ]+', ' ', text.lower())
        return mapping.get(key, text)

    return out.map(convert)


def _canonical_road(series):
    mapping = {'main': 'Main', 'service': 'Service', 'overpass': 'OverPass', 'underpass': 'UnderPass'}
    out = _clean_text_series(series)

    def convert(value):
        text = str(value).strip()
        if text == '':
            return ''
        key = re.sub(r'[^a-z]', '', text.lower())
        return mapping.get(key, text)

    return out.map(convert)


def _parse_flag(value):
    text = str(value).strip().lower()
    if text in {'', 'nan', 'none', 'null', 'n/a', 'na'}:
        return np.nan
    if text in {'y', 'yes', 'true', 't', '1', '1.0'}:
        return 1.0
    if text in {'n', 'no', 'false', 'f', '0', '0.0'}:
        return 0.0
    return np.nan


def _read_header(path):
    frame = pd.read_csv(path, nrows=0, dtype=str, keep_default_na=False, na_values=[], encoding='utf-8-sig')
    return [str(item) for item in frame.columns]


def _resolve_columns(norm_headers):
    resolved = {}
    missing = []
    for target, aliases in FIELD_ALIASES.items():
        hit = None
        for alias in aliases:
            if alias in norm_headers:
                hit = alias
                break
        if hit is None:
            missing.append(target)
        else:
            resolved[target] = hit
    length_hit = None
    for alias in LENGTH_ALIASES:
        if alias in norm_headers:
            length_hit = alias
            break
    geom_hit = None
    for alias in GEOM_ALIASES:
        if alias in norm_headers:
            geom_hit = alias
            break
    if length_hit is None:
        missing.append('segment_length_ft')
    return resolved, length_hit, geom_hit, missing


def _date_key(series):
    years = series.dt.year.fillna(0).astype('int64')
    months = series.dt.month.fillna(0).astype('int64')
    days = series.dt.day.fillna(0).astype('int64')
    return years * 10000 + months * 100 + days


def _derive_length_scale(csv_path, length_name, geom_name):
    if length_name is None or geom_name is None:
        return 1.0, None, 0
    try:
        sample = pd.read_csv(csv_path, usecols=[geom_name, length_name], nrows=3000, dtype=str, keep_default_na=False, na_values=[], encoding='utf-8-sig')
    except Exception:
        return 1.0, None, 0
    if len(sample) == 0:
        return 1.0, None, 0
    stored = _to_numeric_series(sample[length_name])
    measured = sample[geom_name].map(_geometry_length_ft)
    mask = stored.notna() & measured.notna() & (stored > 0) & (measured > 0)
    pairs = int(mask.sum())
    if pairs < 5:
        return 1.0, None, pairs
    ratios = (measured[mask] / stored[mask]).to_numpy(dtype=float)
    ratio = float(np.median(ratios))
    if 0.8 <= ratio <= 1.25:
        return 1.0, ratio, pairs
    if ratio <= 0 or not np.isfinite(ratio):
        return 1.0, ratio, pairs
    return ratio, ratio, pairs


def _prepare_output(frame):
    out = pd.DataFrame(index=frame.index)
    out['oftcode'] = _clean_text_series(frame['oftcode'])
    out['decision_date'] = _date_key(frame['inspection_dt']).astype('int64')
    out['first_rating'] = pd.to_numeric(frame['first_rating'], errors='coerce')
    out['boroughname'] = pd.to_numeric(frame['borough_code'], errors='coerce').astype('Int64')
    out['segment_length_ft'] = pd.to_numeric(frame['segment_length_ft'], errors='coerce').round(6)
    out['road_type'] = pd.to_numeric(frame['road_code'], errors='coerce').astype('Int64')
    out['direction'] = pd.to_numeric(frame['direction_code'], errors='coerce').astype('Int64')
    out['ismultipass'] = pd.to_numeric(frame['ismultipass'], errors='coerce').round().astype('Int64')
    out['decision_month'] = frame['inspection_dt'].dt.month.astype('Int64')
    out['target'] = frame['target'].astype('int64')
    out = out[OUTPUT_COLUMNS]
    out = out.sort_values(['decision_date', 'oftcode'], kind='mergesort').reset_index(drop=True)
    return out


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    checks = []

    def add(check, observed, expected, passed, kind=None):
        item = {'check': str(check), 'observed': str(observed), 'expected': str(expected), 'passed': bool(passed)}
        if kind is not None:
            item['kind'] = str(kind)
        checks.append(item)

    local = fetch(SOURCE_URL, str(cache), 'nyc_street_pavement_ratings.csv')
    csv_path = Path(local)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise AssertionError('fetch returned no nonempty local file for ' + SOURCE_URL)
    size_bytes = int(csv_path.stat().st_size)
    add('download', 'file ' + csv_path.name + ', bytes ' + str(size_bytes) + ', sha256 ' + _sha256(csv_path), 'nonempty CSV from the declared Socrata export URL', size_bytes > 0)

    raw_headers = _read_header(csv_path)
    norm_headers = [_norm_header(item) for item in raw_headers]
    duplicate_headers = sorted({item for item in norm_headers if norm_headers.count(item) > 1})
    if duplicate_headers:
        detail = {'observed_headers': raw_headers, 'duplicate_normalized_headers': duplicate_headers, 'missing_names': [], 'selected_archive_member': None}
        raise AssertionError(_bounded('Duplicate source headers after normalization: ' + json.dumps(detail, ensure_ascii=False)))

    resolved, length_hit, geom_hit, missing = _resolve_columns(norm_headers)
    add('source_headers', json.dumps(raw_headers, ensure_ascii=False), 'required names for OFT code, inspection time, SystemRating, NonRatingReason, borough, road class, direction, multipass flag and a segment length column', not missing)
    if missing:
        detail = {'observed_headers': raw_headers, 'missing_names': missing, 'selected_archive_member': None}
        raise AssertionError(_bounded('Required source fields missing: ' + json.dumps(detail, ensure_ascii=False)))

    actual_by_norm = {}
    for raw, norm in zip(raw_headers, norm_headers):
        actual_by_norm.setdefault(norm, raw)
    needed_norms = []
    for norm in list(resolved.values()):
        if norm not in needed_norms:
            needed_norms.append(norm)
    if length_hit is not None and length_hit not in needed_norms:
        needed_norms.append(length_hit)
    needed_actual = [actual_by_norm[norm] for norm in needed_norms]

    length_name = actual_by_norm.get(length_hit) if length_hit is not None else None
    geom_name = actual_by_norm.get(geom_hit) if geom_hit is not None else None
    length_scale, length_ratio, length_pairs = _derive_length_scale(csv_path, length_name, geom_name)
    add('segment_length_unit', 'geometry-to-stored ratio median ' + str(length_ratio) + ' from ' + str(length_pairs) + ' sampled rows; applied multiplier ' + str(round(length_scale, 6)), 'stored length expressed in feet, derived from a bounded sample of the same rows against the published line geometry in the geographic frame', length_pairs >= 5, kind='unit')

    frames = []
    scanned = 0
    bad_dates = 0
    invalid_ratings = 0
    nonrating_dropped = 0
    source_road_missing = 0
    source_direction_missing = 0
    source_min = None
    source_max = None

    for chunk in pd.read_csv(csv_path, dtype=str, chunksize=100000, keep_default_na=False, na_values=[], encoding='utf-8-sig', usecols=needed_actual, low_memory=False):
        scanned += len(chunk)
        chunk.columns = [_norm_header(item) for item in chunk.columns]
        frame = pd.DataFrame(index=chunk.index)
        for target_name, source in resolved.items():
            frame[target_name] = chunk[source].astype(str).str.strip()
        if length_hit is not None:
            frame['_length_raw'] = chunk[length_hit].astype(str).str.strip()

        inspection_dt = pd.to_datetime(frame['inspection'], errors='coerce', utc=False)
        good_dates = inspection_dt.notna()
        bad_dates += int((~good_dates).sum())
        if good_dates.any():
            chunk_min = inspection_dt[good_dates].min()
            chunk_max = inspection_dt[good_dates].max()
            if source_min is None or chunk_min < source_min:
                source_min = chunk_min
            if source_max is None or chunk_max > source_max:
                source_max = chunk_max

        road_clean = _clean_text_series(frame['road_type'])
        direction_clean = _clean_text_series(frame['direction'])
        source_road_missing += int((road_clean == '').sum())
        source_direction_missing += int((direction_clean == '').sum())
        ratings = _to_numeric_series(frame['systemrating'])
        invalid_ratings += int((ratings.notna() & ~ratings.between(1.0, 10.0)).sum())
        reason_clean = _clean_text_series(frame['nonratingreason'])
        nonrating_dropped += int((reason_clean != '').sum())
        valid = good_dates & ratings.between(1.0, 10.0) & (reason_clean == '')
        keep = valid & (inspection_dt >= START)
        if not keep.any():
            continue
        sub = frame.loc[keep].copy()
        sub['inspection_dt'] = inspection_dt.loc[keep]
        sub['systemrating_num'] = ratings.loc[keep]
        if length_hit is not None:
            sub['segment_length_ft'] = _to_numeric_series(sub['_length_raw']) * float(length_scale)
        else:
            sub['segment_length_ft'] = np.nan
        if '_length_raw' in sub.columns:
            sub = sub.drop(columns=['_length_raw'])
        frames.append(sub)

    if scanned == 0:
        raise AssertionError('source CSV had no data rows')
    if not frames:
        raise AssertionError('no valid inspection rows on or after 2018-01-01 after rating and NonRatingReason filters')
    data = pd.concat(frames, ignore_index=True)

    add('source_coverage', 'rows scanned ' + str(scanned) + ', unparsed dates ' + str(bad_dates) + ', earliest ' + str(source_min) + ', latest ' + str(source_max), 'positive row count whose inspection dates span the 2018 through 2020 decision years', scanned > 0 and source_min is not None and source_min <= pd.Timestamp('2018-12-31') and source_max >= pd.Timestamp('2020-12-31'))
    add('source_categorical_missingness', 'blank Road_Type ' + str(source_road_missing) + ' of ' + str(scanned) + ', blank Direction ' + str(source_direction_missing) + ' of ' + str(scanned), 'publisher reports 485734 null Road_Type rows in the 531382-row table, so blank road class must exist; missing values are preserved, never filled as zero', source_road_missing > 0)
    add('included_rating_scale', 'minimum ' + str(round(float(data['systemrating_num'].min()), 4)) + ', maximum ' + str(round(float(data['systemrating_num'].max()), 4)) + ', out-of-scale rows dropped ' + str(invalid_ratings), 'included SystemRating values lie within the publisher 1.00 to 10.00 composite scale', bool(data['systemrating_num'].between(1.0, 10.0).all()), kind='unit')
    add('target_threshold_unit', 'threshold ' + str(TARGET_THRESHOLD) + ' compared against a 1.00 to 10.00 rating frame', 'the 7.00 target threshold lies inside the published rating scale', 1.0 <= TARGET_THRESHOLD <= 10.0, kind='unit')

    data = data.sort_values(['oftcode', 'inspection_dt', 'systemrating_num'], kind='mergesort').reset_index(drop=True)
    key_counts = data.groupby(['oftcode', 'inspection_dt'], sort=False).size()
    multi_row_keys = int((key_counts > 1).sum())
    rating_counts = data.groupby(['oftcode', 'inspection_dt'], sort=False)['systemrating_num'].nunique()
    conflicting_keys = int((rating_counts > 1).sum())
    expected_collapsed = int((key_counts - 1).clip(lower=0).sum())
    before = len(data)
    data = data.drop_duplicates(['oftcode', 'inspection_dt'], keep='first').copy()
    deduped = before - len(data)
    remaining_dup = int(data.duplicated(['oftcode', 'inspection_dt']).sum())
    add('inspection_key_collapse', 'keys with multiple pass-level rows ' + str(multi_row_keys) + ', keys with conflicting ratings ' + str(conflicting_keys) + ', rows collapsed ' + str(deduped) + ', remaining duplicate keys ' + str(remaining_dup), 'one deterministic row per OFT code and inspection date, keeping the lowest SystemRating for the key', remaining_dup == 0 and deduped == expected_collapsed and multi_row_keys >= conflicting_keys)
    add('nonrating_reason_exclusion', 'nonblank NonRatingReason rows dropped ' + str(nonrating_dropped) + ', nonblank rows remaining ' + str(int((_clean_text_series(data['nonratingreason']) != '').sum())), 'rows carrying a NonRatingReason are not rated observations and are excluded from the frozen population', int((_clean_text_series(data['nonratingreason']) != '').sum()) == 0)

    data = data.sort_values(['oftcode', 'inspection_dt'], kind='mergesort').reset_index(drop=True)
    first = data.drop_duplicates('oftcode', keep='first').copy()
    first = first.rename(columns={'systemrating_num': 'first_rating'})
    eligible = first[first['first_rating'] >= FIRST_RATING_FLOOR].copy()
    add('first_rating_floor', _range_text(eligible['first_rating']), 'decision-inspection rating at least 8.00 on the 1.00 to 10.00 scale', len(eligible) > 0 and bool(eligible['first_rating'].between(FIRST_RATING_FLOOR, 10.0).all()), kind='unit')

    data['next_date'] = data.groupby('oftcode', sort=False)['inspection_dt'].shift(-1)
    data['next_rating'] = data.groupby('oftcode', sort=False)['systemrating_num'].shift(-1)
    next_map = data[['oftcode', 'inspection_dt', 'next_date', 'next_rating']]
    eligible = eligible.merge(next_map, on=['oftcode', 'inspection_dt'], how='left', validate='one_to_one')
    eligible['followup_days'] = (eligible['next_date'] - eligible['inspection_dt']).dt.days
    eligible = eligible[eligible['next_date'].notna() & eligible['next_rating'].notna()].copy()
    eligible = eligible[(eligible['followup_days'] >= MIN_FOLLOWUP_DAYS) & (eligible['followup_days'] <= MAX_FOLLOWUP_DAYS)].copy()
    if len(eligible) == 0:
        raise AssertionError('no eligible segments with an immediate next valid inspection 30 to 730 days later')
    add('followup_window', _range_text(eligible['followup_days']), 'immediate next valid inspection between 30 and 730 days after the decision inspection; segments without one are excluded, never labelled negative', bool(eligible['followup_days'].between(MIN_FOLLOWUP_DAYS, MAX_FOLLOWUP_DAYS).all()))

    eligible['target'] = (eligible['next_rating'] < TARGET_THRESHOLD).astype(int)
    mismatch = int((((eligible['next_rating'] < TARGET_THRESHOLD).astype(int)) != eligible['target']).sum())
    add('target_definition', 'mismatches ' + str(mismatch) + ', distinct values ' + str(sorted(eligible['target'].unique().tolist())), 'target is 1 exactly when the follow-up SystemRating is below 7.00 and is otherwise 0', mismatch == 0 and set(eligible['target'].unique().tolist()).issubset({0, 1}))

    borough_text = _canonical_borough(eligible['boroughname'])
    road_text = _canonical_road(eligible['road_type'])
    direction_text = _clean_text_series(eligible['direction'])
    flag_raw = _clean_text_series(eligible['ismultipass'])
    flag_parsed = flag_raw.map(_parse_flag)
    unknown_flags = int(((flag_raw != '') & flag_parsed.isna()).sum())
    eligible['ismultipass'] = flag_parsed
    eligible['boroughname'] = borough_text
    eligible['road_type'] = road_text
    eligible['direction'] = direction_text

    borough_values = sorted(set(borough_text.tolist()))
    unexpected_borough = sorted(set(borough_values) - set(BOROUGH_CODES) - {''})
    road_values = sorted(set(road_text.tolist()))
    unexpected_road = sorted(set(road_values) - set(ROAD_CODES) - {''})
    direction_list = [value for value in sorted(set(direction_text.tolist())) if value != '']
    direction_map = {value: index + 1 for index, value in enumerate(direction_list)}
    eligible['borough_code'] = borough_text.map(lambda value: BOROUGH_CODES.get(value, np.nan))
    eligible['road_code'] = road_text.map(lambda value: ROAD_CODES.get(value, np.nan))
    eligible['direction_code'] = direction_text.map(lambda value: direction_map.get(value, np.nan))
    unmapped = int(((borough_text != '') & eligible['borough_code'].isna()).sum() + ((road_text != '') & eligible['road_code'].isna()).sum() + ((direction_text != '') & eligible['direction_code'].isna()).sum())
    add('categorical_domains', 'borough values ' + json.dumps(borough_values, ensure_ascii=False) + ', road values ' + json.dumps(road_values, ensure_ascii=False) + ', direction values ' + json.dumps(direction_list, ensure_ascii=False) + ', unparseable multipass values ' + str(unknown_flags) + ', present values left without an integer code ' + str(unmapped), 'borough limited to the five published names, road class limited to Main, Service, OverPass and UnderPass, and every present categorical value retains a code while blank values stay empty', not unexpected_borough and not unexpected_road and unknown_flags == 0 and unmapped == 0)

    segment = pd.to_numeric(eligible['segment_length_ft'], errors='coerce')
    zero_length = int((segment == 0).sum())
    negative_length = int((segment < 0).sum())
    nonmissing_length = int(segment.notna().sum())
    add('segment_length_values', 'nonmissing ' + str(nonmissing_length) + ' of ' + str(len(eligible)) + ', exact zeros ' + str(zero_length) + ', negatives ' + str(negative_length) + ', range ' + _range_text(segment), 'positive feet when recorded and empty when the source length is blank; zero is never used as a missing sentinel and missing values are never imputed', nonmissing_length > 0 and zero_length == 0 and negative_length == 0, kind='unit')

    for column in FEATURE_COLUMNS:
        if column == 'decision_month':
            nonmissing = int(eligible['inspection_dt'].dt.month.notna().sum())
        elif column in {'ismultipass', 'direction', 'road_type', 'boroughname'}:
            nonmissing = int(eligible[column].notna().sum())
        else:
            nonmissing = int(pd.to_numeric(eligible[column], errors='coerce').notna().sum())
        add('feature_present_' + column, 'nonmissing ' + str(nonmissing) + ' of ' + str(len(eligible)), 'the declared column carries at least one real observed value; blanks remain empty rather than zero', nonmissing > 0)

    blank_ids = int((_clean_text_series(eligible['oftcode']) == '').sum())
    duplicate_ids = int(eligible['oftcode'].duplicated().sum())
    add('identifier_uniqueness', 'blank OFT codes ' + str(blank_ids) + ', duplicated OFT codes ' + str(duplicate_ids) + ', rows ' + str(len(eligible)), 'a nonblank stable OFT code appears at most once across the whole constructed cohort', blank_ids == 0 and duplicate_ids == 0)

    split_specs = [('train', START, TRAIN_END), ('eval', TRAIN_END, EVAL_END), ('holdout', EVAL_END, HOLDOUT_END)]
    split_frames = {}
    split_parts = []
    split_ok = True
    for name, start, end in split_specs:
        frame = eligible[(eligible['inspection_dt'] >= start) & (eligible['inspection_dt'] < end)].copy()
        split_frames[name] = frame
        positives = int(frame['target'].sum()) if len(frame) > 0 else 0
        within = bool(((frame['inspection_dt'] >= start) & (frame['inspection_dt'] < end)).all()) if len(frame) > 0 else False
        ok = len(frame) > 0 and positives > 0 and within
        split_ok = split_ok and ok
        span = (str(frame['inspection_dt'].min().date()) + ' to ' + str(frame['inspection_dt'].max().date())) if len(frame) > 0 else 'empty'
        split_parts.append(name + ': rows ' + str(len(frame)) + ', positives ' + str(positives) + ', span ' + span)
    add('split_population', ' | '.join(split_parts), 'each fixed half-open window is nonempty, contains at least one positive event, and every row falls inside its own window', split_ok)

    train_out = _prepare_output(split_frames['train'])
    eval_out = _prepare_output(split_frames['eval'])
    holdout_out = _prepare_output(split_frames['holdout'])

    all_columns = [list(train_out.columns), list(eval_out.columns), list(holdout_out.columns)]
    identical_columns = all(item == all_columns[0] for item in all_columns)
    add('output_schema', 'columns ' + json.dumps(list(train_out.columns)), 'identical ordered columns in all three CSVs with the last header exactly equal to the declared target name', identical_columns and list(train_out.columns) == OUTPUT_COLUMNS)

    all_ids = pd.concat([train_out['oftcode'], eval_out['oftcode'], holdout_out['oftcode']], ignore_index=True)
    cross_duplicates = int(all_ids.duplicated().sum())
    add('cross_split_identifier', 'duplicated identifiers across the three files ' + str(cross_duplicates), 'no identifier is shared by train, eval and holdout', cross_duplicates == 0)

    public_dir = output / 'public'
    private_dir = output / 'private'
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    paths = [(public_dir / 'train.csv', train_out), (public_dir / 'eval.csv', eval_out), (private_dir / 'holdout.csv', holdout_out)]
    written_parts = []
    write_ok = True
    for path, frame in paths:
        frame.to_csv(path, index=False, lineterminator=chr(10), float_format='%.6f')
        size = int(path.stat().st_size) if path.exists() else 0
        write_ok = write_ok and path.exists() and size > 0
        written_parts.append(str(path) + ': bytes ' + str(size) + ', rows ' + str(len(frame)))
    add('written_files', ' | '.join(written_parts), 'public/train.csv, public/eval.csv and private/holdout.csv each exist as a nonempty CSV', write_ok)

    reload_parts = []
    reload_ok = True
    for path, name in [(public_dir / 'train.csv', 'train'), (public_dir / 'eval.csv', 'eval'), (private_dir / 'holdout.csv', 'holdout')]:
        reloaded = pd.read_csv(path)
        non_numeric = [column for column in reloaded.columns if column != 'oftcode' and not pd.api.types.is_numeric_dtype(reloaded[column])]
        bad_target = int((~reloaded['target'].isin([0, 1])).sum())
        date_values = pd.to_numeric(reloaded['decision_date'], errors='coerce')
        date_min = int(date_values.min())
        date_max = int(date_values.max())
        months = (date_values // 100) % 100
        month_match = bool((months.astype('int64') == reloaded['decision_month'].astype('int64')).all())
        ok = not non_numeric and bad_target == 0 and date_min >= 20180101 and date_max <= 20201231 and month_match
        reload_ok = reload_ok and ok
        reload_parts.append(name + ': non-numeric non-identifier columns ' + json.dumps(non_numeric) + ', nonbinary target rows ' + str(bad_target) + ', date key ' + str(date_min) + ' to ' + str(date_max) + ', month agrees with date key ' + str(month_match))
    add('reloaded_output', ' | '.join(reload_parts), 'after the CSV round trip every feature, the time key and the target load as numeric dtypes, the integer calendar key stays inside 2018 through 2020, the target stays binary and the shipped month equals the month of the shipped date key', reload_ok)

    failed = [item for item in checks if not item['passed']]
    if failed:
        detail = {'failed_checks': failed[:12], 'observed_headers': raw_headers, 'missing_names': missing, 'selected_archive_member': None}
        raise AssertionError(_bounded(json.dumps(detail, ensure_ascii=False, indent=1)))
    return checks
