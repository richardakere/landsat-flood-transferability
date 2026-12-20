#!/usr/bin/env python3
"""AKERE V4 exploratory retrospective WorldPop/IOM spatial impact association.

Uses 2019-representative WorldPop population COUNTS on the native 3-arcsec grid.
Samples five frozen V4 in-domain susceptibility maps by native cell centre
(nearest resampling through WarpedVRT). Does not sum/resample population counts.
In-domain maps use 2000-2024 data and training geography; this is NOT independent
validation or a prospective 2022 impact forecast.
"""
import argparse
import csv
import difflib
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds
from scipy.stats import rankdata, spearmanr

BASE = Path('/data/workzone/akere/Project')
POP = BASE / 'external_data/worldpop_nga_v2/NGA_population_v2_0_gridded.tif'
ADMIN = BASE / 'admin/nga_admin2.shp'
MAPS = BASE / 'results_external_impact_v4'
IOM = BASE / 'iom_validation'
OUT = MAPS / 'lga_association'
SEEDS = [42, 123, 456, 789, 2024]
ZONES = ['Kogi', 'Anambra', 'Borno']
EPSG = {'Kogi': 32632, 'Anambra': 32632, 'Borno': 32633}
ALIAS = {'maidugurimc': 'maiduguri',
         'maidugurimetropolitancouncil': 'maiduguri'}
EXCLUDE_PRIMARY = {('Anambra', 'onitshanorth'):
                   'IOM says affected people at this host LGA came from Anambra West'}
MIN_AREA_COVERAGE = 0.70
MIN_POP_COVERAGE = 0.70
NODATA = -9999.0


def norm(name):
    k = re.sub(r'[^a-z]', '', str(name).casefold())
    return ALIAS.get(k, k)


def load_iom_and_admin(zones):
    admin = gpd.read_file(ADMIN)
    assert admin.crs is not None, 'Admin CRS undefined'
    needed = {'adm1_name', 'adm2_name', 'geometry'}
    assert needed.issubset(admin.columns), 'Admin columns missing'
    admin = admin.to_crs('EPSG:4326')
    matches = {}
    for zone in zones:
        units = admin.loc[admin['adm1_name'].astype(str).str.casefold() == zone.casefold()]
        lookup = {}
        for _, row in units.iterrows():
            key = norm(row['adm2_name'])
            if key in lookup:
                raise ValueError(f'{zone}: ambiguous normalized admin LGA {key}')
            lookup[key] = row
        iom = pd.read_csv(IOM / f'iom_{zone.lower()}_2022.csv')
        if not {'lga', 'affected'}.issubset(iom.columns):
            raise ValueError(f'{zone}: IOM missing lga/affected columns')
        if iom['lga'].map(norm).duplicated().any():
            raise ValueError(f'{zone}: duplicate normalized IOM names')
        match_rows = []
        for _, ir in iom.iterrows():
            key = norm(ir['lga'])
            if key not in lookup:
                guesses = difflib.get_close_matches(key, list(lookup), n=3)
                raise ValueError(f'UNMATCHED {zone}: {ir["lga"]!r}, near={guesses}. '
                                 'Correct aliases or admin source BEFORE running.')
            affected = pd.to_numeric(ir['affected'], errors='coerce')
            if not np.isfinite(affected) or affected < 0:
                raise ValueError(f'{zone} {ir["lga"]}: invalid IOM affected')
            ar = lookup[key]
            if ar.geometry is None or ar.geometry.is_empty:
                raise ValueError(f'{zone} {ir["lga"]}: empty geometry')
            match_rows.append({'zone': zone, 'lga': str(ir['lga']),
                               'admin_lga': str(ar['adm2_name']),
                               'lga_norm': key, 'affected': float(affected),
                               'geometry': ar.geometry,
                               'host_exclusion': EXCLUDE_PRIMARY.get((zone, key), '')})
        matches[zone] = match_rows
        print(f'{zone}: exact/aliased IOM↔admin matches {len(match_rows)}/{len(iom)}; '
              f'IOM count total {iom.affected.sum():,.0f}', flush=True)
    return matches


def bound_window(ds, geom):
    raw = from_bounds(*geom.bounds, transform=ds.transform)
    c0 = max(0, math.floor(raw.col_off))
    c1 = min(ds.width, math.ceil(raw.col_off + raw.width))
    r0 = max(0, math.floor(raw.row_off))
    r1 = min(ds.height, math.ceil(raw.row_off + raw.height))
    if c1 <= c0 or r1 <= r0:
        raise ValueError('LGA polygon is outside WorldPop raster')
    return r0, r1, c0, c1


def geographic_row_areas(transform, start_row, n_rows):
    """Area (m^2) of each WGS84 pixel row on a spherical Earth."""
    rows = start_row + np.arange(n_rows, dtype=np.float64)
    lat_center = transform.f + (rows + 0.5) * transform.e
    h = abs(transform.e) / 2
    lower = np.deg2rad(lat_center - h)
    upper = np.deg2rad(lat_center + h)
    return (6371008.8 ** 2 * np.deg2rad(abs(transform.a))
            * (np.sin(upper) - np.sin(lower)))


def aggregate_lga(item, population, vrts, mean_vrt, chunk_rows):
    r0, r1, c0, c1 = bound_window(population, item['geometry'])
    vals = np.zeros(len(SEEDS) + 1, dtype=np.float64)
    above = np.zeros(len(SEEDS) + 1, dtype=np.float64)
    pop_all, pop_covered = 0., 0.
    area_all, area_covered = 0., 0.
    n_lga_cells, n_model_cells = 0, 0
    for row in range(r0, r1, chunk_rows):
        h = min(chunk_rows, r1 - row)
        window = Window(c0, row, c1-c0, h)
        inside = geometry_mask([item['geometry']], out_shape=(h, c1-c0),
                               transform=population.window_transform(window),
                               invert=True, all_touched=False)
        if not inside.any():
            continue
        population_ma = population.read(1, window=window, masked=True)
        pop_raw = np.asarray(np.ma.filled(population_ma, np.nan), dtype=np.float64)
        # WorldPop marks unsettled pixels as NA. This treats them as zero,
        # conditional on this LGA being within WorldPop's Nigerian coverage.
        pop = np.where(np.isfinite(pop_raw) & (pop_raw >= 0), pop_raw, 0.)
        score_layers = []
        for vrt in vrts + [mean_vrt]:
            score = vrt.read(1, window=window, masked=True)
            score_layers.append(np.asarray(np.ma.filled(score, np.nan), dtype=np.float32))
        score = np.stack(score_layers, axis=0)
        valid = np.all(np.isfinite(score) & (score >= 0) & (score <= 1), axis=0)
        covered = inside & valid
        areas = geographic_row_areas(population.transform, row, h)
        area_all += float(np.dot(areas, inside.sum(axis=1)))
        area_covered += float(np.dot(areas, covered.sum(axis=1)))
        n_lga_cells += int(inside.sum())
        n_model_cells += int(covered.sum())
        pop_all += float(pop[inside].sum(dtype=np.float64))
        if covered.any():
            p = pop[covered]
            s = score[:, covered].astype(np.float64, copy=False)
            pop_covered += float(p.sum(dtype=np.float64))
            vals += np.einsum('ij,j->i', s, p)
            above += np.einsum('ij,j->i', s >= 0.5, p)
            # Validate alignment of the separately written ensemble mean map.
            if not np.allclose(s[-1], s[:-1].mean(axis=0), rtol=1e-5, atol=2e-6):
                raise RuntimeError(f'{item["zone"]} {item["lga"]}: mean map is not seed mean')
    if area_all <= 0 or n_lga_cells <= 0:
        raise RuntimeError(f'{item["zone"]} {item["lga"]}: no WorldPop-grid coverage')
    area_fraction = area_covered / area_all
    pop_fraction = pop_covered / pop_all if pop_all > 0 else float('nan')
    result = {k: v for k, v in item.items() if k != 'geometry'}
    result.update(pop_lga_total=pop_all, pop_model_covered=pop_covered,
                  area_lga_grid_km2=area_all/1e6, area_model_covered_km2=area_covered/1e6,
                  area_coverage=area_fraction, pop_coverage=pop_fraction,
                  worldpop_lga_cells=n_lga_cells, model_covered_cells=n_model_cells)
    for j, seed in enumerate(SEEDS):
        result[f'exp_seed{seed}'] = float(vals[j])
        result[f'exp_gt05_seed{seed}'] = float(above[j])
    result['exp_ensemble'] = float(vals[-1])
    result['exp_gt05_ensemble'] = float(above[-1])
    result['include_primary'] = bool(area_fraction >= MIN_AREA_COVERAGE and
                                     np.isfinite(pop_fraction) and
                                     pop_fraction >= MIN_POP_COVERAGE and
                                     not item['host_exclusion'])
    exclusions = []
    if area_fraction < MIN_AREA_COVERAGE:
        exclusions.append('model_area_coverage_lt_70pct')
    if not np.isfinite(pop_fraction) or pop_fraction < MIN_POP_COVERAGE:
        exclusions.append('model_population_coverage_lt_70pct')
    if item['host_exclusion']:
        exclusions.append('affected_population_host_lga')
    result['primary_exclusion'] = ';'.join(exclusions)
    return result


def run_zone(zone, items, chunk_rows=256, smoke=0):
    print(f'\n=== {zone}: WorldPop native-grid aggregation ===', flush=True)
    with ExitStack() as stack:
        pop = stack.enter_context(rasterio.open(POP))
        if pop.crs.to_epsg() != 4326 or pop.count != 1:
            raise RuntimeError('Wrong WorldPop raster; EPSG:4326 and 1 band required')
        srcs, vrts = [], []
        for seed in SEEDS:
            ds = stack.enter_context(rasterio.open(MAPS/zone/f'susceptibility_seed{seed}.tif'))
            srcs.append(ds)
        mean_ds = stack.enter_context(rasterio.open(MAPS/zone/'susceptibility_mean.tif'))
        for ds in srcs + [mean_ds]:
            if ds.crs.to_epsg() != EPSG[zone] or ds.count != 1:
                raise RuntimeError(f'{zone}: invalid susceptibility CRS/count: {ds.name}')
            if ds.shape != srcs[0].shape or ds.transform != srcs[0].transform:
                raise RuntimeError(f'{zone}: map grid mismatch: {ds.name}')
            if ds.nodata is None:
                raise RuntimeError(f'{zone}: nodata undefined: {ds.name}')
            vrt = stack.enter_context(WarpedVRT(
                ds, crs=pop.crs, transform=pop.transform,
                width=pop.width, height=pop.height,
                nodata=NODATA, resampling=Resampling.nearest))
            vrts.append(vrt)
        chosen = items[:smoke] if smoke else items
        output = []
        for i, item in enumerate(chosen, 1):
            result = aggregate_lga(item, pop, vrts[:len(SEEDS)], vrts[-1], chunk_rows)
            output.append(result)
            print(f'{zone} {i:02d}/{len(chosen):02d} {item["lga"]:22s} '
                  f'area_cov={result["area_coverage"]:.3f} '
                  f'pop_cov={result["pop_coverage"]:.3f} '
                  f'pop_cov_n={result["pop_model_covered"]:,.0f} '
                  f'include={result["include_primary"]}', flush=True)
        return output


def rank_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 4 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float('nan')
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return float('nan')
    return float(spearmanr(x, y).statistic)


def permutation_p(x, y, repeats=4999, seed=2026):
    observed = rank_corr(x, y)
    if not np.isfinite(observed):
        return None
    xr = rankdata(np.asarray(x, dtype=float))
    yr = rankdata(np.asarray(y, dtype=float))
    xr = xr-xr.mean(); yr = yr-yr.mean()
    denom = np.sqrt(np.dot(xr, xr)*np.dot(yr, yr))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(repeats):
        perm = rng.permutation(yr)
        val = np.dot(xr, perm)/denom
        count += (abs(val) >= abs(observed)-1e-12)
    return float((count+1)/(repeats+1))


def bootstrap_delta_ci(pop, score, y, repeats=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(pop)
    delta = []
    for _ in range(repeats):
        ix = rng.integers(0, n, size=n)
        a = rank_corr(pop[ix], y[ix])
        b = rank_corr(score[ix], y[ix])
        if np.isfinite(a) and np.isfinite(b):
            delta.append(b-a)
    if len(delta) < 500:
        return [None, None], len(delta)
    return [float(z) for z in np.percentile(delta, [2.5, 97.5])], len(delta)


def analyze(rows, repeats=4999, boot=2000):
    out = {'protocol': {
        'analysis': 'exploratory retrospective spatial impact association, not independent validation',
        'population': 'WorldPop Nigeria v2.0, approximately 2019 population counts/native pixel',
        'scores': 'frozen five in-domain 2000–2024 CNN-LSTM maps; no rescaling',
        'assignment': 'nearest susceptibility score at native WorldPop pixel centre; native pop counts summed',
        'primary_subset': 'area coverage >=70%, population coverage >=70%; exclude Onitsha North host LGA',
        'statistics': 'within-zone Spearman; 4999-permutation exploratory p; paired LGA bootstrap delta CI',
        'limitations': ['only IOM-assessed affected LGAs (selection bias)',
                        '2019 population vs 2022 affected vs model using data through 2024',
                        'predicted score is not a calibrated individual flood risk',
                        'spatial autocorrelation may invalidate simple permutation exchangeability',
                        '5 seeds reflect model sensitivity, not spatial sampling uncertainty']},
           'zones': {}}
    df = pd.DataFrame(rows)
    print('\n=== PRIMARY ASSOCIATIONS: IOM-ASSESSED LGAs meeting frozen coverage criteria ===')
    for zi, zone in enumerate(ZONES):
        part = df[(df.zone == zone) & df.include_primary].copy()
        print(f'\n{zone}: {len(part)}/{len(df[df.zone == zone])} LGAs in primary subset')
        if len(part) < 4:
            print('  STOP statistical inference: fewer than 4 eligible LGAs; report only descriptively.')
            out['zones'][zone] = {'n': int(len(part)), 'status': 'insufficient_LGAs'}
            continue
        y = part.affected.to_numpy(float)
        pop = part.pop_model_covered.to_numpy(float)
        predictors = [('population_only', pop),
                      ('susceptibility_weighted_ensemble', part.exp_ensemble.to_numpy(float)),
                      ('population_at_susceptibility_ge_0p5_ensemble',
                       part.exp_gt05_ensemble.to_numpy(float))]
        predictors += [(f'susceptibility_weighted_seed{seed}',
                        part[f'exp_seed{seed}'].to_numpy(float)) for seed in SEEDS]
        base_rho = rank_corr(pop, y)
        stats = {}
        for mi, (name, x) in enumerate(predictors):
            rho = rank_corr(x, y)
            p = permutation_p(x, y, repeats=repeats, seed=2026 + zi*100 + mi)
            stats[name] = {'rho': rho if np.isfinite(rho) else None,
                           'permutation_p_exploratory': p,
                           'delta_vs_population': float(rho-base_rho) if np.isfinite(rho) else None}
            print(f'  {name:46s} rho={rho:+.4f} perm_p={p}')
        ci, n_boot = bootstrap_delta_ci(pop, part.exp_ensemble.to_numpy(float), y,
                                        repeats=boot, seed=5026+zi)
        stats['ensemble_minus_population_bootstrap_lga_ci95'] = ci
        stats['valid_bootstrap_replicates'] = n_boot
        stats['seeds_rho_mean'] = float(np.mean([stats[f'susceptibility_weighted_seed{s}']['rho']
                                                  for s in SEEDS]))
        stats['seeds_rho_sd'] = float(np.std([stats[f'susceptibility_weighted_seed{s}']['rho']
                                               for s in SEEDS], ddof=1))
        out['zones'][zone] = {'n': int(len(part)), 'lgas': part.lga.tolist(),
                              'stats': stats}
        print(f'  Ensemble − population paired-LGA bootstrap 95% CI: {ci} '
              f'({n_boot}/{boot} valid replicates)')
    # Descriptive within-zone percentile ranks; DO NOT report a pooled p-value.
    primary = df[df.include_primary].copy()
    if not primary.empty:
        for col in ['affected', 'pop_model_covered', 'exp_ensemble']:
            primary[f'rankpct_{col}'] = primary.groupby('zone')[col].rank(pct=True)
        out['pooled_descriptive'] = {
            'n': int(len(primary)),
            'included_zones': sorted(primary.zone.unique().tolist()),
            'population_rank_rho': rank_corr(primary.rankpct_pop_model_covered,
                                             primary.rankpct_affected),
            'ensemble_rank_rho': rank_corr(primary.rankpct_exp_ensemble,
                                           primary.rankpct_affected),
            'pooled_p_value': None,
            'warning': 'Descriptive only; pooled LGAs are clustered within 3 zones.'}
        print('\nPooled within-zone percentile ranks (DESCRIPTIVE ONLY):',
              out['pooled_descriptive'])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--zones', default='Kogi,Anambra,Borno')
    p.add_argument('--smoke', type=int, default=0,
                   help='Aggregate first N matched LGAs per zone; do not write results')
    p.add_argument('--chunk-rows', type=int, default=256)
    p.add_argument('--permutations', type=int, default=4999)
    p.add_argument('--bootstraps', type=int, default=2000)
    args = p.parse_args()
    zones = [x.strip() for x in args.zones.split(',') if x.strip()]
    if not zones or any(x not in ZONES for x in zones):
        p.error('Zones must be a nonempty subset of Kogi,Anambra,Borno')
    if args.chunk_rows < 1 or args.smoke < 0:
        p.error('chunk-rows must be positive; smoke must be nonnegative')
    matches = load_iom_and_admin(zones)  # Validate ALL matching BEFORE costly reads.
    all_rows = []
    for zone in zones:
        all_rows.extend(run_zone(zone, matches[zone], args.chunk_rows, args.smoke))
    if args.smoke:
        print('\nSMOKE PASS: native-grid WorldPop + CRS-aware susceptibility sampling. '
              'No CSV/statistical results written.')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(all_rows)
    path = OUT / 'lga_exposure_all_matched_v4.csv'
    raw.to_csv(path, index=False, float_format='%.9g')
    # Preserve excluded rows in the raw LGA-level audit; do not silently drop.
    result = analyze(all_rows, repeats=args.permutations, boot=args.bootstraps)
    result['input_counts'] = {z: len(matches[z]) for z in zones}
    result['output_csv'] = str(path)
    with (OUT / 'association_summary_v4.json').open('w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f'\nSAVED {path}')
    print(f'SAVED {OUT / "association_summary_v4.json"}')
    print('RESULT: ANALYSIS COMPLETE; inspect actual associations before any manuscript claim.')


if __name__ == '__main__':
    main()
