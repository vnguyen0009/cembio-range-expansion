#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   fluo_composition.py
@Time    :   2026/10/21
@Author  :   Vy Nguyen
@Desc    :   Corrected mClover / mScarlet signal of two-species colonies, per 40 um ring and in the self pairings'
             demixed sectors. Corrections as in 1.13.3 / 1.14.2 / 1.15.4, from 1.10.3's outputs. Used by 1.21 (builds
             the caches) and 3.02.2 (composite images).
'''

import os
import json
import ntpath

import cv2
import numpy as np
import pandas as pd
import tifffile


class FluoCorrections:
    """
    1.10.3 corrections for the cropped images of `experiments`: per-image background (median of the agar 130-400 um
    outside all mask objects; the experiment's per-time value as fallback) and per-time bleed-through ratios from
    single-colour controls (all-time fallback). Colony masks: the manual annotation where
    all_tracking_manual_annotations.csv marks the image 'annotated' (slice 1), else segmentation/colony (slice 0).
    Read-only after construction (except the `notes` list), so it is safe to share between threads.
    """

    def __init__(self, data_dir, manifest_in, experiments, ref_dir='references'):
        bg = pd.read_csv(os.path.join(data_dir, 'data', 'interim', 'range_expansions', 'range_expansion_bg_intensity_per_image.csv'))
        bg = bg[bg['experiment'].isin(experiments)]
        self.bg_img = {(e, ntpath.basename(f)): v for e, f, v in
                       zip(bg['experiment'], bg['filename'], bg[[f'chan{c}_ring_p50' for c in range(3)]].to_numpy(float))}
        load = lambda f: json.load(open(os.path.join(ref_dir, f)))
        self.bg_t = load('range_expansion_bg_intensity_per_time.json')
        self.ratio_t = load('range_expansion_auto_fluo_ratio_per_time.json')
        self.ratio_all = load('range_expansion_auto_fluo_ratio_all_time.json')
        annot = pd.read_csv(os.path.join(data_dir, 'data', 'interim', 'range_expansions', 'colony segmentation',
                                         'manual annotation', 'all_tracking_manual_annotations.csv'))
        annot = annot[annot['status'] == 'annotated']
        self.annotated = {(e, os.path.basename(f)): os.path.join(data_dir, o)
                          for e, f, o in zip(annot['experiment'], annot['filename'], annot['output_file'])}
        with open(manifest_in) as fh:
            self.manifest = json.load(fh)
        self.notes = []   # (experiment, file, note): background fallbacks

    def colony_pixels(self, e, fn):
        # largest colony in the colony mask (holes filled) and its centroid
        p = self.annotated.get((e, fn))
        path, idx = (p, 1) if p is not None else (os.path.join(self.manifest[e]['base_dir'], 'segmentation', 'colony', fn), 0)
        m = tifffile.imread(path)
        m = (m[idx] > 0) if m.ndim == 3 else (m > 0)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        full = np.zeros(m.shape, np.uint8)
        cv2.drawContours(full, [max(cs, key=cv2.contourArea)], -1, 1, -1)
        mo = cv2.moments(full)
        return full.astype(bool), mo['m10'] / mo['m00'], mo['m01'] / mo['m00']

    def background(self, e, fn, t):
        # brightfield, mClover, mScarlet background of one image: its ring median, else the per-time value
        v = self.bg_img.get((e, fn), np.full(3, np.nan))
        if not np.isfinite(v).all():
            ft = self.bg_t.get(e, {}).get(str(t), {})
            v = np.array([v[c] if np.isfinite(v[c]) else float(ft.get(str(c), np.nan)) for c in range(3)])
            self.notes.append((e, fn, 'bg_per_time_fallback'))
        return v

    def bleed_ratio(self, e, strain, t, chan):
        # ratio of one strain's signal into another channel (per time, else all-time; 0 without a control)
        r = self.ratio_t.get(e, {}).get(strain, {}).get(str(t)) or self.ratio_all.get(e, {}).get(strain)
        return max(float(r.get(str(chan), 0.0)), 0.0) if r else 0.0

    def colony(self, e, sample, t):
        """
        One two-species colony, per colony pixel: G (mClover) and R (mScarlet) background-subtracted and unmixed
        (observed = ratio matrix x strain signal; not clipped, so ring sums stay unbiased), brightfield OD, distance
        from the centroid (um), distance from the local colony edge (um), unsaturated flag, and the pixel coordinates.
        """
        fn = f"{sample}_T={t}.tif"
        man = self.manifest[e]
        img = tifffile.imread(os.path.join(man['base_dir'], 'cropped', fn))
        colony, cx, cy = self.colony_pixels(e, fn)
        bg = self.background(e, fn, t)
        s1, s2 = sample.split(' x ')
        a, b = self.bleed_ratio(e, s2, t, 1), self.bleed_ratio(e, s1, t, 2)   # mScarlet strain into mClover channel, and the reverse
        yy, xx = np.nonzero(colony)
        edge_um = cv2.distanceTransform(colony.astype(np.uint8), cv2.DIST_L2, 5)[yy, xx] * man['pixelsize_um']
        raw = img[:3, yy, xx].astype(np.float64)
        g, r = raw[1] - bg[1], raw[2] - bg[2]
        return {'G': (g - a * r) / (1 - a * b), 'R': (r - b * g) / (1 - a * b), 'OD': -np.log10(np.clip(raw[0], 1, None) / bg[0]),
                'r_um': np.hypot(xx - cx, yy - cy) * man['pixelsize_um'], 'edge_um': edge_um, 'unsat': (raw[1] < 65535) & (raw[2] < 65535),
                'bg': bg, 'a': a, 'b': b, 'yy': yy, 'xx': xx, 'cx': cx, 'cy': cy, 'shape': colony.shape}


def ring_sums(c, bin_um, edge_exclude_um=None):
    # per bin_um ring of one colony (FluoCorrections.colony): summed G and R over unsaturated pixels, pixel count, saturated
    # share; with edge_exclude_um, pixels closer than that to the local colony edge are left out (n_px counts the rest)
    bins, u = (c['r_um'] // bin_um).astype(int), c['unsat']
    nb = bins.max() + 1
    if edge_exclude_um:
        keep = c['edge_um'] >= edge_exclude_um
        bins, u = bins[keep], u[keep]
        c = {**c, 'G': c['G'][keep], 'R': c['R'][keep]}
    n = np.bincount(bins, minlength=nb)
    return pd.DataFrame({'radius_bin': np.arange(nb), 'G': np.bincount(bins, np.where(u, c['G'], 0), nb),
                         'R': np.bincount(bins, np.where(u, c['R'], 0), nb), 'n_px': n,
                         'sat_frac': 1 - np.bincount(bins, u, nb) / np.maximum(n, 1),
                         'bg_G': c['bg'][1], 'bg_R': c['bg'][2], 'bleed_mscarlet_into_G': c['a'], 'bleed_mclover_into_R': c['b']})


def sector_stats(c, band_um, min_radius_um, od_min, tail_pct, min_px, edge_exclude_um=None):
    """
    Sector brightness of one self pairing: candidate pixels in the outer band_um (from the colony's 99.5th-percentile
    radius), r >= min_radius_um, OD > od_min, unsaturated, G and R > 0; the tail_pct % lowest log(G/R) are mScarlet
    sectors, the highest mClover sectors. Median R and R/OD in the mScarlet sectors, G and G/OD in the mClover sectors;
    None with fewer than min_px candidates. With edge_exclude_um, pixels closer than that to the local edge are not candidates.
    """
    G, R, OD, r = c['G'], c['R'], c['OD'], c['r_um']
    ok = c['unsat'] & (np.percentile(r, 99.5) - r < band_um) & (r >= min_radius_um) & (OD > od_min) & (G > 0) & (R > 0)
    if edge_exclude_um:
        ok &= c['edge_um'] >= edge_exclude_um
    if ok.sum() < min_px:
        return None
    G, R, OD = G[ok], R[ok], OD[ok]
    lr = np.log(G / R)
    red, green = lr <= np.percentile(lr, tail_pct), lr >= np.percentile(lr, 100 - tail_pct)
    return {'n_px': int(ok.sum()), 'R_sector': float(np.median(R[red])), 'G_sector': float(np.median(G[green])),
            'R_per_od_sector': float(np.median(R[red] / OD[red])), 'G_per_od_sector': float(np.median(G[green] / OD[green]))}
