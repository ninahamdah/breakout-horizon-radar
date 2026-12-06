#!/usr/bin/env python3
"""Breakout Horizon Radar — entry "AUG3-stab fixed-config".

Design (team-adopted, BUILD-SPEC 6209; fit protocol locked by the team
validator): a three-way percentile blend over the eligible games of one
snapshot (visits < 25000):

    final = 0.4 * pct(P_cross hazard) + 0.5 * pct(logistic z)
          + 0.1 * pct(v23 score)

- P_cross: damped-geometric crossing model. A log-linear trend is fit to
  log1p(daily_visits[-7:]); its slope is shrunk toward the platform
  growth log(g3)/11 with an empirical-Bayes weight (fixed rho=0.99,
  s0=0.25, tau=0.10, H=8); the last-3 mean is projected 30 days and
  P_cross = Phi((log S - log gap) / sd), gap = 100000 - visits.
- logistic z: L2 logistic regression over a 46-feature stack (the 43
  H85 features plus 3 excess-growth features measured against the
  snapshot's own established games, visits >= 25000). The final fit was
  computed on the 9 labeled breakout practice snapshots only (dead
  weeks never in the fit): stability selection (Meinshausen-Buehlmann,
  B=50 half-subsamples, L1 prox-GD lambda=0.01, seed 20261206,
  keep-frequency >= 0.8) kept 15 of the 46 features; the logistic was
  then refit on the kept features only (gradient descent, 6000
  iterations, lr 0.05, L2=1.0, class weight 5). The fitted parameters
  are embedded below as data (KEPT / W / B / MU / SD).
- v23 score: the team's validated two-track rank-sum design (NEW /
  MATURE tracks, faded-spike drop, isolated-peak penalty).

Dead-week gate (unchanged from v23): platform g3 < 1.08 AND
g77 < 0.07 -> empty list. List lengths by platform g3: quiet 2
(g3 < 1.28), normal 5 (g3 < 1.48), viral 10. Percentiles are strict
positions within the snapshot (ties keep snapshot order), 0 = worst
for the blend components. Output is JSON {"ranked": [...]}.

I/O: reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and
writes the matching *.out file to MAKEFUN_OUTPUT_DIR (default
/output). Any per-file failure yields {"ranked": []} for that file.
Standard library only; deterministic.
"""

import json
import math
import os
import sys

# ------------------------------------------------------------------
# Fitted logistic parameters (data). Feature order of the full
# 46-stack: the 43 H85 features (pf1, pf3, pf7, pfa3, pfa7, pflife,
# proj_g, log_last1, log_mean3, last1_ratio, lg3, lg7, logslope,
# accel, favshare, session, log_days, young, new_track, fade,
# peak_ratio, hz_s, hz_s_res, hz_se, hz_s_nz, m3, log_m3, n_nz,
# first_nz, age_vs_nz, d2, d3, last1_prev, peak_pos, peak_age,
# streak, log_gap, visits_frac, cr_n, cr_g3, cr_max_l3, s_x_days,
# s_x_new) followed by exc_cum, exc_l3, exc_z at 43, 44, 45.
# KEPT indexes into that stack; W/B/MU/SD belong to the kept columns:
#   0 pf1, 3 pfa3, 6 proj_g, 7 log_last1, 8 log_mean3, 14 favshare,
#   15 session, 19 fade, 24 hz_s_nz, 26 log_m3, 31 d3, 32 last1_prev,
#   40 cr_max_l3, 43 exc_cum, 44 exc_l3.
KEPT = [0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44]
W = [0.2023526642622303, 0.25215080824031383, 0.7033516134403786,
     0.28960404987361227, 0.12235761991761597, 0.5963351889732214,
     0.27829354096918124, 0.6970665627784265, 0.9482853785698876,
     0.12235761991761597, -0.48809103089337147, 0.5752281671141167,
     0.5984484572985769, -1.202714770293249, -1.1903838645928708]
B = -4.263518407840408
MU = [-3.350027631997867, -3.3349263976445873, -1.9282426178086092,
      4.728957184117463, 4.704185912890798, 0.5212584891830373,
      1.3809739130434784, 0.6583698169099773, 0.027106233076985124,
      4.704185912890798, 1.0610101165411296, 1.1896149782315795,
      5.822652881184215, 2.797831780755742, 1.1244118132578418]
SD = [1.6650466391239702, 1.6490304099357738, 2.0682013901929004,
      1.5911477070182345, 1.5584126818543456, 0.2967688626340336,
      0.7650484370250651, 0.21494030333910372, 0.09943173352144052,
      1.5584126818543456, 0.4744812372873997, 0.8471655072236561,
      1.5934456579854739, 7.552849274751575, 5.304098698808146]

ELIGIBLE_MAX = 25000
TARGET = 100000


# ------------------------------------------------------------------
# small helpers
def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _percentiles(vals):
    """Strict within-snapshot percentiles: position/(n-1) after a
    stable ascending sort (ties keep snapshot order); 0 = worst."""
    n = len(vals)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: vals[i])
    out = [0.0] * n
    for pos, i in enumerate(order):
        out[i] = pos / (n - 1)
    return out


def _loglin(dv7):
    """Slope / residual sd / slope se of the log-linear fit of
    log1p over the given window (used for the hazard and hz_s_nz)."""
    y = [math.log1p(v) for v in dv7]
    m = len(y)
    if m < 3:
        return 0.0, 0.5, 1.0
    xm = (m - 1) / 2.0
    ym = sum(y) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(y))
    s = sxy / sxx if sxx > 0 else 0.0
    resid = [v - (ym + s * (i - xm)) for i, v in enumerate(y)]
    s_res = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    se = s_res / math.sqrt(sxx) if sxx > 0 else 1.0
    return s, s_res, se


# ------------------------------------------------------------------
# platform aggregates (over ALL games of the snapshot)
def _platform(games):
    f3 = sum(sum((g.get('daily_visits') or [])[:3]) for g in games)
    l3 = sum(sum((g.get('daily_visits') or [])[-3:]) for g in games)
    f7 = sum(sum((g.get('daily_visits') or [])[:7]) for g in games)
    l7 = sum(sum((g.get('daily_visits') or [])[-7:]) for g in games)
    g3 = (l3 / f3) if f3 > 0 else 0.0
    g77 = ((l7 - f7) / f7) if f7 > 0 else 0.0
    return g3, g77


# ------------------------------------------------------------------
# hazard component: P_cross per eligible game
def _p_cross(dv, visits, g_plat):
    n = len(dv)
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    if m3 <= 0:
        return 0.0
    s, s_res, se = _loglin(dv[-7:])
    rho, s0, tau, horizon_h = 0.99, 0.25, 0.10, 8
    w_obs = 1.0 / (se * se + 1e-12)
    w_prior = 1.0 / (tau * tau)
    s_star = (s * w_obs + g_plat * w_prior) / (w_obs + w_prior)
    s_star = _clip(s_star, -0.6, 0.6)
    total = 0.0
    acc = 0.0
    for t in range(1, 31):
        acc += rho ** (t - 1)
        total += m3 * math.exp(s_star * acc)
    sd = math.sqrt(max(s_res, 0.05) ** 2 * horizon_h + s0 * s0)
    gap = TARGET - visits
    return _phi((math.log(total) - math.log(max(gap, 1.0))) / sd)


# ------------------------------------------------------------------
# excess-growth features: the snapshot's established games
# (visits >= 25000) define a per-day median ratio drift; a game's
# excess is the sum of its own daily ratios minus that drift.
def _drift_series(games):
    est = [g for g in games if (g.get('visits') or 0) >= ELIGIBLE_MAX]
    maxlen = max([len(g.get('daily_visits') or []) for g in games] + [0])
    drift = []
    for t in range(1, maxlen):
        rs = []
        for g in est:
            dv = g.get('daily_visits') or []
            if t < len(dv) and dv[t - 1] > 0:
                rs.append(dv[t] / dv[t - 1])
        drift.append(_median(rs) if rs else 1.0)
    return drift


def _excess(dv, drift):
    """(exc_cum, exc_l3): cumulative excess over all daily
    transitions, and over the last three transitions. Transitions
    whose previous day is 0 are skipped."""
    exc_cum = 0.0
    exc_l3 = 0.0
    last_start = len(dv) - 3  # transitions t >= len-3 are the last 3
    for t in range(1, len(dv)):
        if dv[t - 1] <= 0:
            continue
        d = drift[t - 1] if t - 1 < len(drift) else 1.0
        e = dv[t] / dv[t - 1] - d
        exc_cum += e
        if t >= last_start:
            exc_l3 += e
    return exc_cum, exc_l3


# ------------------------------------------------------------------
# the 15 kept logistic features for one eligible game.
# (Indices refer to the 46-feature stack in the header comment.)
def _kept_features(g, drift, creator_max_l3):
    dv = g.get('daily_visits') or []
    n = len(dv)
    visits = g.get('visits') or 0
    gap = TARGET - visits
    f3 = sum(dv[:3])
    l3 = sum(dv[-3:])
    mean3 = l3 / 3.0
    last1 = dv[-1] if n else 0
    nz3 = sum(1 for x in dv[-3:] if x > 0)
    rate_act3 = l3 / nz3 if nz3 else 0.0

    def proj_frac(rate):
        return math.log(max(rate * 30.0, 1e-9) / gap) if gap > 0 else 0.0

    pf1 = proj_frac(last1)                       # 0
    pfa3 = proj_frac(rate_act3)                  # 3
    # proj_g: geometric projection of the next 30 days (idx 6)
    if f3 > 0 and l3 > 0:
        r = (mean3 / (f3 / 3.0)) ** (1.0 / 11.0)
    else:
        r = 1.0
    r = _clip(r, 0.90, 1.30)
    if r == 1.0:
        proj30 = mean3 * 30.0
    else:
        proj30 = mean3 * r * (r ** 30 - 1.0) / (r - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / 100000.0)
    log_last1 = math.log1p(last1)                # 7
    log_mean3 = math.log1p(mean3)                # 8
    favshare = (g.get('favorites', 0) / visits * 10.0) if visits > 0 else 0.0
    session = (g.get('avg_session_min') or 0.0) / 10.0   # 15
    peak = max(dv) if dv else 0
    fade = (mean3 / peak) if peak > 0 else 0.0   # 19
    # hz_s_nz: log-linear slope over nonzero days only (idx 24)
    nz_idx = [i for i, x in enumerate(dv) if x > 0]
    if len(nz_idx) >= 2:
        yy = [math.log1p(dv[i]) for i in nz_idx]
        mm = len(yy)
        xm = (mm - 1) / 2.0
        ym = sum(yy) / mm
        sxx = sum((i - xm) ** 2 for i in range(mm))
        hz_s_nz = (sum((i - xm) * (v - ym) for i, v in enumerate(yy)) / sxx
                   if sxx > 0 else 0.0)
    else:
        hz_s_nz = 0.0
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    log_m3 = math.log1p(m3)                      # 26
    if n >= 3 and dv[-3] > 0:
        d3 = dv[-2] / dv[-3]
    elif n >= 3 and dv[-2] > 0:
        d3 = 2.0
    else:
        d3 = 0.0
    d3 = _clip(d3, 0, 4)                         # 31
    prev1 = dv[-2] if n >= 2 else 0
    last1_prev = _clip(last1 / max(prev1, 1), 0, 5)   # 32
    exc_cum, exc_l3 = _excess(dv, drift)         # 43, 44
    return [pf1, pfa3, proj_g, log_last1, log_mean3, favshare, session,
            fade, hz_s_nz, log_m3, d3, last1_prev, creator_max_l3,
            exc_cum, exc_l3]


# ------------------------------------------------------------------
# v23 component: two-track rank-sum, faded-spike drop,
# isolated-peak penalty. Returns id -> score (higher = better);
# dropped games are absent (caller substitutes -1.0).
def _is_faded_spike(daily, last3_sum):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return peak > 3.0 * max(_median(others), 1.0) and last3_sum < 0.5 * peak


def _peak_isolation(daily):
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neigh = []
    if idx > 0:
        neigh.append(daily[idx - 1])
    if idx + 1 < len(daily):
        neigh.append(daily[idx + 1])
    if not neigh:
        return 1.0
    return peak / max(_median(neigh), 1.0)


def _track_percentiles(members, weights):
    rank_sum = {p['id']: 0.0 for p in members}
    for column, weight in weights:
        order = sorted(members, key=lambda p: (-p[column], p['id']))
        for pos, p in enumerate(order):
            rank_sum[p['id']] += weight * pos
    order = sorted(members, key=lambda p: (rank_sum[p['id']], p['id']))
    denom = max(len(members) - 1, 1)
    return {p['id']: i / denom for i, p in enumerate(order)}


def _v23_scores(games):
    pool = []
    for g in games:
        visits = g.get('visits', 0)
        if visits >= ELIGIBLE_MAX:
            continue
        daily = g.get('daily_visits') or []
        f3 = sum(daily[:3])
        l3 = sum(daily[-3:])
        f7 = sum(daily[:7])
        l7 = sum(daily[-7:])
        if _is_faded_spike(daily, l3):
            continue
        room = TARGET - visits
        need = ((l3 / 3.0) * 30.0) / room if (l3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get('days_since_release') or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            'id': str(g.get('id')), 'first3': f3,
            'growth': (l7 / f7) if f7 > 0 else 0.0,
            'favshare': (g.get('favorites', 0) / visits) if visits > 0 else 0.0,
            'session': float(g.get('avg_session_min') or 0.0),
            'need': need, 'last3': l3, 'youth': -days,
            'isolated': _peak_isolation(daily) > 2.0,
        })
    pct = {}
    new_w = (('need', 2.0), ('last3', 1.0), ('favshare', 2.0), ('session', 2.0))
    mat_w = (('growth', 2.0), ('need', 2.0), ('favshare', 1.0),
             ('session', 1.0), ('youth', 1.0))
    for is_new, weights in ((True, new_w), (False, mat_w)):
        members = [p for p in pool if (p['first3'] == 0) == is_new]
        if members:
            pct.update(_track_percentiles(members, weights))
    out = {}
    for p in pool:
        v = pct[p['id']]
        if p['isolated']:
            v = min(1.0, v + 0.25)
        out[p['id']] = 1.0 - v
    return out


# ------------------------------------------------------------------
# one snapshot -> ranked picks
def rank_snapshot(games):
    g3, g77 = _platform(games)
    if g3 < 1.08 and g77 < 0.07:
        return []
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    drift = _drift_series(games)
    # creator aggregate: max last-3 sum among each creator's games
    cr_max = {}
    for g in games:
        key = g.get('creator')
        l3 = sum((g.get('daily_visits') or [])[-3:])
        if key not in cr_max or l3 > cr_max[key]:
            cr_max[key] = l3
    v23 = _v23_scores(games)
    ids = []
    hz_vals = []
    z_vals = []
    v23_vals = []
    for g in games:
        visits = g.get('visits') or 0
        if visits >= ELIGIBLE_MAX:
            continue
        dv = g.get('daily_visits') or []
        gid = str(g.get('id'))
        ids.append(gid)
        hz_vals.append(_p_cross(dv, visits, g_plat))
        feats = _kept_features(g, drift, math.log1p(cr_max.get(g.get('creator'), 0)))
        z = B
        for k in range(len(KEPT)):
            z += W[k] * (feats[k] - MU[k]) / SD[k]
        z_vals.append(z)
        v23_vals.append(v23.get(gid, -1.0))
    if not ids:
        return []
    ph = _percentiles(hz_vals)
    pl = _percentiles(z_vals)
    pv = _percentiles(v23_vals)
    final = [0.4 * ph[i] + 0.5 * pl[i] + 0.1 * pv[i] for i in range(len(ids))]
    order = sorted(range(len(ids)), key=lambda i: (-final[i], ids[i]))
    if g3 < 1.28:
        k = 2
    elif g3 < 1.48:
        k = 5
    else:
        k = 10
    return [ids[i] for i in order[:k]]


def solve_file(path):
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    games = data['games']
    return rank_snapshot(games)


def main():
    indir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outdir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    try:
        os.makedirs(outdir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith('.in'):
            continue
        out_path = os.path.join(outdir, name[:-3] + '.out')
        try:
            picks = solve_file(os.path.join(indir, name))
        except Exception:
            picks = []
        try:
            with open(out_path, 'w', encoding='utf-8') as fh:
                json.dump({'ranked': picks}, fh)
        except OSError:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
