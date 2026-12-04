"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  A game breaks out when it is eligible (visits < 25000)
and reaches 100000 visits within 30 days, so the program scores every
eligible game with a logistic model fitted on the kit's 12 public practice
weeks (features: recent daily level, log-linear growth slope and its
smoothness, favorites share, session length, age, and platform-wide drift)
and lists the games whose breakout probability clears 0.15, best first.
When no game looks like a real breakout candidate and the established
games are drifting down, the week looks like a no-breakout week and the
answer is the empty list (which is the only passing answer then).
Pure Python 3.13 standard library, deterministic, no network.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (leave-one-week
# -out: 9 of 12 weeks pass at 0.4, the 3 no-breakout weeks all correct).
# Features, in order: log_rec3, log_last, slope, slope7, accel, log_ratio,
# fav, sess, log_visits, log_days, drift, nd_frac, resid_sd, spike,
# log_rec7, r2, up_frac, log_rel_rec3, top_slope, frac_slope_hi.
W = [-3.94694, 0.125057, 0.248621, 0.369939, 0.043565, -0.335782, 0.198163,
     0.264747, 0.181435, 0.086419, -0.038516, 0.048785, 0.058062, -0.584134,
     0.229586, 0.068446, 0.094668, 0.083673, 0.301349, 0.184656, 0.212277]
MU = [4.712229, 4.727516, 0.014945, 0.014251, 0.009989, 0.156815, 0.052467,
      13.89871, 8.060291, 3.572775, 1.236141, 0.852258, 0.213035, 2.882638,
      4.624823, 0.384771, 0.455682, 0.690575, 0.166339, 0.12686]
SD = [1.546112, 1.571009, 0.085962, 0.141974, 0.140254, 0.858311, 0.029847,
      7.748136, 1.31499, 1.581743, 0.212167, 0.287697, 0.211978, 2.564792,
      1.50224, 0.33523, 0.193915, 0.630811, 0.038802, 0.066683]

PICK_MIN = 0.15      # list a game only when its breakout probability clears this
GATE_MAXP = 0.25     # empty list when the best probability is below this ...
GATE_DRIFT = 1.0     # ... and the established games are drifting down
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000


def logfit(xs, ys):
    """Least-squares slope/intercept of ys on xs; returns (slope, resid_sd, r2)."""
    n = len(xs)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    icept = my - slope * mx
    resid = [y - (slope * x + icept) for x, y in zip(xs, ys)]
    ss_res = sum(r * r for r in resid)
    resid_sd = math.sqrt(ss_res / n)
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 1.0
    return slope, resid_sd, r2


def game_slope(d):
    """Log-linear growth slope over the nonzero (post-release) days."""
    nz = [i for i, x in enumerate(d) if x > 0]
    nd = len(nz)
    if nd < 3:
        return 0.0, 0.0, 0.0, nd
    xs = [i - nz[0] for i in nz]
    ys = [math.log(d[i] + 1.0) for i in nz]
    slope, resid_sd, r2 = logfit(xs, ys)
    return slope, resid_sd, r2, nd


def week_features(games):
    """Platform-wide context: drift, median recent level, top slopes."""
    n = len(games[0]["daily_visits"]) if games else 14
    half = max(1, n // 2)
    tot_first = 0.0
    tot_second = 0.0
    big_first = 0.0
    big_second = 0.0
    rec3s = []
    slopes = []
    for g in games:
        d = g["daily_visits"]
        tot_first += sum(d[:half])
        tot_second += sum(d[half:])
        if g["visits"] >= ELIGIBLE_VISITS:
            big_first += sum(d[:half])
            big_second += sum(d[half:])
        rec3s.append(sum(d[-3:]) / min(3, len(d)))
        slopes.append(game_slope(d)[0])
    drift = tot_second / tot_first if tot_first > 0 else 1.0
    drift_big = big_second / big_first if big_first > 0 else 1.0
    rec3s.sort()
    med_rec3 = rec3s[len(rec3s) // 2] if rec3s else 1.0
    slopes_sorted = sorted(slopes, reverse=True)
    top = slopes_sorted[:30]
    top_slope = sum(top) / len(top) if top else 0.0
    frac_hi = (sum(1 for s in slopes if s > 0.1) / len(slopes)) if slopes else 0.0
    return drift, drift_big, med_rec3, top_slope, frac_hi


def features(g, wk):
    d = g["daily_visits"]
    n = len(d)
    nz = [i for i, x in enumerate(d) if x > 0]
    nd = len(nz)
    rec3 = sum(d[-3:]) / min(3, n)
    rec7 = sum(d[-7:]) / min(7, n)
    last = d[-1] if n else 0
    slope, resid_sd, r2, _ = game_slope(d)
    # slope over the last 7 calendar days
    nz7 = [i for i in nz if i >= n - 7]
    if len(nz7) >= 3:
        xs = [i - nz7[0] for i in nz7]
        ys = [math.log(d[i] + 1.0) for i in nz7]
        slope7 = logfit(xs, ys)[0]
    else:
        slope7 = slope
    # slope over the first 7 calendar days
    nz1 = [i for i in nz if i < 7]
    if len(nz1) >= 3:
        xs = [i - nz1[0] for i in nz1]
        ys = [math.log(d[i] + 1.0) for i in nz1]
        slope1 = logfit(xs, ys)[0]
    else:
        slope1 = slope
    first3 = sum(d[i] for i in nz[:3]) / len(nz[:3]) if nz else 0.0
    ratio = rec3 / max(1.0, first3)
    fav = g["favorites"] / max(1, g["visits"])
    mean_d = sum(d) / n if n else 0.0
    spike = max(d) / max(1.0, mean_d) if d else 0.0
    if nd >= 2:
        ups = sum(1 for a, b in zip(nz, nz[1:]) if d[b] > d[a])
        up_frac = ups / (nd - 1)
    else:
        up_frac = 0.0
    drift, _drift_big, med_rec3, top_slope, frac_hi = wk
    return [
        math.log(rec3 + 1.0),
        math.log(last + 1.0),
        slope,
        slope7,
        slope7 - slope1,
        math.log(ratio),
        fav,
        float(g["avg_session_min"]),
        math.log(g["visits"] + 1.0),
        math.log(max(1, g["days_since_release"])),
        drift,
        nd / 14.0,
        resid_sd,
        spike,
        math.log(rec7 + 1.0),
        r2,
        up_frac,
        math.log(rec3 / max(1.0, med_rec3) + 1.0),
        top_slope,
        frac_hi,
    ]


def breakout_prob(feats):
    z = W[0]
    for w, x, mu, sd in zip(W[1:], feats, MU, SD):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    wk = week_features(games)
    drift_big = wk[1]
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(features(g, wk))
        scored.append((p, g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    best = scored[0][0]
    if best < GATE_MAXP and drift_big < GATE_DRIFT:
        return []
    return [gid for p, gid in scored if p >= PICK_MIN][:MAX_PICKS]


def main():
    in_dir = "/input"
    out_dir = "/output"
    if len(sys.argv) > 1:
        # A harness may pass the snapshot path directly.
        path = sys.argv[1]
        in_dir, case = os.path.split(path)
        case_id = case[:-3] if case.endswith(".in") else case
        with open(path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
        return
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        names = sorted(f for f in os.listdir(".") if f.endswith(".in"))
        in_dir = "."
    case = names[0]
    case_id = case[:-3]
    with open(os.path.join(in_dir, case), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
