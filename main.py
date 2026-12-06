#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games under 25k visits by breakout odds.

Reads each /input/<id>.in snapshot and writes /output/<id>.out with
{"ranked": [...]}. Model: small logistic ensemble fitted on the 12 public
practice snapshots (2,325 eligible games, 68 breakouts), using robust
(trailing-median / Theil-Sen) trend features so one-day spikes are
discounted, favourite-rate and session length as staying-power signals,
and platform-wide drift (established games' week-over-week median ratio)
to tell quiet / viral / no-breakout weeks apart and size the shortlist:
empty when the platform is shrinking, 10 in a viral week, else 5.
Pure standard library, deterministic.
"""
import glob
import json
import math
import os
import sys

# Fitted on the public practice snapshots; features standardized by MU/SD.
MU = [4.5684, 4.4631, 4.7275, 4.0845, 0.2999, 0.3323, 0.0133, 0.0619, 1.2359,
      0.0061, 0.5247, 1.3899, 8.0603, 3.5728, 0.1574, 0.0563, 0.1961, 0.5709,
      0.0617, 0.2489, 2.6077, 3.2699, 0.0793, 0.0238, 0.0569, 4.0454, 0.3996,
      1.0056, 1.1003, 0.0793, 0.1452, 4.969, 0.0478, 0.7804, 0.9776, 0.0868,
      0.4021]
SD = [1.6632, 1.6335, 1.571, 1.9269, 0.8885, 0.9708, 1.1116, 0.8043, 2.3653,
      1.0477, 0.2985, 0.7748, 1.315, 1.5817, 0.3642, 0.2306, 0.845, 0.7363,
      0.4311, 0.2853, 1.1382, 1.3384, 0.1844, 0.5499, 1.4782, 1.9175, 0.9593,
      0.1382, 0.1884, 0.1844, 0.6674, 1.4145, 0.7105, 0.6732, 1.918, 0.0843,
      0.9794]
MODELS = [
    (-4.9416, [-0.2009, -0.1231, 0.3024, 0.2463, -0.1395, 0.1305, 0.1627,
               0.5878, 0.2072, -0.4347, 0.2483, 0.254, 0.1383, -0.1473,
               0.0449, 0.1128, -0.2259, 0.1652, 0.2978, -0.5758, 0.1986,
               -0.1159, -0.0226, 0.1413, 0.2196, 0.1247, 0.0318, 0.3302,
               0.2458, -0.0226, 0.2383, 0.3832, 0.439, 0.0165, 0.3428,
               -0.1039, 0.0549]),
    (-4.9186, [-0.1843, -0.1113, 0.2969, 0.2332, -0.1307, 0.1247, 0.1605,
               0.5641, 0.1927, -0.4128, 0.2407, 0.2405, 0.1332, -0.1484,
               0.0447, 0.1139, -0.2122, 0.1609, 0.2921, -0.5435, 0.1966,
               -0.1171, -0.0129, 0.1433, 0.2129, 0.1189, 0.0357, 0.3174,
               0.2389, -0.0129, 0.2337, 0.3628, 0.414, 0.001, 0.3403,
               -0.0871, 0.0505]),
    (-4.8469, [-0.1376, -0.0778, 0.2795, 0.1966, -0.1058, 0.1081, 0.1535,
               0.4968, 0.153, -0.35, 0.2186, 0.2028, 0.1176, -0.1502,
               0.0442, 0.1155, -0.1744, 0.1465, 0.2751, -0.4539, 0.1901,
               -0.1194, 0.014, 0.1488, 0.1947, 0.1029, 0.0467, 0.2807,
               0.2185, 0.014, 0.2212, 0.3047, 0.3429, -0.0395, 0.3306,
               -0.0409, 0.0387]),
]


def cap(x, a, b):
    return a if x < a else b if x > b else x


def med(a):
    if not a:
        return 0.0
    s = sorted(a)
    n = len(s)
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def slope(vals, add=10):
    pts = [(i, math.log(x + add)) for i, x in enumerate(vals)]
    if len(pts) < 2:
        return 0.0
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0


def tslope(vals):
    """Theil-Sen slope of log daily visits: robust to a one-day spike."""
    pts = [(i, math.log(x + 10)) for i, x in enumerate(vals) if x > 0]
    ss = [(pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
          for i in range(len(pts)) for j in range(i + 1, len(pts))]
    return med(ss) if ss else 0.0


def snapshot_feats(games):
    """Platform drift: (established median WoW ratio, eligible median WoW
    ratio, established log-total slope). Defaults to a flat week when the
    snapshot is too small to read (e.g. the 2-game brief example)."""
    est = [g for g in games if g["visits"] >= 25000 and len(g["daily_visits"]) >= 14]
    elig = [g for g in games if g["visits"] < 25000 and len(g["daily_visits"]) >= 14]
    if len(est) < 20:
        return 1.0, 1.0, 0.0
    ratios = [sum(g["daily_visits"][7:]) / max(1, sum(g["daily_visits"][:7]))
              for g in est if g["days_since_release"] > 14]
    er = [sum(g["daily_visits"][7:]) / max(1, sum(g["daily_visits"][:7]))
          for g in elig if g["days_since_release"] > 14
          and sum(g["daily_visits"][:7]) > 200]
    totals = [sum(g["daily_visits"][i] for g in est) for i in range(14)]
    return (med(ratios) if ratios else 1.0,
            med(er) if er else 1.0,
            slope(totals, add=1000))


def features(g, sf):
    dv = list(g["daily_visits"])
    while len(dv) < 14:  # brief example carries 7 counts; pad pre-release
        dv.insert(0, 0)
    dv = dv[-14:]
    v = g["visits"]
    age = max(1, g["days_since_release"])
    last1 = dv[-1]
    last3 = sum(dv[-3:]) / 3
    med3, med7 = med(dv[-3:]), med(dv[-7:])
    trim3 = (sum(dv[-3:]) - max(dv[-3:])) / 2
    if age > 7:
        base = med(dv[-10:-3])
    else:
        nz = [x for x in dv if x > 0]
        base = med(nz[:-3]) if len(nz) > 3 else 0.0
    prior3 = sum(dv[-6:-3]) / 3
    s7 = tslope(dv[-7:])
    s14 = tslope(dv[-min(14, max(2, age)):])
    s_early = tslope(dv[:7])
    fav = g["favorites"] / max(1, v)
    sess = g["avg_session_min"]
    logs = [math.log(x + 10) for x in dv[-7:] if x > 0]
    if logs:
        mean_log = sum(logs) / len(logs)
        vol = math.sqrt(sum((x - mean_log) ** 2 for x in logs) / len(logs))
    else:
        vol = 0.0
    up = sum(1 for a, b in zip(dv[-7:], dv[-6:]) if b > a)
    spike = max(dv[-3:]) / max(20, base) if base > 0 else 1.0
    plat = sf[2]
    row = [
        math.log1p(med3), math.log1p(trim3), math.log1p(last1),
        math.log1p(med7),
        cap(math.log((med3 + 10) / (base + 10)), -2, 3),
        cap(math.log((last3 + 10) / (prior3 + 10)), -2, 3),
        cap(s7 * 10, -3, 3), cap(s14 * 10, -3, 3),
        cap(s7 * 10, -3, 3) ** 2, cap((s7 - s_early) * 10, -3, 3),
        fav * 10, sess / 10, math.log1p(v), math.log(age),
        1.0 if age < 7 else 0.0, 1.0 if age < 3 else 0.0,
        cap(math.log(spike), -1, 4),
        cap(math.log((max(dv) + 10) / (med3 + 10)), 0, 4),
        cap(math.log((last1 + 10) / (med3 + 10)), -2, 2), vol, up,
        cap(math.log(max(1, (100000 - v) / 30) / max(1, med3)), -2, 5),
        plat * 10, fav * 10 * cap(s7 * 10, -2, 2),
        sess / 10 * cap(s7 * 10, -2, 2), math.log1p(base),
        cap(math.log((med7 + 10) / (med(dv[:7]) + 10)), -2, 3),
    ]
    peak_age = 13 - max(range(14), key=lambda i: dv[i])
    row += [
        sf[0], sf[1], sf[2] * 10, cap(s7 * 10, -2, 2) * (sf[0] - 1) * 5,
        math.log1p(g["favorites"]),
        cap(math.log((min(dv[-3:]) + 10) / (base + 10)), -2, 3),
        peak_age / 7, sum(1 for x in dv[-7:] if x > 500),
        fav * sess / 10,
        cap(math.log((med(dv[-5:]) + 10) / (med(dv[-10:-5]) + 10)), -2, 3),
    ]
    return row


def breakout_prob(row):
    z = [(row[i] - MU[i]) / SD[i] for i in range(len(row))]
    total = 0.0
    for b, w in MODELS:
        total += 1 / (1 + math.exp(-(b + sum(wi * zi for wi, zi in zip(w, z)))))
    return total / len(MODELS)


def rank_snapshot(data):
    games = data.get("games", [])
    sf = snapshot_feats(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((breakout_prob(features(g, sf)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Shortlist size by week kind, read off platform drift. Practice weeks:
    # no-breakout established ratio <= 0.87, quiet >= 0.92, viral >= 1.20.
    # In a quiet/normal week, take a sixth pick when the expected breakout
    # count is high (practice p06: 0.39 at k=5, 0.49 at k=6).
    if len(games) >= 50 and sf[0] < 0.89:
        k = 0
    elif sf[0] > 1.15:
        k = 10
    elif sum(p for p, _ in scored) >= 4.5:
        k = 6
    else:
        k = 5
    return [gid for _, gid in scored[:k]]


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            out = "/output/" + os.path.basename(path)[:-3] + ".out"
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": rank_snapshot(data)}) + "\n")
    elif len(sys.argv) >= 3:
        with open(sys.argv[1], encoding="utf-8-sig") as fh:
            data = json.load(fh)
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": rank_snapshot(data)}) + "\n")
    else:  # local fallback only; the grader uses /input and /output
        data = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(data)}) + "\n")


if __name__ == "__main__":
    main()
