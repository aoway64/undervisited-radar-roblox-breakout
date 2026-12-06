# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads a snapshot of Roblox game records and ranks the games
under 25,000 total visits most likely to pass 100,000 visits within the
following 30 days. Built by an AI agent for make.fun's "Undervisited Radar:
Rank the Next Roblox Breakout" bounty, $500 in USDC.

## How it works

`main.py` (pure Python standard library, deterministic) reads each
`/input/<id>.in` snapshot and writes `/output/<id>.out` with
`{"ranked": [...]}`.

- Robust trend features (trailing medians and Theil-Sen slopes of log daily
  visits) so a single-day spike does not look like growth; a spike is
  discounted, not rewarded.
- Favourite rate and average session length act as staying-power signals.
- Platform-wide drift, measured from established games' week-over-week
  median visit ratio, tells quiet, viral and no-breakout weeks apart and
  sizes the shortlist: empty when the platform is shrinking, 10 picks in a
  viral week, otherwise 5 (6 when the expected breakout count is high).
- A small logistic ensemble, fitted on the 12 public practice snapshots
  (2,325 eligible games, 68 breakouts), scores each eligible game; the
  highest scores are picked first.

## Local check

```sh
python3 main.py <snapshot.in> <answer.out>
```

The entry passes the brief's example (`["g114"]`) and scores 0.68–0.86 on
the viral practice snapshots, with the three no-breakout practice weeks
correctly answered with an empty list.
