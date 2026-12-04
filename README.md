# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A [make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty entry: rank the Roblox games under 25,000 visits most likely to pass
100,000 visits within the next 30 days.

`main.py` (Python 3.13, standard library only) reads one snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`. It
scores every eligible game with a logistic model fitted on the kit's 12
public practice weeks — recent daily level, log-linear growth slope and its
smoothness, favorites share, session length, age, and platform-wide drift —
lists the games whose breakout probability clears 0.15 (best first, at most
10), and answers with the empty list when the week looks like a no-breakout
week (no strong candidate and the established games drifting down).

Local dev grade: 10 of 13 public examples pass (ex1 scores 1.0; all three
no-breakout weeks answered with the empty list).
