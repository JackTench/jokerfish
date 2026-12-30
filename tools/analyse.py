"""Is it learning? Trends from the per-game logs. Reads files only; safe while training.

Usage: uv run python tools/analyse.py [run folder] [rows]
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

RANKS = "23456789TJQKA"


def hand_kind(cards: list[str]) -> str:
    """Roughly what was played, ignoring wild/stone cards and joker rule changes."""
    if not cards:
        return "unknown"
    counts = sorted(collections.Counter(c[2] for c in cards).values(), reverse=True) + [0]
    ranks = sorted(RANKS.index(c[2]) for c in cards)
    flush = len(cards) == 5 and len({c[0] for c in cards}) == 1
    straight = len(set(ranks)) == 5 and (ranks[4] - ranks[0] == 4 or ranks == [0, 1, 2, 3, 12])
    if counts[0] < 4 and (flush or straight):
        return "straight" if straight else "flush"
    if counts[0] >= 3:
        return "better"
    if counts[0] == 2:
        return "two pair" if counts[1] == 2 else "pair"
    return "high card"


run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/ghost-white")
rows = int(sys.argv[2]) if len(sys.argv) > 2 else 8
games = []
for path in sorted((run / "games").glob("*/*.jsonl")):
    lines = [json.loads(x) for x in open(path)]
    if (lines and lines[0]["source"] == "train" and not lines[0].get("practice_from_ante")
            and lines[-1]["kind"] == "result" and not lines[-1]["aborted"]):
        games.append(lines)
if not games:
    raise SystemExit(f"No finished full training games in {run / 'games'}")

print(f"{len(games):,} full games from ante 1 (practice games left out)\n")
print("up to game  blinds ± error  chips/play  prediction corr  cards/play  pair or better  "
      "straights  flushes  discards  buys  uses  rerolls   (last four per game)")
done = 0
for chunk in np.array_split(np.arange(len(games)), min(rows, len(games))):
    done += len(chunk)
    blinds = [games[g][-1]["blinds"] for g in chunk]
    plays, sizes, kinds, verbs = [], [], collections.Counter(), collections.Counter()
    for g in chunk:
        for d in games[g][1:-1]:
            verb, *rest = d["chose"]["action"].split()
            verbs[verb] += 1
            if verb == "play":
                cards = [w for w in rest if len(w) == 3 and w[1] == "_"]
                sizes.append(len(cards))
                kinds[hand_kind(cards)] += 1
                plays.append((d["chose"]["expected_chips"], d["chose"]["actual_chips"]))
    logs = np.log1p(np.array(plays, float))
    n, made = len(chunk), sum(v for k, v in kinds.items() if k not in ("high card", "unknown"))
    print(f"{done:10,}  {np.mean(blinds):6.2f} ± {np.std(blinds) / n**0.5:.2f}  "
          f"{np.mean([a for _, a in plays]):11,.0f}  {np.corrcoef(logs.T)[0, 1]:15.2f}  "
          f"{np.mean(sizes):10.2f}  {made / max(1, sum(kinds.values())):14.0%}  "
          f"{kinds['straight'] / len(plays):9.2%}  {kinds['flush'] / len(plays):7.2%}  "
          f"{verbs['discard'] / n:8.1f}  {verbs['buy'] / n:4.1f}  {verbs['use'] / n:4.1f}  {verbs['reroll'] / n:7.2f}")
