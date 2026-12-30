"""Command line: jokerfish train | watch | eval | stats | show"""

import argparse
import json
from pathlib import Path

import numpy as np

from .env import Rewards
from .gamelog import find_game, show
from .ppo import PPOConfig


def _summary(episodes) -> None:
    ok = [e for e in episodes if not e.aborted]
    if ok:
        blinds = np.array([e.blinds for e in ok])
        error = blinds.std(ddof=1) / len(ok) ** 0.5 if len(ok) > 1 else float("nan")
        print(f"\n{len(ok)} runs: {sum(e.won for e in ok)} won, blinds beaten {blinds.mean():.2f} "
              f"± {error:.2f}, best ante {max(e.ante for e in ok)}, "
              f"{len(episodes) - len(ok)} abandoned")


def _stats(run: Path, buckets: int = 12) -> None:
    rows = [json.loads(line) for line in open(run / "log.jsonl")]
    games = [r for r in rows if r["kind"] == "episode" and not r["aborted"] and not r.get("practice")]
    updates = [r for r in rows if r["kind"] == "update"]
    if not games or not updates:
        print("Nothing logged yet.")
        return
    print(f"{updates[-1]['decisions']:,} decisions, {len(games):,} runs, "
          f"{sum(g['won'] for g in games)} wins, best ante {max(g['ante'] for g in games)}\n")
    print("       runs   blinds beaten   best ante   wins")
    n = 0
    for chunk in np.array_split(np.array(games, dtype=object), min(buckets, len(games))):
        n += len(chunk)
        mean = np.mean([g["blinds"] for g in chunk])
        print(f"{n:11,}   {mean:13.2f}   {max(g['ante'] for g in chunk):9d}   "
              f"{sum(g['won'] for g in chunk):4d}  {'#' * round(mean * 4)}")


def main() -> None:
    p = argparse.ArgumentParser(prog="jokerfish", description="A bot that teaches itself Balatro.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=12346)
    p.add_argument("--deck", default="GHOST")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--run", type=Path, default=Path("runs/ghost-white"), help="folder for this model")
    p.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="play and learn until stopped; resumes automatically")
    t.add_argument("--minutes", type=float, help="stop after this long")
    t.add_argument("--rollout", type=int, default=512, help="decisions between updates")
    t.add_argument("--lr", type=float, default=PPOConfig.lr)
    t.add_argument("--entropy", type=float, default=PPOConfig.entropy, help="how much to explore")
    t.add_argument("--practice", type=float, default=0.3, metavar="SHARE",
                   help="share of games started from a save point (default 0.3, 0 for none)")
    t.add_argument("--trials", type=float, default=0.1, metavar="SHARE",
                   help="share of turns that play whatever is predicted to score most (default 0.1)")
    t.add_argument("--reward-score", type=float, default=Rewards.score)
    t.add_argument("--reward-blind", type=float, default=Rewards.blind)
    t.add_argument("--reward-win", type=float, default=Rewards.win)

    t.add_argument("--no-game-logs", action="store_true", help="do not save a file per game")

    w = sub.add_parser("watch", help="print every move of a few games")
    w.add_argument("--games", type=int, default=1)
    w.add_argument("--checkpoint", default="latest.pt")

    e = sub.add_parser("eval", help="measure strength on held-out seeds")
    e.add_argument("--games", type=int, default=20)
    e.add_argument("--minutes", type=float, help="stop starting new games after this long")
    e.add_argument("--checkpoint", default="latest.pt")
    e.add_argument("--random", action="store_true", help="play randomly, as a baseline")
    e.add_argument("--sample", action="store_true", help="sample moves, as in training")

    sub.add_parser("stats", help="show progress so far")
    s = sub.add_parser("show", help="explain a logged game, move by move")
    s.add_argument("game", nargs="?", help="a log file or a seed (default: the latest game)")
    a = p.parse_args()

    if a.command == "stats":
        return _stats(a.run)

    if a.command == "show":
        return show(find_game(a.run, a.game))

    from .train import Trainer, evaluate, load_net, make_env, pick_device  # torch is slow to import

    device = pick_device(a.device)
    rewards = Rewards()
    if a.command == "train":
        rewards = Rewards(a.reward_score, a.reward_blind, a.reward_win)
    env = make_env(a.run, a.host, a.port, a.deck, a.stake, rewards)
    if a.command == "train":
        cfg = PPOConfig(lr=a.lr, entropy=a.entropy)
        return Trainer(a.run, env, cfg, device, a.rollout,
                       not a.no_game_logs, a.practice, a.trials).train(a.minutes)
    net = None if a.command == "eval" and a.random else load_net(a.run / a.checkpoint, device)[0]
    if a.command == "watch":
        _summary(evaluate(env, net, device, a.games, verbose=True, log_to=a.run))
    else:
        _summary(evaluate(env, net, device, a.games, not a.sample, max_minutes=a.minutes,
                          log_to=a.run))
