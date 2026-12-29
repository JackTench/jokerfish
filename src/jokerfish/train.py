"""The training loop: play, learn, save, repeat."""

import json
import os
import random
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .actions import VERBS, TargetRules
from .client import Client
from .env import BalatroEnv, Episode, Rewards, random_seed
from .model import Net, act
from .observe import encode
from .ppo import PPOConfig, ScoreMemory, Step, update

EVAL_RNG = 20_000  # evaluation seeds come from here and are never trained on


def pick_device(name: str | None = None) -> str:
    return name or ("cuda" if torch.cuda.is_available() else "cpu")


def make_env(run: Path, host: str, port: int, deck: str, stake: str, rewards: Rewards) -> BalatroEnv:
    return BalatroEnv(Client(host, port), TargetRules(run / "target_rules.json"), deck, stake, rewards)


def log(run: Path, kind: str, **data) -> None:
    with open(run / "log.jsonl", "a") as f:
        f.write(json.dumps({"kind": kind, "time": round(time.time(), 1)} | data) + "\n")


def episode_record(e: Episode) -> dict:
    return asdict(e) | {"seconds": round(time.time() - e.started, 1), "reward": round(e.reward, 3)}


def load_net(path: Path, device: str) -> tuple[Net, dict]:
    saved = torch.load(path, map_location=device, weights_only=True)
    net = Net(**saved["config"]).to(device)
    net.load_state_dict(saved["net"])
    return net.eval(), saved


class Trainer:
    def __init__(self, run: Path, env: BalatroEnv, cfg: PPOConfig, device: str, rollout: int = 512):
        self.run, self.env, self.cfg, self.device, self.rollout = run, env, cfg, device, rollout
        self.rng = random.Random()
        self.evals = {random_seed(r) for r in [random.Random(EVAL_RNG)] for _ in range(1000)}
        self.recent: deque[Episode] = deque(maxlen=100)
        self.memory = ScoreMemory()
        self.updates = self.decisions = self.episodes = self.wins = 0
        self.best = -1.0
        run.mkdir(parents=True, exist_ok=True)
        latest = run / "latest.pt"
        if latest.exists():
            self.net, saved = load_net(latest, device)
            for k in ("updates", "decisions", "episodes", "wins", "best"):
                setattr(self, k, saved[k])
            print(f"Resuming {run} at {self.decisions:,} decisions, {self.episodes:,} runs")
        else:
            self.net, saved = Net().to(device).eval(), None
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        if saved:
            self.opt.load_state_dict(saved["opt"])

    def save(self, name: str) -> None:
        state = {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "config": self.net.config}
        state |= {k: getattr(self, k) for k in ("updates", "decisions", "episodes", "wins", "best")}
        tmp = self.run / f".{name}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.run / name)  # never leave a half-written checkpoint

    def new_run(self) -> None:
        seed = random_seed(self.rng)
        while seed in self.evals:
            seed = random_seed(self.rng)
        self.env.reset(seed)

    def collect(self) -> tuple[list[Step], float]:
        steps: list[Step] = []
        while len(steps) < self.rollout:
            obs = encode(self.env.state, self.env.actions)
            i, logp, value = act(self.net, obs, self.device)
            step = Step(obs, i, logp, value)
            step.reward, step.done = self.env.step(self.env.actions[i])
            step.score = self.env.last_score
            step.cut_short = bool(self.env.episode.aborted)
            steps.append(step)
            if step.done:
                self.finish(self.env.episode)
                self.new_run()
        _, _, last_value = act(self.net, encode(self.env.state, self.env.actions), self.device)
        return steps, last_value

    def finish(self, e: Episode) -> None:
        log(self.run, "episode", decisions=self.decisions, **episode_record(e))
        if e.aborted:
            print(f"  run {e.seed} abandoned: {e.aborted}", flush=True)
            return
        self.episodes += 1
        self.wins += e.won
        self.recent.append(e)
        if e.won:
            print(f"*** WON on seed {e.seed}! ***", flush=True)
            self.save(f"win-{e.seed}.pt")

    def train(self, max_minutes: float | None = None) -> None:
        start = time.time()
        self.new_run()
        try:
            while max_minutes is None or time.time() - start < max_minutes * 60:
                t = time.time()
                steps, last_value = self.collect()
                play_time = time.time() - t
                t = time.time()
                stats = update(self.net, self.opt, steps, last_value, self.cfg, self.device)
                self.memory.add(steps)
                stats["replay_loss"] = self.memory.train(self.net, self.opt, self.cfg, self.device)
                self.updates += 1
                self.decisions += len(steps)
                self.report(steps, stats, play_time, time.time() - t)
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            self.save("latest.pt")
            print(f"Saved {self.run / 'latest.pt'}")

    def report(self, steps: list[Step], stats: dict, play_time: float, learn_time: float) -> None:
        r = self.recent
        mean = {k: float(np.mean([getattr(e, k) for e in r])) if r else 0.0
                for k in ("blinds", "ante", "reward")}
        verbs = np.bincount([s.obs.verbs[s.action] for s in steps], minlength=len(VERBS))
        log(self.run, "update", update=self.updates, decisions=self.decisions, episodes=self.episodes,
            wins=self.wins, play_seconds=round(play_time, 1), learn_seconds=round(learn_time, 1),
            verbs={v: int(n) for v, n in zip(VERBS, verbs) if n},
            **{f"mean_{k}": round(v, 3) for k, v in mean.items()},
            **{k: round(v, 5) for k, v in stats.items()})
        print(f"update {self.updates:5d} | {self.decisions:9,} decisions | {self.episodes:6,} runs | "
              f"last {len(r)}: blinds {mean['blinds']:.2f} ante {mean['ante']:.2f} | wins {self.wins} | "
              f"entropy {stats['entropy']:.2f} | score error {stats['score_loss']:.4f} | "
              f"{len(steps) / play_time:.1f}/s + {learn_time:.0f}s learning", flush=True)
        if len(r) == r.maxlen and mean["blinds"] > self.best:
            self.best = mean["blinds"]
            self.save("best.pt")
        self.save("latest.pt")


def evaluate(env: BalatroEnv, net: Net | None, device: str, runs: int, greedy: bool = True,
             verbose: bool = False, max_minutes: float | None = None) -> list[Episode]:
    """Play held-out seeds without learning. With no network, play at random."""
    seeds, pick, start, out = random.Random(EVAL_RNG), random.Random(0), time.time(), []
    for _ in range(runs):
        if max_minutes and time.time() - start > max_minutes * 60:
            break
        env.reset(random_seed(seeds))
        done = False
        while not done:
            if net is None:
                i = pick.randrange(len(env.actions))
            else:
                i, _, value = act(net, encode(env.state, env.actions), device, greedy)
            action, before = env.actions[i], env.state
            _, done = env.step(action)
            if verbose:
                note = f" -> {env.last_score:,.0f} chips" if action.verb == "play" else ""
                worth = f" [expects {value:.1f}]" if net else ""
                print(f"    {describe(before, action)}{note}{worth}", flush=True)
        e = env.episode
        out.append(e)
        print(f"{e.seed}: {'WON' if e.won else 'lost'} at ante {e.ante}, {e.blinds} blinds beaten"
              + (f" (abandoned: {e.aborted})" if e.aborted else ""), flush=True)
    return out


def describe(state: dict, action) -> str:
    cards = " ".join(state["hand"]["cards"][t]["key"] or "??" for t in action.targets)
    name = state[action.area]["cards"][action.index]["label"] if action.area else ""
    return " ".join(x for x in (action.verb, name, cards) if x)
