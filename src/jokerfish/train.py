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
from .gamelog import GameLog, describe
from .model import Net, act, influences, load_optimiser, load_weights, try_best_play
from .observe import encode
from .ppo import PPOConfig, ScoreMemory, Step, TrialMemory, update
from .savepoints import SavePoints

MEMORY_EVERY = 10  # updates between saves of the play memory; it is also saved on exit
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
    load_weights(net, saved["net"])
    return net.eval(), saved


class Trainer:
    def __init__(self, run: Path, env: BalatroEnv, cfg: PPOConfig, device: str, rollout: int = 512,
                 log_games: bool = True, practice: float = 0.3, trials: float = 0.1):
        self.run, self.env, self.cfg, self.device, self.rollout = run, env, cfg, device, rollout
        self.rng = random.Random()
        self.log_games, self.game = log_games, None
        self.evals = {random_seed(r) for r in [random.Random(EVAL_RNG)] for _ in range(1000)}
        self.recent: deque[Episode] = deque(maxlen=100)
        self.trials = trials
        self.practice, self.points = practice, SavePoints(run / "savepoints")
        self.recent_practice: deque[Episode] = deque(maxlen=100)
        self.memory, self.trial_memory = ScoreMemory(), TrialMemory()
        self.unlearned: list[Step] = []  # played since the last update
        self.updates = self.decisions = self.episodes = self.wins = 0
        self.best = -1.0
        run.mkdir(parents=True, exist_ok=True)
        latest = run / "latest.pt"
        if latest.exists():
            self.net, saved = load_net(latest, device)
            for k in ("updates", "decisions", "episodes", "wins", "best"):
                setattr(self, k, saved[k])
            self.memory.load(run / "memory.npz")
            self.trial_memory.load(run / "trials.npz")
            print(f"Resuming {run} at {self.decisions:,} decisions, {self.episodes:,} runs, "
                  f"{len(self.memory.plays):,} remembered plays")
        else:
            self.net, saved = Net().to(device).eval(), None
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.practice_opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.trial_opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        if saved:
            if "trial_opt" in saved:
                load_optimiser(self.trial_opt, saved["trial_opt"])
            load_optimiser(self.opt, saved["opt"])
            if "practice_opt" in saved:  # absent from older checkpoints
                load_optimiser(self.practice_opt, saved["practice_opt"])

    def save(self, name: str) -> None:
        state = {"net": self.net.state_dict(), "config": self.net.config,
                 "opt": self.opt.state_dict(), "practice_opt": self.practice_opt.state_dict(),
                 "trial_opt": self.trial_opt.state_dict()}
        state |= {k: getattr(self, k) for k in ("updates", "decisions", "episodes", "wins", "best")}
        tmp = self.run / f".{name}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.run / name)  # never leave a half-written checkpoint

    def new_run(self) -> None:
        if not (self.rng.random() < self.practice and self.resume_run()):
            seed = random_seed(self.rng)
            while seed in self.evals:
                seed = random_seed(self.rng)
            self.env.reset(seed)
        if self.log_games:
            self.game = GameLog(self.run, self.env, "train", self.decisions)

    def resume_run(self) -> bool:
        path = self.points.pick(self.rng)
        if path is None:
            return False
        if self.env.resume(path):
            return True
        path.unlink(missing_ok=True)  # never retry a save that may crash the game
        return False

    def collect(self) -> tuple[list[Step], float]:
        steps = self.unlearned = []
        while len(steps) < self.rollout:
            obs = encode(self.env.state, self.env.actions)
            t, state, actions = act(self.net, obs, self.device), self.env.state, self.env.actions
            trial = self.rng.random() < self.trials and try_best_play(obs, t)
            step = Step(obs, t.choice, t.logp, t.value, trial=trial)
            sway = influences(self.net, obs, t.choice, self.device) if self.game else {}
            step.reward, step.done = self.env.step(actions[t.choice])
            if self.game:
                self.game.decision(state, actions, obs, t, sway, step.reward, trial)
            step.score = self.env.last_score
            step.cut_short = bool(self.env.episode.aborted)
            steps.append(step)
            if (self.practice and not step.done and actions[t.choice].verb == "next_round"
                    and self.env.state["state"] == "BLIND_SELECT"):
                self.points.keep(self.env)
            if step.done:
                if self.game:
                    self.game.close()
                self.finish(self.env.episode)
                self.new_run()
        after = act(self.net, encode(self.env.state, self.env.actions), self.device)
        return steps, after.value

    def finish(self, e: Episode) -> None:
        log(self.run, "episode", decisions=self.decisions, **episode_record(e))
        if e.aborted:
            print(f"  run {e.seed} abandoned: {e.aborted}", flush=True)
            return
        if e.practice:  # not a full game, so kept out of every headline number
            self.recent_practice.append(e)
            if e.won:
                print(f"  won a practice game started from ante {e.practice}", flush=True)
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
                self.trial_memory.add(steps, last_value, self.cfg)
                self.unlearned = []
                stats |= self.memory.train(
                    self.net, self.practice_opt, [s.obs for s in steps], self.cfg, self.device)
                own = [s.obs for s in steps if not s.trial]
                stats |= self.trial_memory.train(
                    self.net, self.trial_opt, random.sample(own, min(200, len(own))),
                    self.cfg, self.device)
                self.updates += 1
                self.decisions += len(steps)
                self.report(steps, stats, play_time, time.time() - t)
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            self.save("latest.pt")
            self.memory.add(self.unlearned)  # too few to update on, but the scores are still facts
            self.save_memories()
            print(f"Saved {self.run / 'latest.pt'}")

    def report(self, steps: list[Step], stats: dict, play_time: float, learn_time: float) -> None:
        r = self.recent
        mean = {k: float(np.mean([getattr(e, k) for e in r])) if r else 0.0
                for k in ("blinds", "ante", "reward")}
        p = self.recent_practice
        mean["practice_blinds"] = float(np.mean([e.blinds for e in p])) if p else 0.0
        verbs = np.bincount([s.obs.verbs[s.action] for s in steps], minlength=len(VERBS))
        log(self.run, "update", update=self.updates, decisions=self.decisions, episodes=self.episodes,
            wins=self.wins, play_seconds=round(play_time, 1), learn_seconds=round(learn_time, 1),
            verbs={v: int(n) for v, n in zip(VERBS, verbs) if n},
            **{f"mean_{k}": round(v, 3) for k, v in mean.items()},
            **{k: round(v, 5) for k, v in stats.items()})
        print(f"update {self.updates:5d} | {self.decisions:9,} decisions | {self.episodes:6,} runs | "
              f"last {len(r)}: blinds {mean['blinds']:.2f} ante {mean['ante']:.2f} | wins {self.wins} | "
              f"practice +{mean['practice_blinds']:.2f} | "
              f"entropy {stats['entropy']:.2f} | score error {stats['score_loss']:.4f} | "
              f"{len(steps) / play_time:.1f}/s + {learn_time:.0f}s learning", flush=True)
        if len(r) == r.maxlen and mean["blinds"] > self.best:
            self.best = mean["blinds"]
            self.save("best.pt")
        self.save("latest.pt")
        if self.updates % MEMORY_EVERY == 0:
            self.save_memories()

    def save_memories(self) -> None:
        self.memory.save(self.run / "memory.npz")
        self.trial_memory.save(self.run / "trials.npz")


def evaluate(env: BalatroEnv, net: Net | None, device: str, runs: int, greedy: bool = True,
             verbose: bool = False, max_minutes: float | None = None,
             log_to: Path | None = None) -> list[Episode]:
    """Play held-out seeds without learning. With no network, play at random."""
    seeds, pick, start, out = random.Random(EVAL_RNG), random.Random(0), time.time(), []
    for _ in range(runs):
        if max_minutes and time.time() - start > max_minutes * 60:
            break
        env.reset(random_seed(seeds))
        game = GameLog(log_to, env, "watch" if verbose else "eval") if log_to and net else None
        done = False
        while not done:
            before, actions = env.state, env.actions
            if net is None:
                _, done = env.step(actions[pick.randrange(len(actions))])
                continue
            obs = encode(before, actions)
            t = act(net, obs, device, greedy)
            sway = influences(net, obs, t.choice, device) if game else {}
            reward, done = env.step(actions[t.choice])
            if game:
                game.decision(before, actions, obs, t, sway, reward)
            if verbose:
                note = f" -> {env.last_score:,.0f} chips" if actions[t.choice].verb == "play" else ""
                print(f"    {describe(before, actions[t.choice])}{note}", flush=True)
        if game:
            game.close()
            if verbose:
                print(f"Full log: {game.path}")
        e = env.episode
        out.append(e)
        print(f"{e.seed}: {'WON' if e.won else 'lost'} at ante {e.ante}, {e.blinds} blinds beaten"
              + (f" (abandoned: {e.aborted})" if e.aborted else ""), flush=True)
    return out

