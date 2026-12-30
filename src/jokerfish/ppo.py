"""Proximal Policy Optimisation: nudge the policy towards what went better than expected."""

import os
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .actions import VERBS
from .lessons import make_lessons
from .model import Net, collate, segment_entropy
from .observe import FEATURES, VOCAB, Observation

PLAY = VERBS.index("play")


@dataclass
class Step:
    obs: Observation
    action: int
    logp: float
    value: float
    reward: float = 0.0
    done: bool = False
    score: float = 0.0       # chips this action scored
    cut_short: bool = False  # the run was abandoned, not lost
    trial: bool = False      # not the policy's own pick: it tried its highest prediction


@dataclass
class PPOConfig:
    lr: float = 2.5e-4
    gamma: float = 0.997     # a run is hundreds of decisions, so look far ahead
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_weight: float = 0.5
    score_weight: float = 0.1
    epochs: int = 4
    minibatch: int = 128
    target_kl: float = 0.03
    grad_norm: float = 0.5
    replay_batches: int = 200  # 16 was too few to learn that a pair beats nothing
    lessons: int = 500           # fresh example tables made for each practice session
    lesson_batch: int = 8        # tables per practice batch, each with every play scored
    lesson_weight: float = 1.0
    anchor_batch: int = 8        # states per practice batch that hold the strategy still
    anchor_weight: float = 0.1
    trial_batches: int = 100     # batches of remembered trials after each update
    trial_batch: int = 16
    trial_weight: float = 0.1


def score_target(chips: float) -> float:
    return float(np.log1p(chips)) / 5


ARRAYS = ("words", "offsets", "numbers", "verbs", "subjects", "targets")


def save_examples(path: Path, obs: list[Observation], **extra: list) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, layout=[FEATURES, VOCAB, len(VERBS)], n_words=[len(o.words) for o in obs],
            n_entities=[len(o.offsets) for o in obs], n_actions=[len(o.verbs) for o in obs],
            **{k: np.array(v) for k, v in extra.items()},
            **{k: np.concatenate([getattr(o, k) for o in obs]) for k in ARRAYS})
    os.replace(tmp, path)


def load_examples(path: Path, *extra: str) -> tuple | None:
    """The observations, then each extra. None if missing or encoded differently."""
    if not path.exists():
        return None
    with np.load(path) as f:
        if f["layout"].tolist() != [FEATURES, VOCAB, len(VERBS)]:
            return None
        words, entities = np.cumsum(f["n_words"])[:-1], np.cumsum(f["n_entities"])[:-1]
        # older files hold one action each and do not say so
        actions = np.cumsum(f["n_actions"] if "n_actions" in f else np.ones_like(f["n_words"]))[:-1]
        cuts = dict(zip(ARRAYS, (words, entities, entities, actions, actions, actions)))
        # copies, so that dropping an old one really frees it
        parts = [[x.copy() for x in np.split(f[k], cuts[k])] for k in ARRAYS]
        return [Observation(*p) for p in zip(*parts)], *(f[k] for k in extra)


class ScoreMemory:
    """Past plays and what they scored.

    PPO must throw experience away once the policy changes, but "this hand with
    these jokers scored 1,240" stays true. Replaying it teaches the network how
    scoring works from far fewer games.
    """

    def __init__(self, size: int = 20_000):
        self.plays: deque[tuple[Observation, float]] = deque(maxlen=size)

    def add(self, steps: list[Step]) -> None:
        for s in steps:
            if s.obs.verbs[s.action] == PLAY and not s.cut_short:
                o, i = s.obs, slice(s.action, s.action + 1)
                only = Observation(o.words, o.offsets, o.numbers,
                                   o.verbs[i].copy(), o.subjects[i].copy(), o.targets[i].copy())
                self.plays.append((only, score_target(s.score)))

    def save(self, path: Path) -> None:
        if self.plays:
            save_examples(path, [o for o, _ in self.plays], scores=[t for _, t in self.plays])

    def load(self, path: Path) -> bool:
        """Returns False if there is nothing usable, e.g. the encoding has changed since."""
        saved = load_examples(path, "scores")
        if saved:
            self.plays.extend(zip(saved[0], saved[1].tolist()))
        return bool(saved)

    def train(self, net: Net, opt, recent: list[Observation], cfg: PPOConfig, device) -> dict:
        """Practise predicting scores, while holding on to the current strategy.

        Both share one network, so practice alone would scramble the policy. Each
        batch therefore also includes `recent` states, on which the policy and value
        must stay as they were (the idea behind Phasic Policy Gradient).
        `opt` must not be PPO's: its running averages would all but mute practice.
        """
        if len(self.plays) < cfg.minibatch:
            return {"replay_loss": 0.0, "replay_drift": 0.0}
        kept = []
        with torch.no_grad():
            for o in recent:
                logp, _, value = net(collate([o], device))
                kept.append((logp, value))
        plays = list(self.plays)
        lessons = make_lessons(plays, cfg.lessons, random.Random()) if cfg.lesson_batch else []
        losses, drifts = [], []
        for _ in range(cfg.replay_batches):
            sample = [plays[i] for i in np.random.randint(len(plays), size=cfg.minibatch)]
            _, guess, _ = net(collate([o for o, _ in sample], device))
            want = torch.tensor([t for _, t in sample], device=device)
            loss = F.smooth_l1_loss(guess, want)

            if lessons:
                taught = [lessons[i] for i in np.random.randint(len(lessons), size=cfg.lesson_batch)]
                _, guess, _ = net(collate([o for o, _, _ in taught], device))
                want = torch.as_tensor(np.log1p(np.concatenate([c for _, c, _ in taught])) / 5,
                                       dtype=torch.float32, device=device)
                share = torch.as_tensor(np.concatenate([w for _, _, w in taught]) / len(taught),
                                        dtype=torch.float32, device=device)
                loss = loss + cfg.lesson_weight * (
                    F.smooth_l1_loss(guess, want, reduction="none") * share).sum()

            idx = np.random.randint(len(recent), size=cfg.anchor_batch)
            logp, _, value = net(collate([recent[i] for i in idx], device))
            old_logp = torch.cat([kept[i][0] for i in idx])
            drift = (old_logp.exp() * (old_logp - logp)).sum() / len(idx)
            moved = F.smooth_l1_loss(value, torch.cat([kept[i][1] for i in idx]))

            opt.zero_grad(set_to_none=True)
            (loss + cfg.anchor_weight * (drift + moved)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_norm)
            opt.step()
            losses.append(loss.item())
            drifts.append(drift.item())
        return {"replay_loss": float(np.mean(losses)), "replay_drift": float(np.mean(drifts))}


class TrialMemory:
    """Trials, and how they turned out, to practise many times over.

    A trial is often a move the policy gives odds of 1 in 100,000. Seen once, even a
    great result barely changes that, and good trials of rare hands come only a few
    times per update.
    """

    def __init__(self, size: int = 2_000):
        self.trials: deque[tuple[Observation, int, float, float]] = deque(maxlen=size)

    def add(self, steps: list[Step], last_value: float, cfg: PPOConfig) -> None:
        for s, better in zip(steps, advantages(steps, last_value, cfg.gamma, cfg.lam)):
            if s.trial and not s.cut_short:
                self.trials.append((s.obs, s.action, float(better + s.value), s.value))

    def save(self, path: Path) -> None:
        if self.trials:
            obs, action, result, value = zip(*self.trials)
            save_examples(path, list(obs), action=action, result=result, value=value)

    def load(self, path: Path) -> bool:
        saved = load_examples(path, "action", "result", "value")
        if saved:
            self.trials.extend(zip(saved[0], *(x.tolist() for x in saved[1:])))
        return bool(saved)

    def train(self, net: Net, opt, recent: list[Observation], cfg: PPOConfig, device) -> dict:
        """Make trials that beat expectations likelier, and ones that fell short less so.

        `recent` states hold everything else still, as in ScoreMemory.train, and `opt`
        must again not be shared.
        """
        if len(self.trials) < cfg.trial_batch or not recent:
            return {"trial_drift": 0.0}
        kept = []
        with torch.no_grad():
            for o in recent:
                logp, _, value = net(collate([o], device))
                kept.append((logp, value))
        trials = list(self.trials)
        spread = float(np.std([result - value for _, _, result, value in trials])) + 1e-6
        drifts = []
        for _ in range(cfg.trial_batches):
            sample = [trials[i] for i in np.random.randint(len(trials), size=cfg.trial_batch)]
            b = collate([t[0] for t in sample], device)
            logp, _, value = net(b)
            logp = logp[b.first + torch.tensor([t[1] for t in sample], device=device)]
            result = torch.tensor([t[2] for t in sample], dtype=torch.float32, device=device)
            better = ((result - value.detach()) / spread).clamp(-3, 3)
            # A move already below 1 in 1,000 need not go lower, and pushing it there
            # without end would swamp everything else.
            moves = torch.where((better > 0) | (logp > -7), logp, logp.detach())
            loss = -cfg.trial_weight * (better * moves).mean()

            idx = np.random.randint(len(recent), size=cfg.anchor_batch)
            logp, _, value = net(collate([recent[i] for i in idx], device))
            old_logp = torch.cat([kept[i][0] for i in idx])
            drift = (old_logp.exp() * (old_logp - logp)).sum() / len(idx)
            moved = F.smooth_l1_loss(value, torch.cat([kept[i][1] for i in idx]))
            opt.zero_grad(set_to_none=True)
            (loss + cfg.anchor_weight * (drift + moved)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_norm)
            opt.step()
            drifts.append(drift.item())
        return {"trial_drift": float(np.mean(drifts))}


def advantages(steps: list[Step], last_value: float, gamma: float, lam: float) -> np.ndarray:
    """Generalised advantage estimation, backwards over consecutive runs."""
    out, running, next_value = np.zeros(len(steps), np.float32), 0.0, last_value
    for i in reversed(range(len(steps))):
        s = steps[i]
        if s.done:
            # A crash is not a mistake: assume the run would have gone as expected.
            running, next_value = 0.0, s.value if s.cut_short else 0.0
        delta = s.reward + gamma * next_value - s.value
        running = delta + gamma * lam * running
        out[i], next_value = running, s.value
    return out


def update(net: Net, opt, steps: list[Step], last_value: float, cfg: PPOConfig, device) -> dict:
    adv = advantages(steps, last_value, cfg.gamma, cfg.lam)
    returns = adv + np.array([s.value for s in steps], np.float32)
    old_logp = np.array([s.logp for s in steps], np.float32)
    chosen = np.array([s.action for s in steps])
    is_play = np.array([s.obs.verbs[s.action] == PLAY for s in steps])
    score = np.array([score_target(s.score) for s in steps], np.float32)
    own_pick = np.array([not s.trial for s in steps])
    norm_adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    def pick(x, idx):
        return torch.as_tensor(x[idx], device=device)

    logs, stop, epochs = [], False, 0
    net.train()
    for _ in range(cfg.epochs):
        order = np.random.permutation(len(steps))
        for idx in np.array_split(order, max(1, len(order) // cfg.minibatch)):
            b = collate([steps[i].obs for i in idx], device)
            logp_all, score_all, value = net(b)
            at = b.first + pick(chosen, idx)
            logp, a = logp_all[at], pick(norm_adv, idx)
            change = logp - pick(old_logp, idx)
            ratio = change.exp()
            policy = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value_loss = F.smooth_l1_loss(value, pick(returns, idx))
            entropy = segment_entropy(logp_all, b.owner, len(idx)).mean()
            played = pick(is_play, idx).float()
            score_loss = (F.smooth_l1_loss(score_all[at], pick(score, idx), reduction="none")
                          * played).sum() / played.sum().clamp(min=1)
            loss = (policy + cfg.value_weight * value_loss
                    + cfg.score_weight * score_loss - cfg.entropy * entropy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_norm)
            opt.step()
            # Trials are often moves the policy thought unlikely, whose odds move a lot.
            # They would end every update early if they counted towards this limit.
            mine = pick(own_pick, idx).float()
            kl = (((ratio - 1 - change) * mine).sum() / mine.sum().clamp(min=1)).item()
            logs.append((policy.item(), value_loss.item(), score_loss.item(), entropy.item(), kl))
            if kl > cfg.target_kl:
                stop = True
                break
        epochs += 1
        if stop:
            break
    net.eval()
    spread = float(np.var(returns))
    names = ("policy_loss", "value_loss", "score_loss", "entropy", "kl")
    return dict(zip(names, map(float, np.mean(logs, 0)))) | {
        "epochs": epochs,
        "explained_variance": 1 - float(np.var(adv)) / spread if spread > 0 else 0.0,
    }
