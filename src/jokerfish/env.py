"""One Balatro instance as a reinforcement-learning environment."""

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .actions import Action, TargetRules, legal_actions
from .client import ApiError, Client, GameGone, NoReply
from .state import blind_progress, visible_state

DECISION_STATES = {"BLIND_SELECT", "SELECTING_HAND", "ROUND_EVAL", "SHOP", "SMODS_BOOSTER_OPENED"}
SEED_ALPHABET = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"


@dataclass
class Rewards:
    """The whole of what the agent is told about being good at Balatro."""

    score: float = 0.5    # spread over reaching a blind's required score
    blind: float = 1.0    # beating a blind
    win: float = 10.0     # beating the ante 8 boss


@dataclass
class Episode:
    seed: str
    ante: int = 1
    blinds: int = 0
    skips: int = 0
    steps: int = 0
    reward: float = 0.0
    won: bool = False
    aborted: str = ""     # why the run was cut short, if it was
    practice: int = 0     # ante it was started from, if from a save point
    started: float = field(default_factory=time.time)


class Stuck(Exception):
    """The game stopped making progress; the run has to be abandoned."""


def random_seed(rng: random.Random) -> str:
    return "".join(rng.choices(SEED_ALPHABET, k=8))


class BalatroEnv:
    def __init__(
        self, client: Client, rules: TargetRules, deck: str = "GHOST", stake: str = "WHITE",
        rewards: Rewards | None = None, max_swaps: int = 5, max_steps: int = 3000,
    ):
        self.client, self.rules = client, rules
        self.deck, self.stake = deck, stake
        self.rewards = rewards or Rewards()
        self.max_swaps, self.max_steps = max_swaps, max_steps
        self.state: dict = {}
        self.actions: list[Action] = []
        self.episode = Episode("")
        self.last_score = 0.0  # chips scored by the most recent action
        self.forced: list[str] = []  # moves made without asking since then

    # -- running a game ----------------------------------------------------

    def reset(self, seed: str) -> None:
        for _ in range(10):
            self.client.wait_until_up()
            try:
                self.client.call("menu")
                raw = self.client.call("start", deck=self.deck, stake=self.stake, seed=seed)
                self._begin(Episode(seed), raw)
                return
            except (ApiError, NoReply, GameGone, Stuck) as e:
                print(f"Could not start a run ({e}); retrying", flush=True)
                time.sleep(2)
        raise RuntimeError("Balatro is running but refuses to start a run")

    def resume(self, path: Path) -> bool:
        """Start from a save point. Returns False if it will not load."""
        self.client.wait_until_up()
        try:
            self.client.call("menu")
            self.client.call("load", path=str(path))
            raw = self._hold_still()
            seed = path.stem.split("-")[0]
            self._begin(Episode(seed, practice=int(raw["ante_num"])), raw)
        except (ApiError, NoReply, GameGone, Stuck) as e:
            print(f"Could not load {path.name} ({e})", flush=True)
            return False
        return self.state["state"] != "GAME_OVER"

    def save_game(self, path: Path) -> bool:
        try:
            self.client.call("save", path=str(path))
        except (ApiError, NoReply, GameGone) as e:
            print(f"Could not save {path.name} ({e})", flush=True)
            return False
        return path.exists()

    def _begin(self, episode: Episode, raw: dict) -> None:
        self.episode = episode
        # After a save, assume no Tarot or Planet was used: at worst The Fool is not
        # offered from a pack until the next one is.
        self._swaps, self._tarot_used = 0, False
        self._tag_pack = self._late_reply = False
        self._rejected: set[Action] = set()
        self._observe(self._settle(raw))
        self._advance_forced()

    def step(self, action: Action) -> tuple[float, bool]:
        """Act, then play out any forced moves. Returns (reward, run finished)."""
        self.forced = []
        try:
            reward, done = self._apply(action)
            score = self.last_score
            if not done:
                extra, done = self._advance_forced()
                reward += extra
            self.last_score = score
        except (NoReply, GameGone, Stuck) as e:
            self.episode.aborted = str(e) or type(e).__name__
            reward, done = 0.0, True
        self.episode.reward += reward
        return reward, done

    # -- internals ---------------------------------------------------------

    def _advance_forced(self) -> tuple[float, bool]:
        """A single legal action is not a decision, so do not ask the agent."""
        total, done = 0.0, False
        while not done and len(self.actions) == 1:
            self.forced.append(self.actions[0].verb)
            reward, done = self._apply(self.actions[0])
            total += reward
        return total, done

    def _apply(self, action: Action) -> tuple[float, bool]:
        before = self.state
        self.episode.steps += 1
        self.last_score = 0.0
        if self.episode.steps > self.max_steps:
            raise Stuck("step limit")
        method, params = action.request(len(before["jokers"]["cards"]))
        # The mod only answers `pack` once the shop is back, which never happens for
        # packs opened by a skip tag. Those calls work but are silent: do not wait long.
        silent = method == "pack" and self._tag_pack
        try:
            raw = self.client.call(method, timeout=1.5 if silent else 20, **params)
        except NoReply:
            raw = self.client.call("gamestate")
            if visible_state(raw) == before:
                raise
            # The unsent answer is delivered late, to some call made in a later shop.
            self._late_reply = True
        except ApiError as e:
            return self._refused(action, e)

        self._note(action, before)
        if method == "skip" or (method == "cash_out" and self._late_reply):
            raw = self._hold_still()
            self._late_reply = self._late_reply and method != "cash_out"
        raw = self._settle(raw)
        if raw["state"] == "SMODS_BOOSTER_OPENED" and before["state"] == "BLIND_SELECT":
            self._tag_pack = True
        elif raw["state"] != "SMODS_BOOSTER_OPENED":
            self._tag_pack = False
        self._observe(raw)
        return self._reward(before, action)

    def _refused(self, action: Action, error: ApiError) -> tuple[float, bool]:
        """Our idea of legal was wrong: learn from the message and choose again."""
        learned = action.index is not None and self.rules.learn(
            self.state[action.area]["cards"][action.index], error.message
        )
        if not learned:
            self._rejected.add(action)
        self._observe(self._settle(self.client.call("gamestate")), keep_rejected=True)
        return 0.0, self.state["state"] == "GAME_OVER"

    def _note(self, action: Action, before: dict) -> None:
        if action.verb == "swap_joker":
            self._swaps += 1
        elif action.verb in ("play", "discard", "next_round", "select", "reroll"):
            self._swaps = 0
        if action.verb in ("use", "pack"):
            card = before[action.area]["cards"][action.index]
            if card["set"] in ("TAROT", "PLANET") and card["key"] != "c_fool":
                self._tarot_used = True

    def _hold_still(self, quiet: float = 0.4, patience: float = 5.0) -> dict:
        """Poll until nothing has changed for `quiet` seconds.

        `skip` answers just before the tag it earned takes effect. Acting in that
        gap can crash the game.
        """
        deadline, since = time.time() + patience, time.time()
        raw = self.client.call("gamestate")
        while time.time() - since < quiet and time.time() < deadline:
            time.sleep(0.05)
            new = self.client.call("gamestate")
            if new != raw:
                raw, since = new, time.time()
        return raw

    def _settle(self, raw: dict, patience: float = 20.0) -> dict:
        """Wait out animations until the game wants a decision."""
        deadline = time.time() + patience
        hand_deadline = time.time() + 3
        while True:
            state = raw.get("state")
            if state == "GAME_OVER":
                return raw
            if state in DECISION_STATES:
                if state != "SMODS_BOOSTER_OPENED":
                    return raw
                # Tarot and Spectral packs deal a hand a moment after opening.
                cards = (raw.get("pack") or {}).get("cards") or []
                needs_hand = any(c.get("set") in ("TAROT", "SPECTRAL") for c in cards)
                has_hand = bool((raw.get("hand") or {}).get("cards"))
                if cards and (has_hand or not needs_hand or time.time() > hand_deadline):
                    return raw
            if time.time() > deadline:
                raise Stuck(f"stuck in state {state}")
            time.sleep(0.05)
            raw = self.client.call("gamestate")

    def _observe(self, raw: dict, keep_rejected: bool = False) -> None:
        if not keep_rejected:
            self._rejected = set()
        new = visible_state(raw)
        self.state = new
        self.episode.ante = max(self.episode.ante, int(new["ante"]))
        legal = legal_actions(
            new, self.rules, allow_swap=self._swaps < self.max_swaps, tarot_used=self._tarot_used
        )
        self.actions = [a for a in legal if a not in self._rejected]
        if not self.actions and new["state"] != "GAME_OVER":
            raise Stuck(f"no legal actions in {new['state']}")

    def _reward(self, before: dict, action: Action) -> tuple[float, bool]:
        now, r = self.state, self.rewards
        reward, done = 0.0, now["state"] == "GAME_OVER"
        if action.verb == "skip":
            self.episode.skips += 1
        if before["state"] == "SELECTING_HAND":
            had = blind_progress(before)
            scored = now["round"].get("chips", 0.0) - before["round"].get("chips", 0.0)
            self.last_score = max(0.0, scored) if action.verb == "play" else 0.0
            if now["state"] in ("ROUND_EVAL", "SHOP"):
                reward += r.score * (1 - had) + r.blind
                self.episode.blinds += 1
            else:
                reward += r.score * (blind_progress(now) - had)
        if now["won"]:
            self.episode.won = done = True
            reward += r.win
        return reward, done
