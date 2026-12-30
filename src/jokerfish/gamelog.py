"""One file per game: what the bot saw, did, expected and got.

Each file is JSON Lines: a "game" line, a "decision" line per choice, then a
"result" line (missing if training was stopped mid-game).
"""

import json
import time
from pathlib import Path

import numpy as np

from .actions import Action
from .observe import card_name
from .state import current_blind

ALTERNATIVES = 5  # runner-up actions recorded
REASONS = 6       # strongest influences recorded


def describe(state: dict, action: Action) -> str:
    cards = " ".join(card_name(state["hand"]["cards"][t]) for t in action.targets)
    name = card_name(state[action.area]["cards"][action.index]) if action.area else ""
    return " ".join(x for x in (action.verb, name, "on" if name and cards else "", cards) if x)


def snapshot(s: dict) -> dict:
    """What was on the table, leaving out whatever is empty."""
    blind, r = current_blind(s), s["round"]
    out = {
        "state": s["state"], "ante": int(s["ante"]), "blind": blind.get("name"),
        "blind_effect": blind.get("effect"), "target": blind.get("score"),
        "chips": r.get("chips"), "money": s["money"],
        "hands_left": r.get("hands_left"), "discards_left": r.get("discards_left"),
    }
    for zone in ("hand", "jokers", "consumables", "shop", "vouchers", "packs", "pack"):
        out[zone] = [card_name(c) for c in s[zone]["cards"]]
    out["hand_levels"] = {k: h["level"] for k, h in sorted(s["hands"].items()) if h.get("level", 1) > 1}
    return {k: v for k, v in out.items() if v not in (None, "", [], {})}


class GameLog:
    def __init__(self, run: Path, env, source: str, trained_on: int | None = None):
        now = time.localtime()
        folder = run / "games" / time.strftime("%Y-%m-%d", now)
        folder.mkdir(parents=True, exist_ok=True)
        self.env, self.n = env, 0
        self.path = folder / f"{time.strftime('%H%M%S', now)}-{env.episode.seed}.jsonl"
        self._file = open(self.path, "w", buffering=1)
        self._write("game", seed=env.episode.seed, deck=env.deck, stake=env.stake, source=source,
                    started=time.strftime("%Y-%m-%dT%H:%M:%S%z", now), trained_on_decisions=trained_on,
                    practice_from_ante=env.episode.practice or None)

    def _write(self, kind: str, **data) -> None:
        self._file.write(json.dumps({"kind": kind} | data) + "\n")

    def decision(self, state, actions, obs, thought, sway: dict[int, float], reward: float,
                 trial: bool = False) -> None:
        self.n += 1

        def option(i: int) -> dict:
            expected = {"expected_chips": round(float(thought.scores[i]))} if actions[i].verb == "play" else {}
            return {"action": describe(state, actions[i]), "chance": round(float(thought.probs[i]), 4)} | expected

        i = thought.choice
        others = [int(j) for j in np.argsort(-thought.probs)[: ALTERNATIVES + 1] if j != i]
        strongest = sorted(sway.items(), key=lambda kv: -abs(kv[1]))[:REASONS]
        chosen = option(i)
        if actions[i].verb == "play":
            chosen["actual_chips"] = self.env.last_score
        self._write(
            "decision", n=self.n, saw=snapshot(state), chose=chosen,
            options=len(actions), alternatives=[option(j) for j in others[:ALTERNATIVES]],
            influences=[{"what": obs.names[e], "effect": round(v, 3)} for e, v in strongest],
            expected_future_reward=round(thought.value, 3), reward=round(reward, 4),
            **({"trial": True} if trial else {}),
            **({"then": self.env.forced} if self.env.forced else {}),
        )

    def close(self) -> None:
        e = self.env.episode
        self._write("result", won=e.won, ante=e.ante, blinds=e.blinds, skips=e.skips, decisions=self.n,
                    reward=round(e.reward, 3), aborted=e.aborted, seconds=round(time.time() - e.started, 1))
        self._file.close()


def find_game(run: Path, which: str | None) -> Path:
    if which and Path(which).is_file():
        return Path(which)
    found = sorted((run / "games").glob(f"*/*{which or ''}.jsonl"))
    if not found:
        raise SystemExit(f"No logged game {which or ''} in {run / 'games'}")
    return found[-1]


def show(path: Path) -> None:
    print(path)
    for line in open(path):
        d = json.loads(line)
        if d["kind"] == "game":
            print(f"Seed {d['seed']}, {d['deck']} deck, {d['stake']} stake ({d['source']})"
                  + (f", practice from ante {d['practice_from_ante']}" if d.get("practice_from_ante") else ""))
        elif d["kind"] == "result":
            end = "WON" if d["won"] else f"abandoned: {d['aborted']}" if d["aborted"] else "lost"
            print(f"\n{end} at ante {d['ante']} with {d['blinds']} blinds beaten, {d['decisions']} decisions")
        else:
            saw, c = d["saw"], d["chose"]
            print(f"\n{d['n']}. {saw['state']}, ante {saw['ante']}, {saw.get('blind', '?')}: "
                  f"{saw.get('chips', 0):,.0f}/{saw.get('target', 0):,.0f} chips, ${saw['money']:.0f}")
            for zone in ("hand", "jokers", "consumables", "shop", "vouchers", "packs", "pack"):
                if zone in saw:
                    print(f"   {zone}: {', '.join(saw[zone])}")
            chips = (f", expected {c['expected_chips']:,} chips, got {c['actual_chips']:,.0f}"
                     if "actual_chips" in c else "")
            print(f"   => {c['action']}  ({c['chance']:.1%} of {d['options']} options{chips})"
                  + (" [trying its highest prediction]" if d.get("trial") else ""))
            for a in d["alternatives"][:3]:
                print(f"      or {a['action']} ({a['chance']:.1%})")
            for word, sign in (("for", 1), ("against", -1)):
                why = [f"{x['what']} ({x['effect']:+.2f})" for x in d["influences"] if x["effect"] * sign > 0]
                if why:
                    print(f"      swayed {word} it by {', '.join(why)}")
