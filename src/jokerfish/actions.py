"""Enumerate every legal action in a state.

This file knows the *rules* (what the game will accept) and nothing about
strategy. Every legal choice is offered, including the terrible ones.
"""

import json
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

MAX_SELECT = 5  # Balatro never lets you select more than five cards
VERBS = (
    "select", "skip", "play", "discard", "use", "sell", "swap_joker", "buy",
    "reroll", "next_round", "pack", "skip_pack", "cash_out",
)


@dataclass(frozen=True)
class Action:
    verb: str
    area: str | None = None      # where the subject lives, e.g. "shop"
    index: int | None = None     # which card there is acted on
    targets: tuple[int, ...] = ()  # hand cards selected along with it

    def request(self, n_jokers: int = 0) -> tuple[str, dict]:
        """The API method and parameters that carry out this action."""
        i, cards = self.index, list(self.targets)
        match self.verb:
            case "play" | "discard":
                return self.verb, {"cards": cards}
            case "use":
                return "use", {"consumable": i} | ({"cards": cards} if cards else {})
            case "sell":
                return "sell", {"joker" if self.area == "jokers" else "consumable": i}
            case "buy":
                return "buy", {{"shop": "card", "vouchers": "voucher", "packs": "pack"}[self.area]: i}
            case "pack":
                return "pack", {"card": i} | ({"targets": cards} if cards else {})
            case "skip_pack":
                return "pack", {"skip": True}
            case "swap_joker":
                order = list(range(n_jokers))
                order[i], order[i + 1] = order[i + 1], order[i]
                return "rearrange", {"jokers": order}
        return self.verb, {}


class TargetRules:
    """How many hand cards each consumable needs.

    Not a lookup table: the first guess is read from the card's own text, then
    corrected by the game's error message and remembered in `path`.
    """

    def __init__(self, path: Path | None = None):
        self.path = path
        self.known: dict[str, list[int]] = {}
        if path and path.exists():
            self.known = json.loads(path.read_text())

    def limits(self, card: dict) -> tuple[int, int]:
        if card["key"] in self.known:
            return tuple(self.known[card["key"]])
        text = card["effect"].lower()
        if m := re.search(r"select\s*(\d+)\s*card", text):
            return int(m[1]), int(m[1])
        if m := re.search(r"(\d+)\s*selected\s*card", text):
            return 1, int(m[1])
        return 0, 0

    def learn(self, card: dict, message: str) -> bool:
        lo, hi = self.limits(card)
        if m := re.search(r"exactly (\d+)", message):
            new = (int(m[1]), int(m[1]))
        elif m := re.search(r"requires (\d+)-(\d+)", message):
            new = (int(m[1]), int(m[2]))
        elif m := re.search(r"at least (\d+)", message):
            new = (int(m[1]), max(hi, int(m[1])))
        elif m := re.search(r"at most (\d+)", message):
            new = (min(lo, int(m[1])), int(m[1]))
        elif "requires card selection" in message:
            new = (1, max(hi, 1))
        else:
            return False
        if new == (lo, hi):
            return False
        self.known[card["key"]] = list(new)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.known, indent=1, sort_keys=True))
        return True


def _subsets(n: int, lo: int, hi: int):
    for k in range(lo, min(hi, n) + 1):
        yield from combinations(range(n), k)


def _usable(s: dict, card: dict, tarot_used: bool) -> bool:
    """Mirror the game's own can_use check.

    The API skips it for pack cards, and forcing an unusable card can crash or
    hang the game (Hex with no jokers to pick from, for instance).
    """
    owned = card in s["consumables"]["cards"]  # using it frees the slot it sits in
    jokers = s["jokers"]["cards"]
    joker_room = len(jokers) < s["jokers"]["limit"]
    if card["set"] == "JOKER":
        return joker_room
    key = card["key"]
    if key in ("c_hex", "c_ectoplasm", "c_wheel_of_fortune"):
        return any(not j["modifier"].get("edition") for j in jokers)
    if key == "c_ankh":
        return bool(jokers) and joker_room
    if key in ("c_judgement", "c_soul", "c_wraith"):
        return joker_room
    if key in ("c_fool", "c_emperor", "c_high_priestess"):
        room = owned or len(s["consumables"]["cards"]) < s["consumables"]["limit"]
        return room and (key != "c_fool" or tarot_used)
    if key in ("c_familiar", "c_grim", "c_incantation", "c_immolate", "c_sigil", "c_ouija"):
        return len(s["hand"]["cards"]) > 1
    return True


def legal_actions(
    s: dict, rules: TargetRules, *, allow_swap: bool = True, tarot_used: bool = False
) -> list[Action]:
    state, money = s["state"], s["money"]
    hand = s["hand"]["cards"]
    out: list[Action] = []

    if state == "BLIND_SELECT":
        out.append(Action("select"))
        on_deck = [b for b in s["blinds"].values() if b.get("status") == "SELECT"]
        if on_deck and on_deck[0].get("type") != "BOSS":
            out.append(Action("skip"))

    elif state == "ROUND_EVAL":
        out.append(Action("cash_out"))

    elif state == "SMODS_BOOSTER_OPENED":
        out.append(Action("skip_pack"))
        for i, card in enumerate(s["pack"]["cards"]):
            if not _usable(s, card, tarot_used):
                continue
            lo, hi = rules.limits(card)
            for t in _subsets(len(hand), lo, hi):
                # Aura cannot be put on a card that already has an edition
                if card["key"] == "c_aura" and hand[t[0]]["modifier"].get("edition"):
                    continue
                out.append(Action("pack", "pack", i, t))

    elif state in ("SELECTING_HAND", "SHOP"):
        if state == "SELECTING_HAND":
            most = min(MAX_SELECT, s["hand"]["select"] or MAX_SELECT)
            picks = list(_subsets(len(hand), 1, most))
            if s["round"].get("hands_left", 0) > 0:
                out += [Action("play", targets=t) for t in picks]
            if s["round"].get("discards_left", 0) > 0:
                out += [Action("discard", targets=t) for t in picks]
        else:
            out.append(Action("next_round"))
            if s["round"].get("reroll_cost", 0) <= money:
                out.append(Action("reroll"))
            room = {
                "JOKER": len(s["jokers"]["cards"]) < s["jokers"]["limit"],
                **dict.fromkeys(
                    ("TAROT", "PLANET", "SPECTRAL"),
                    len(s["consumables"]["cards"]) < s["consumables"]["limit"],
                ),
            }
            for area in ("shop", "vouchers", "packs"):
                for i, card in enumerate(s[area]["cards"]):
                    if card["buy"] <= max(money, 0) and room.get(card["set"], True):
                        out.append(Action("buy", area, i))

        for i, card in enumerate(s["consumables"]["cards"]):
            lo, hi = rules.limits(card)
            if (hi and state == "SHOP") or not _usable(s, card, tarot_used):
                continue  # targets need a hand, which the shop does not have
            out += [Action("use", "consumables", i, t) for t in _subsets(len(hand), lo, hi)]
        for area in ("jokers", "consumables"):
            for i, card in enumerate(s[area]["cards"]):
                if not card["modifier"].get("eternal"):
                    out.append(Action("sell", area, i))
        if allow_swap:  # joker order changes scoring; neighbour swaps reach any order
            out += [Action("swap_joker", "jokers", i) for i in range(len(s["jokers"]["cards"]) - 1)]
    return out
