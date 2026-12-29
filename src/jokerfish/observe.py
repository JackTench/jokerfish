"""Encode a state and its legal actions as arrays for the network.

Everything on the table (cards, jokers, shop items, blinds, poker hands) becomes
an "entity": a bag of words plus a few numbers. Words include the card's own
description, so the network can relate cards that say similar things and there
is no table anywhere of what each joker does.
"""

import math
import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from .actions import MAX_SELECT, VERBS, Action
from .state import blind_progress, current_blind, number

VOCAB = 8192     # hashed words
TEXT_NUMBERS = 4  # numbers kept from each description, in reading order
RANKS = "23456789TJQKA"
FEATURES = 15 + TEXT_NUMBERS

_WORD = re.compile(r"[a-z]+|[+\-x]?\$?\d+(?:\.\d+)?%?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_word_ids: dict[str, int] = {}


def word_id(word: str) -> int:
    if word not in _word_ids:
        _word_ids[word] = zlib.crc32(word.encode()) % VOCAB
    return _word_ids[word]


def squash(x) -> float:
    """Signed log, so 5 chips and 5 billion both fit in a network input."""
    x = number(x)
    return math.copysign(math.log1p(abs(x)), x) / 5


@dataclass
class Observation:
    words: np.ndarray      # all entities' word ids, end to end
    offsets: np.ndarray    # where each entity's words start
    numbers: np.ndarray    # (entities, FEATURES)
    verbs: np.ndarray      # (actions,)
    subjects: np.ndarray   # (actions,) entity acted on; 0 is the global entity
    targets: np.ndarray    # (actions, MAX_SELECT) selected entities, -1 for none
    names: list[str] = field(default_factory=list)  # for game logs; '' if not worth naming


def card_name(card: dict) -> str:
    """Short and readable: H_A for the ace of hearts, otherwise the card's title."""
    if card["hidden"]:
        return "face-down card"
    extras = [str(v) for k, v in sorted(card["modifier"].items()) if k in ("edition", "seal")]
    if card["rank"]:
        extras += [str(card["modifier"]["enhancement"])] if "enhancement" in card["modifier"] else []
        extras += ["debuffed"] if card["debuff"] else []
    title = card["key"] if card["rank"] else card["label"]
    return f"{title} ({', '.join(extras)})" if extras else title


def _text(prefix: str, text: str) -> list[str]:
    return [prefix + w for w in _WORD.findall(text.lower())]


def _row(position=0.0, text="", **named) -> list[float]:
    """One entity's numbers. Slots are reused by kind; its words say which kind it is."""
    row = [0.0] * FEATURES
    row[0] = position
    for i, v in enumerate(named.values(), 1):
        row[i] = v
    for i, n in enumerate(_NUMBER.findall(text)[:TEXT_NUMBERS]):
        row[-TEXT_NUMBERS + i] = squash(n)
    return row


def _card_entity(zone: str, i: int, card: dict) -> tuple[list[str], list[float]]:
    words = [f"zone:{zone}", f"set:{card['set']}", f"key:{card['key']}"]
    if card["rank"]:
        words += [f"rank:{card['rank']}", f"suit:{card['suit']}"]
    words += [f"{k}:{v}" for k, v in sorted(card["modifier"].items())]
    words += ["debuffed"] * card["debuff"] + ["hidden"] * card["hidden"]
    words += _text("", f"{card['label']} {card['effect']}")
    rank = (RANKS.index(card["rank"]) + 1) / 13 if card["rank"] in list(RANKS) else 0.0
    return words, _row(i / 8, card["effect"], rank=rank, buy=card["buy"] / 10, sell=card["sell"] / 10)


def encode(s: dict, actions: list[Action]) -> Observation:
    r, blind = s["round"], current_blind(s)
    target = number(blind.get("score"))
    left = max(0.0, target - r.get("chips", 0.0))
    entities = [(
        [f"state:{s['state']}", f"deck:{s['deck']}", f"stake:{s['stake']}", f"on:{blind.get('type')}"],
        _row(
            ante=s["ante"] / 8, money=squash(s["money"]), rich=min(s["money"], 25) / 25,
            hands=r.get("hands_left", 0) / 4, discards=r.get("discards_left", 0) / 4,
            reroll=r.get("reroll_cost", 0) / 10, target=squash(target), left=squash(left),
            progress=blind_progress(s), deck=len(s["cards"]["cards"]) / 52,
            joker_room=(s["jokers"]["limit"] - len(s["jokers"]["cards"])) / 5,
            item_room=(s["consumables"]["limit"] - len(s["consumables"]["cards"])) / 2,
            hand_size=s["hand"]["limit"] / 8, round=s["round_num"] / 24,
        ),
    )]
    names, start = [""], {}
    for zone in ("hand", "jokers", "consumables", "shop", "vouchers", "packs", "pack", "cards"):
        start[zone] = len(entities)
        for i, card in enumerate(s[zone]["cards"]):
            # the deck is a pile, not a row: position there would mean nothing
            entities.append(_card_entity(zone, 0 if zone == "cards" else i, card))
            names.append("" if zone == "cards" else f"{zone}: {card_name(card)}")
    for name, h in sorted(s["hands"].items()):
        names.append(f"hand level: {name}")
        entities.append((
            ["zone:poker_hand", f"hand:{name}", *_text("", name)],
            _row(level=h.get("level", 1) / 10, chips=squash(h.get("chips")), mult=squash(h.get("mult")),
                 played=squash(h.get("played")), this_round=float(h.get("played_this_round", 0))),
        ))
    for name in ("small", "big", "boss"):
        b = s["blinds"].get(name) or {}
        names.append(f"blind: {b.get('name') or name}")
        effect, tag = b.get("effect", ""), b.get("tag_effect", "")
        entities.append((
            ["zone:blind", f"blind:{name}", f"status:{b.get('status')}", f"name:{b.get('name')}",
             *_text("", effect), *_text("tag:", f"{b.get('tag_name', '')} {tag}")],
            _row(0.0, f"{effect} {tag}", score=squash(b.get("score"))),
        ))
    for key, effect in s["used_vouchers"]:
        names.append(f"voucher: {key}")
        entities.append((["zone:owned_voucher", f"key:{key}", *_text("", effect)], _row(0.0, effect)))

    words, offsets = [], []
    for entity_words, _ in entities:
        offsets.append(len(words))
        words += [word_id(w) for w in entity_words]

    targets = np.full((len(actions), MAX_SELECT), -1, np.int16)
    for i, a in enumerate(actions):
        targets[i, : len(a.targets)] = [start["hand"] + t for t in a.targets]
    return Observation(
        np.array(words, np.int32), np.array(offsets, np.int32),
        np.array([row for _, row in entities], np.float32),
        np.array([VERBS.index(a.verb) for a in actions], np.int16),
        np.array([start[a.area] + a.index if a.area else 0 for a in actions], np.int16),
        targets, names,
    )
