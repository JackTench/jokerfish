import random
from collections import Counter

import numpy as np
import pytest

from helpers import area, raw_card, raw_state
from jokerfish.actions import Action
from jokerfish.lessons import HANDS, Table, classify, make_lessons
from jokerfish.observe import RANKS, encode
from jokerfish.state import visible_state

CHIPS = dict(zip(RANKS, [*range(2, 11), 10, 10, 10, 11]))
LEVELS = dict(zip(HANDS, [(5, 1), (10, 2), (20, 2), (30, 3), (30, 4), (35, 4), (40, 4), (60, 7), (100, 8)]))


def cards(text):
    return [(RANKS.index(c[1]), "DCHS".index(c[0])) for c in text.split()]


@pytest.mark.parametrize("text, name, scoring", [
    ("HA D3", "High Card", 1), ("HA DA C3", "Pair", 2), ("HA DA C3 S3 D9", "Two Pair", 4),
    ("H7 D7 C7", "Three of a Kind", 3), ("HA D2 C3 S4 D5", "Straight", 5),
    ("HT DJ CQ SK DA", "Straight", 5), ("HQ DK CA S2 D3", "High Card", 1),
    ("H2 H5 H7 H9 HK", "Flush", 5), ("H2 H5 H7 H9", "High Card", 1),
    ("H2 D2 C2 S9 D9", "Full House", 5), ("H2 D2 C2 S2 D9", "Four of a Kind", 4),
    ("H4 H5 H6 H7 H8", "Straight Flush", 5),
])
def test_classify(text, name, scoring):
    got, which = classify(cards(text))
    assert (got, len(which)) == (name, scoring)


def table(**over):
    deck = [f"{s}_{r}" for r in reversed(RANKS) for s in "SHCD"]
    random.Random(1).shuffle(deck)

    def card(key, **state):
        c = raw_card(key, effect=f"+{CHIPS[key[2]]} chips", **state)
        return c | {"label": "Base Card"}

    held = sorted(deck[:8], key=deck.index)
    hands = {n: {"level": 1, "chips": c, "mult": m} for n, (c, m) in LEVELS.items()}
    raw = raw_state(hand=area([card(k) for k in held]), hands=hands,
                    cards=area([card(k, hidden=True) for k in deck[8:]]))
    return encode(visible_state(raw | over), [Action("play", targets=(0,))])


def test_lessons_are_whole_correctly_scored_decks():
    made = make_lessons([(table(), 0.0)], 60, random.Random(0))
    assert len(made) == 60
    best = Counter()
    for obs, chips, weights in made:
        t = Table(obs)
        assert len(t.hand) == 8 and len(set(t.cards.values())) == 52  # nothing lost or doubled
        assert obs.numbers[t.hand, 0].tolist() == pytest.approx([i / 8 for i in range(8)])
        assert obs.targets.shape == (218, 5) and len(chips) == len(weights) == 218
        assert weights.sum() == pytest.approx(1)
        names = []
        for play, got in zip(obs.targets, chips):
            held = [t.cards[int(i)] for i in play if i >= 0]
            name, scoring = classify(held)
            names.append(name)
            base, mult = LEVELS[name]
            assert got == (base + sum(CHIPS[RANKS[held[i][0]]] for i in scoring)) * mult
        best.update(set(names))
    assert set(best) == set(HANDS)


def test_tables_with_jokers_or_bosses_are_not_used():
    joker = area([raw_card("j_joker", "JOKER", "+4 Mult")], limit=5)
    assert Table(table()).usable
    assert not Table(table(jokers=joker)).usable
    assert make_lessons([(table(jokers=joker), 0.0)], 10, random.Random(0)) == []
