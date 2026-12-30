"""Teach what the poker hands are, using varied example hands with correct scores.

This is the one place that builds in poker knowledge, agreed with the user because the
bot was not finding straights and flushes by itself. It says what each hand *is* and
what it scores, never when to go for one.

Lessons are made by swapping cards around inside remembered plays, because lessons in
invented game states did not carry over to real ones.
"""

import random
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations

import numpy as np

from .actions import MAX_SELECT, VERBS
from .observe import RANKS, TEXT_NUMBERS, Observation, word_id

MAX_HAND = 9  # bigger hands have too many plays to list
HANDS = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush",
         "Full House", "Four of a Kind", "Straight Flush")
SHAPES = {"Pair": [2], "Two Pair": [2, 2], "Three of a Kind": [3], "Full House": [3, 2],
          "Four of a Kind": [4]}
_RANK = {word_id(f"rank:{r}"): i for i, r in enumerate(RANKS)}
_SUIT = {word_id(f"suit:{s}"): i for i, s in enumerate("DCHS")}  # the game sorts ties S H C D
_HAND = {word_id(f"hand:{name}"): name for name in HANDS}
_IN_HAND, _IN_DECK, _JOKER = word_id("zone:hand"), word_id("zone:cards"), word_id("zone:jokers")
_HIDDEN, _PLAIN = word_id("hidden"), word_id("set:DEFAULT")
_UNUSUAL = {word_id("on:BOSS"), word_id("deck:PLASMA")}  # hands can score differently here
PLAIN_WORDS = 9  # zone, set, key, rank, suit, "base card", "+10 chips"; more means a modifier


def classify(cards: list[tuple[int, int]]) -> tuple[str, list[int]]:
    """Name a play of (rank, suit) cards and say which of them score."""
    ranks = Counter(r for r, _ in cards)
    groups = sorted(ranks.values(), reverse=True) + [0]
    spread = sorted(ranks)
    flush = len(cards) == 5 and len({s for _, s in cards}) == 1
    straight = len(spread) == 5 and (spread[4] - spread[0] == 4 or spread == [0, 1, 2, 3, 12])
    everything = list(range(len(cards)))

    def of_size(n):
        return [i for i, (r, _) in enumerate(cards) if ranks[r] >= n]

    if flush and straight:
        return "Straight Flush", everything
    if groups[0] >= 4:
        return "Four of a Kind", of_size(4)
    if groups[:2] == [3, 2]:
        return "Full House", everything
    if flush:
        return "Flush", everything
    if straight:
        return "Straight", everything
    if groups[0] == 3:
        return "Three of a Kind", of_size(3)
    if groups[0] == 2:
        return "Two Pair" if groups[1] == 2 else "Pair", of_size(2)
    return "High Card", [max(everything, key=lambda i: cards[i][0])]


class Table:
    """A remembered play, taken apart so that its cards can be moved."""

    def __init__(self, obs: Observation):
        self.obs = obs
        ends = [*obs.offsets[1:].tolist(), len(obs.words)]
        self.words = [obs.words[a:b].tolist() for a, b in zip(obs.offsets.tolist(), ends)]
        self.hand = [i for i, w in enumerate(self.words) if w[0] == _IN_HAND]
        self.cards = {}  # plain cards anywhere: entity -> (rank, suit)
        self.levels = {}  # hand name -> (chips, mult)
        # each card's chips are the first number in its own description
        self.chips = np.rint(np.expm1(obs.numbers[:, -TEXT_NUMBERS].astype(np.float64) * 5)).tolist()
        for i, w in enumerate(self.words):
            if w[0] in (_IN_HAND, _IN_DECK) and w[1] == _PLAIN:
                if len(w) == PLAIN_WORDS + (w[0] == _IN_DECK):
                    self.cards[i] = (_RANK[w[3]], _SUIT[w[4]])
            elif len(w) > 1 and w[1] in _HAND:
                chips, mult = np.expm1(obs.numbers[i][2:4].astype(np.float64) * 5)
                self.levels[_HAND[w[1]]] = (round(chips), round(mult))
        self.usable = (
            not any(w[0] == _JOKER for w in self.words) and not _UNUSUAL & set(self.words[0])
            and len(self.levels) == len(HANDS) and all(i in self.cards for i in self.hand))

    def score(self, played: list[int]) -> float:
        name, scoring = classify([self.cards[i] for i in played])
        chips, mult = self.levels[name]
        return (chips + sum(self.chips[played[i]] for i in scoring)) * mult

    def find(self, name: str, rng: random.Random) -> list[int] | None:
        """Random cards, from the hand or deck, that make exactly this poker hand."""
        by_rank, by_suit = defaultdict(list), defaultdict(list)
        for i, (r, s) in self.cards.items():
            by_rank[r].append(i)
            by_suit[s].append(i)
        if name in SHAPES or name == "High Card":
            picked = []
            for n in SHAPES.get(name, []):
                ranks = [r for r, c in by_rank.items() if len(c) >= n and not set(c) & set(picked)]
                if not ranks:
                    return None
                picked += rng.sample(by_rank[rng.choice(ranks)], n)
            others = [i for i in self.cards if i not in picked]
            fewest = 0 if picked else 1
            extra = rng.randint(fewest, 5 - len(picked))
            picked += rng.sample(others, min(extra, len(others)))
        elif name == "Flush":
            suits = [c for c in by_suit.values() if len(c) >= 5]
            if not suits:
                return None
            picked = rng.sample(rng.choice(suits), 5)
        else:
            low = rng.randrange(-1, 9)  # -1 is the ace-low straight
            suit = rng.randrange(4)
            picked = []
            for r in range(low, low + 5):
                fits = [i for i in by_rank[r % 13] if name == "Straight" or self.cards[i][1] == suit]
                if not fits:
                    return None
                picked.append(rng.choice(fits))
        return picked if classify([self.cards[i] for i in picked])[0] == name else None

    def deal(self, wanted: list[int], rng: random.Random) -> Observation | None:
        """The same table, but holding the wanted cards, and playing them."""
        if len(self.hand) < len(wanted):
            return None
        rest = [i for i in self.hand if i not in wanted]
        keep = rng.sample(rest, len(self.hand) - len(wanted))
        hand = sorted(wanted + keep, key=lambda i: self.cards[i], reverse=True)
        leaving = [i for i in self.hand if i not in hand]
        arriving = [i for i in hand if i not in self.hand]
        source = list(range(len(self.words)))  # which old entity now sits in each place
        for place, i in zip(self.hand, hand):
            source[place] = i
        for place, i in zip(arriving, leaving):
            source[place] = i
        words = [list(self.words[i]) for i in source]
        numbers = self.obs.numbers[source].copy()
        for position, place in enumerate(self.hand):
            words[place] = [_IN_HAND] + [w for w in words[place][1:] if w != _HIDDEN]
            numbers[place, 0] = position / 8
        for place in arriving:
            words[place] = [_IN_DECK, *words[place][1:5], _HIDDEN, *words[place][5:]]
            numbers[place, 0] = 0.0
        targets = np.full((1, self.obs.targets.shape[1]), -1, np.int16)
        targets[0, : len(wanted)] = [p for p, i in zip(self.hand, hand) if i in wanted]
        return Observation(
            np.array([w for ws in words for w in ws], np.int32),
            np.cumsum([0] + [len(w) for w in words[:-1]]).astype(np.int32), numbers,
            np.array([VERBS.index("play")], np.int16), np.zeros(1, np.int16), targets)


def every_play(obs: Observation) -> tuple[Observation, np.ndarray, np.ndarray]:
    """The same table with every possible play as an action, what each would score, and
    how much each should count.

    Half the weight is shared equally between plays and half equally between the kinds
    of hand present. Otherwise a flush, often 1 play in 218, would hardly count.
    """
    table = Table(obs)
    plays = [c for n in range(1, MAX_SELECT + 1) for c in combinations(table.hand, n)]
    targets = np.full((len(plays), MAX_SELECT), -1, np.int16)
    for i, play in enumerate(plays):
        targets[i, : len(play)] = play
    names = [classify([table.cards[i] for i in play])[0] for play in plays]
    each = Counter(names)
    weights = np.array([0.5 / len(plays) + 0.5 / len(each) / each[n] for n in names])
    return (
        replace(obs, verbs=np.full(len(plays), VERBS.index("play"), np.int16),
                subjects=np.zeros(len(plays), np.int16), targets=targets),
        np.array([table.score(list(play)) for play in plays]), weights)


def make_lessons(plays: list[tuple[Observation, float]], count: int,
                 rng: random.Random) -> list[tuple[Observation, np.ndarray, np.ndarray]]:
    """Up to `count` tables, each as described in `every_play`.

    The hands dealt are spread evenly over the poker hands, so that rare ones are common
    here. Scoring every play, not just the one dealt, matters: it shows the near misses
    too, and without them the bot overrates junk.
    """
    out = []
    for attempt in range(count * 6 if plays else 0):
        if len(out) >= count:
            break
        table = Table(rng.choice(plays)[0])
        if not table.usable or len(table.hand) > MAX_HAND:
            continue
        for name in rng.sample(HANDS, 3):  # taking a table apart is slow, so reuse it
            wanted = table.find(name, rng)
            obs = table.deal(wanted, rng) if wanted else None
            if obs is not None:
                out.append(every_play(obs))
    return out[:count]
