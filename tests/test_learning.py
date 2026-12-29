import random

import numpy as np
import torch

from helpers import area, raw_card, raw_state
from jokerfish.actions import TargetRules, legal_actions
from jokerfish.model import Net, act, collate, segment_log_softmax
from jokerfish.observe import encode
from jokerfish.ppo import PPOConfig, Step, advantages, update
from jokerfish.state import visible_state


def observe(raw):
    s = visible_state(raw)
    actions = legal_actions(s, TargetRules())
    return encode(s, actions), actions


def test_segment_softmax_matches_torch():
    logits = torch.randn(7)
    owner = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    want = torch.cat([logits[:3].log_softmax(0), logits[3:].log_softmax(0)])
    assert torch.allclose(segment_log_softmax(logits, owner, 2), want, atol=1e-6)


def test_batching_does_not_change_answers():
    torch.manual_seed(0)
    net = Net(32, 1, 2).eval()
    a, _ = observe(raw_state())
    b, _ = observe(raw_state("SHOP", shop=area([raw_card("j_joker", "JOKER", "+4 Mult", buy=2)], limit=2)))
    with torch.no_grad():
        together = net(collate([a, b], "cpu"))
        alone = [net(collate([o], "cpu")) for o in (a, b)]
    for i in range(3):
        assert torch.allclose(together[i], torch.cat([x[i] for x in alone]), atol=1e-5)


def test_advantages_by_hand():
    steps = [Step(None, 0, 0, 1.0, reward=1.0), Step(None, 0, 0, 2.0, reward=3.0, done=True)]
    got = advantages(steps, 99.0, 0.5, 0.5)
    assert np.allclose(got, [1 + 0.5 * 2 - 1 + 0.25 * 1, 1.0])


def test_abandoned_run_is_not_punished():
    s = Step(None, 0, 0, 2.0, done=True, cut_short=True)
    assert np.allclose(advantages([s], 0.0, 1.0, 1.0), [0.0])


def test_learns_to_pick_pairs():
    """Rewarded only for playing exactly a pair, it must find pairs in unseen hands."""
    torch.manual_seed(0), np.random.seed(0)
    rng = random.Random(0)
    deck = [f"{s}_{r}" for s in "HDCS" for r in "23456789TJQKA"]

    def deal():
        hand = [raw_card(k) for k in rng.sample(deck, 5)]
        return observe(raw_state(hand=area(hand), round={"hands_left": 1, "discards_left": 0})), hand

    def is_pair(hand, action):
        ranks = [hand[t]["value"]["rank"] for t in action.targets]
        return len(ranks) == 2 and ranks[0] == ranks[1]

    def rate(n, collect=None):
        hits = 0
        for _ in range(n):
            (obs, actions), hand = deal()
            t = act(net, obs, "cpu")
            i = t.choice
            hit = is_pair(hand, actions[i])
            hits += hit
            if collect is not None:
                collect.append(Step(obs, i, t.logp, t.value, float(hit), True))
        return hits / n

    net = Net(48, 1, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(45):
        steps = []
        rate(256, steps)
        update(net, opt, steps, 0.0, PPOConfig(lr=1e-3, minibatch=64), "cpu")
    # Random play manages about 2%, and only half of these hands hold a pair at all.
    assert rate(400) > 0.06
