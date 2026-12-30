import random
import types

import numpy as np
import pytest
import torch

from helpers import area, raw_card, raw_state
from jokerfish.actions import TargetRules, legal_actions
from jokerfish.model import (
    Net, act, collate, load_optimiser, load_weights, segment_log_softmax, try_best_play)
from jokerfish.observe import encode
from jokerfish.ppo import ARRAYS, PPOConfig, ScoreMemory, Step, TrialMemory, advantages, update
from jokerfish.env import Episode
from jokerfish.state import visible_state
from jokerfish.train import Trainer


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


def test_play_memory_survives_a_restart(tmp_path):
    shop, _ = observe(raw_state("SHOP"))
    first, _ = observe(raw_state())
    second, _ = observe(raw_state(hand=area([raw_card("S_2"), raw_card("S_3")])))
    before, after = ScoreMemory(), ScoreMemory()
    before.add([Step(first, 7, 0, 0, score=60), Step(shop, 0, 0, 0), Step(second, 1, 0, 0, score=8)])
    path = tmp_path / "memory.npz"
    assert not after.load(path)
    before.save(path)
    assert after.load(path)
    assert len(after.plays) == 2
    for (a, x), (b, y) in zip(before.plays, after.plays):
        assert x == y
        for k in ARRAYS:
            assert np.array_equal(getattr(a, k), getattr(b, k)) and getattr(a, k).dtype == getattr(b, k).dtype


def test_ctrl_c_keeps_plays_made_since_the_last_update(tmp_path):
    state = visible_state(raw_state(round={"hands_left": 1, "discards_left": 0}))
    env = types.SimpleNamespace(state=state, actions=legal_actions(state, TargetRules()),
                                last_score=16.0, episode=Episode("X"), reset=lambda seed: None)
    turns = iter([(0.0, False)] * 3)

    def step(action):
        for result in turns:
            return result
        raise KeyboardInterrupt

    env.step = step
    Trainer(tmp_path, env, PPOConfig(), "cpu", log_games=False).train()
    resumed = Trainer(tmp_path, env, PPOConfig(), "cpu", log_games=False)
    assert len(resumed.memory.plays) == 3


def test_practice_learns_scores_without_changing_the_strategy():
    torch.manual_seed(0), np.random.seed(0)
    obs, actions = observe(raw_state(round={"hands_left": 1, "discards_left": 0}))
    net, memory = Net(32, 1, 2), ScoreMemory()
    memory.add([Step(obs, i, 0, 0, score=10.0 ** len(a.targets)) for i, a in enumerate(actions)])

    def look():
        with torch.no_grad():
            return net(collate([obs], "cpu"))

    old_logp, old_score, old_value = look()
    want = torch.tensor([np.log1p(10.0 ** len(a.targets)) / 5 for a in actions], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    memory.train(net, opt, [obs], PPOConfig(minibatch=64), "cpu")
    logp, score, value = look()
    assert (score - want).square().mean() < 0.1 * (old_score - want).square().mean()
    assert (old_logp.exp() * (old_logp - logp)).sum() < 0.05
    assert abs(value - old_value) < 0.2


def test_a_model_from_before_the_common_layer_loads_and_plays_the_same():
    torch.manual_seed(0)
    old = Net(32, 1, 2)
    weights = {k: v.clone() for k, v in old.state_dict().items() if not k.startswith(("common.", "trust."))}
    earlier = [p for n, p in old.named_parameters() if not n.startswith(("common.", "trust."))]
    assert [n for n, _ in old.named_parameters()][: len(earlier)] == [
        n for n, _ in old.named_parameters() if not n.startswith(("common.", "trust."))]
    old_opt = torch.optim.Adam(earlier, lr=1e-3)
    obs, _ = observe(raw_state())
    old(collate([obs], "cpu"))[1].sum().backward()
    old_opt.step()
    weights = {k: v.clone() for k, v in old.state_dict().items() if not k.startswith(("common.", "trust."))}
    saved_opt = old_opt.state_dict()

    new = Net(32, 1, 2)
    load_weights(new, weights)
    opt = torch.optim.Adam(new.parameters(), lr=1e-3)
    load_optimiser(opt, saved_opt)
    with torch.no_grad():
        for a, b in zip(old(collate([obs], "cpu")), new(collate([obs], "cpu"))):
            assert torch.allclose(a, b, atol=1e-6)
    new(collate([obs], "cpu"))[1].sum().backward()
    opt.step()  # the added parameters have no history, and that must be fine


def test_trying_the_best_play():
    obs, actions = observe(raw_state())
    t = act(Net(32, 1, 2).eval(), obs, "cpu")
    t.scores = np.where([a.targets == (2, 3) for a in actions], 500.0, 1.0)
    t.scores[[a.verb for a in actions].index("discard")] = 9999.0  # only plays count
    t.choice = 0
    assert try_best_play(obs, t)
    assert (actions[t.choice].verb, actions[t.choice].targets) == ("play", (2, 3))
    assert np.isclose(t.logp, np.log(t.probs[t.choice]), atol=1e-5)
    assert not try_best_play(obs, t)


def test_trial_memory_survives_a_restart(tmp_path):
    first, _ = observe(raw_state())
    second, _ = observe(raw_state(hand=area([raw_card("S_2"), raw_card("S_3")])))
    steps = [Step(first, 7, -9, 1.0, 0.5, trial=True), Step(first, 3, -1, 1.0),
             Step(second, 1, -9, 0.5, 2.0, True, trial=True),
             Step(second, 1, -9, 0.5, 2.0, True, cut_short=True, trial=True)]
    before, after = TrialMemory(), TrialMemory()
    before.add(steps, 0.0, PPOConfig())
    assert [t[1] for t in before.trials] == [7, 1]
    assert before.trials[1][2] == pytest.approx(2.0)  # what it led to
    path = tmp_path / "trials.npz"
    assert not after.load(path)
    before.save(path)
    assert after.load(path)
    for a, b in zip(before.trials, after.trials, strict=True):
        assert a[1:] == pytest.approx(b[1:])
        assert all(np.array_equal(getattr(a[0], k), getattr(b[0], k)) for k in ARRAYS)


def test_remembered_trials_change_the_odds_the_right_way():
    torch.manual_seed(0), np.random.seed(0)
    obs, _ = observe(raw_state())
    other, _ = observe(raw_state("SHOP"))
    net, memory = Net(32, 1, 2), TrialMemory()
    memory.trials.extend([(obs, 7, 3.0, 0.0), (obs, 8, -3.0, 0.0)] * 20)

    def look(o):
        with torch.no_grad():
            return net(collate([o], "cpu"))[0]

    before, still = look(obs), look(other)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    memory.train(net, opt, [other], PPOConfig(), "cpu")
    after = look(obs)
    assert after[7] > before[7] + 1 and after[8] < before[8]
    assert (still.exp() * (still - look(other))).sum() < 0.05
