import json
import types

import pytest
import torch

from helpers import raw_state
from jokerfish.actions import TargetRules, legal_actions
from jokerfish.env import Episode
from jokerfish.gamelog import GameLog, find_game, show
from jokerfish.model import Net, act, influences
from jokerfish.observe import encode
from jokerfish.state import visible_state


@pytest.fixture
def table():
    torch.manual_seed(0)
    s = visible_state(raw_state())
    actions = legal_actions(s, TargetRules())
    return s, actions, encode(s, actions), Net(32, 1, 2).eval()


def test_every_entity_has_a_name_slot(table):
    _, _, obs, _ = table
    assert len(obs.names) == len(obs.offsets)
    assert obs.names[1] == "hand: H_A"


def test_influence_is_the_effect_of_hiding_a_card(table):
    _, _, obs, net = table
    whole = influences(net, obs, 3, "cpu")
    pieces = influences(net, obs, 3, "cpu", max_rows=2000)
    assert set(whole) == {i for i, n in enumerate(obs.names) if n}
    assert any(abs(v) > 1e-6 for v in whole.values())
    assert all(abs(whole[k] - pieces[k]) < 1e-4 for k in whole)


def test_log_round_trip(table, tmp_path, capsys):
    s, actions, obs, net = table
    env = types.SimpleNamespace(episode=Episode("ABCD1234"), deck="GHOST", stake="WHITE",
                                last_score=60.0, forced=["cash_out"])
    log = GameLog(tmp_path, env, "train", 5)
    t = act(net, obs, "cpu")
    log.decision(s, actions, obs, t, influences(net, obs, t.choice, "cpu"), 0.1)
    log.close()
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["game", "decision", "result"]
    assert rows[1]["saw"]["hand"][0] == "H_A"
    assert len(rows[1]["alternatives"]) == 5
    assert find_game(tmp_path, "ABCD1234") == log.path
    show(log.path)
    assert "=>" in capsys.readouterr().out
