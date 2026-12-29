import random
import types

from jokerfish import savepoints
from jokerfish.env import Episode
from jokerfish.ppo import PPOConfig
from jokerfish.savepoints import SavePoints
from jokerfish.train import Trainer


def fake_env(ante=2, round_num=4, seed="AAAA1111"):
    env = types.SimpleNamespace(episode=Episode(seed), state={"ante": ante, "round_num": round_num})
    env.save_game = lambda path: path.write_text("save") > 0
    return env


def test_ante_one_is_not_saved(tmp_path):
    assert SavePoints(tmp_path).keep(fake_env(ante=1)) is None
    assert SavePoints(tmp_path).pick(random.Random(0)) is None


def test_only_the_newest_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(savepoints, "PER_ANTE", 3)
    points = SavePoints(tmp_path)
    paths = [points.keep(fake_env(round_num=i)) for i in range(5)]
    points.keep(fake_env(ante=3))
    assert sorted(points.files()[2]) == sorted(paths[2:])
    assert len(points.files()[3]) == 1


def test_every_ante_gets_used_but_scarce_ones_less(tmp_path):
    points = SavePoints(tmp_path)
    for i in range(40):
        points.keep(fake_env(2, i))
    points.keep(fake_env(5))
    rng = random.Random(0)
    deep = sum(points.pick(rng).parent.name == "ante5" for _ in range(2100))
    assert 60 < deep < 150  # expected 1 in 21


def test_practice_is_kept_out_of_the_headline_numbers(tmp_path):
    t = Trainer(tmp_path, types.SimpleNamespace(), PPOConfig(), "cpu", log_games=False)
    t.finish(Episode("A", ante=8, blinds=9, won=True, practice=5))
    assert (t.episodes, t.wins, len(t.recent), len(t.recent_practice)) == (0, 0, 0, 1)
    t.finish(Episode("B", blinds=2))
    assert (t.episodes, len(t.recent)) == (1, 1)


def test_a_save_that_will_not_load_is_dropped(tmp_path):
    env = types.SimpleNamespace(resume=lambda path: False)
    t = Trainer(tmp_path, env, PPOConfig(), "cpu", log_games=False)
    path = t.points.keep(fake_env())
    assert not t.resume_run() and not path.exists()
