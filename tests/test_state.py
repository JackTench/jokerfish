import json

from helpers import area, raw_card, raw_state
from jokerfish.state import blind_progress, number, visible_state


def test_seed_is_not_visible():
    assert "SECRET12" not in json.dumps(visible_state(raw_state()))


def test_draw_order_is_not_visible():
    a, b = raw_card("S_7"), raw_card("H_3")
    one = visible_state(raw_state(cards=area([a, b])))
    two = visible_state(raw_state(cards=area([b, a])))
    assert one == two


def test_face_down_card_is_anonymous_and_counted_as_unseen():
    s = visible_state(raw_state(hand=area([raw_card("H_A", hidden=True), raw_card("S_2")])))
    assert s["hand"]["cards"][0]["rank"] is None
    assert s["hand"]["cards"][0]["key"] == ""
    assert "H_A" in [c["key"] for c in s["cards"]["cards"]]


def test_face_down_card_cannot_be_told_from_the_deck():
    # the game reports every card in the deck as hidden
    deck = area([raw_card("S_7", hidden=True), raw_card("H_3", hidden=True)])
    s = visible_state(raw_state(hand=area([raw_card("H_A", hidden=True)]), cards=deck))
    assert [c["key"] for c in s["cards"]["cards"]] == ["H_3", "H_A", "S_7"]
    assert {c["hidden"] for c in s["cards"]["cards"]} == {True}


def test_numbers_stay_finite():
    assert number("nan") == 0 and number(None) == 0
    assert number(float("inf")) == 1e300


def test_blind_progress_is_capped():
    s = visible_state(raw_state(round={"chips": 150}))
    assert blind_progress(s) == 0.5
    assert blind_progress(visible_state(raw_state(round={"chips": 9e9}))) == 1
