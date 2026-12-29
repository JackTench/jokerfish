from collections import Counter

from helpers import area, raw_card, raw_state
from jokerfish.actions import Action, TargetRules, legal_actions
from jokerfish.state import visible_state

LOVERS = "Enhances 1 selected card into a Wild Card"
DEATH = "Select 2 cards, convert the left card into the right card"
STAR = "Converts up to 3 selected cards to Diamonds"


def verbs(raw, **kw):
    return Counter(a.verb for a in legal_actions(visible_state(raw), TargetRules(), **kw))


def card(key, effect, set="TAROT"):
    return raw_card(key, set, effect, buy=3)


def test_every_hand_of_one_to_five_cards():
    assert verbs(raw_state()) == {"play": 218, "discard": 218}


def test_no_discards_left():
    raw = raw_state(round={"hands_left": 1, "discards_left": 0})
    assert verbs(raw) == {"play": 218}


def test_target_counts_come_from_card_text():
    rules = TargetRules()
    for text, want in ((LOVERS, (1, 1)), (DEATH, (2, 2)), (STAR, (1, 3)), ("Doubles money", (0, 0))):
        assert rules.limits({"key": "x", "effect": text}) == want


def test_target_counts_corrected_by_errors_and_remembered(tmp_path):
    path = tmp_path / "rules.json"
    c = {"key": "c_x", "effect": STAR}
    assert TargetRules(path).learn(c, "Consumable 'X' requires exactly 2 cards (provided: 1)")
    assert TargetRules(path).limits(c) == (2, 2)
    assert not TargetRules(path).learn(c, "Something unrelated")


def test_consumable_targets_enumerated():
    raw = raw_state(consumables=area([card("c_star", STAR)], limit=2))
    assert verbs(raw)["use"] == 8 + 28 + 56


def test_targeted_consumable_not_usable_in_shop():
    raw = raw_state("SHOP", consumables=area([card("c_star", STAR)], limit=2))
    assert "use" not in verbs(raw)


def test_hex_needs_a_joker():
    c = card("c_hex", "Add Polychrome to a random Joker, destroy all other Jokers", "SPECTRAL")
    joker = raw_card("j_joker", "JOKER")
    assert "use" not in verbs(raw_state(consumables=area([c], limit=2)))
    assert verbs(raw_state(consumables=area([c], limit=2), jokers=area([joker], limit=5)))["use"] == 1


def test_shop_respects_money_and_room():
    j, t = raw_card("j_joker", "JOKER", buy=4), raw_card("c_star", "TAROT", STAR, buy=9)
    raw = raw_state("SHOP", shop=area([j, t], limit=2), money=5)
    assert verbs(raw) == {"next_round": 1, "reroll": 1, "buy": 1}
    full = raw | {"jokers": area([raw_card("j_joker", "JOKER")] * 5, limit=5)}
    assert "buy" not in verbs(full)


def test_boss_blind_cannot_be_skipped():
    raw = raw_state("BLIND_SELECT")
    raw["blinds"]["small"]["status"] = "SELECT"
    assert verbs(raw) == {"select": 1, "skip": 1}
    raw["blinds"]["small"]["status"] = "DEFEATED"
    raw["blinds"]["boss"]["status"] = "SELECT"
    assert verbs(raw) == {"select": 1}


def test_requests():
    assert Action("swap_joker", "jokers", 1).request(4) == ("rearrange", {"jokers": [0, 2, 1, 3]})
    assert Action("buy", "vouchers", 0).request() == ("buy", {"voucher": 0})
    assert Action("pack", "pack", 2, (0, 3)).request() == ("pack", {"card": 2, "targets": [0, 3]})
    assert Action("use", "consumables", 1).request() == ("use", {"consumable": 1})
