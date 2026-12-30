"""Turn the raw API state into what a human player could see.

The API reveals things a player cannot know: the order of the draw pile, the
identity of face-down cards, and the seed. An agent given those would learn to
cheat, so they are removed here and nothing downstream touches the raw state.
"""

import math

AREAS = ("hand", "jokers", "consumables", "shop", "vouchers", "packs", "pack", "cards")


def number(x) -> float:
    """Scores can overflow to inf/nan late in a run; keep them finite."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(x):
        return 0.0
    return max(-1e300, min(1e300, x))


def _table(x) -> dict:
    """Lua cannot tell an empty table from an empty list, so {} arrives as []."""
    return x if isinstance(x, dict) else {}


def _card(raw: dict) -> dict:
    value, cost = _table(raw.get("value")), _table(raw.get("cost"))
    return {
        "key": raw.get("key", ""),
        "set": raw.get("set", ""),
        "label": raw.get("label", ""),
        "rank": value.get("rank"),
        "suit": value.get("suit"),
        "effect": value.get("effect", ""),
        "modifier": _table(raw.get("modifier")),
        "debuff": bool(_table(raw.get("state")).get("debuff")),
        "hidden": bool(_table(raw.get("state")).get("hidden")),
        "buy": number(cost.get("buy")),
        "sell": number(cost.get("sell")),
    }


HIDDEN_CARD = {
    "key": "", "set": "HIDDEN", "label": "", "rank": None, "suit": None, "effect": "",
    "modifier": {}, "debuff": False, "hidden": True, "buy": 0.0, "sell": 0.0,
}


def visible_state(raw: dict) -> dict:
    s = {k: raw.get(k) for k in ("state", "deck", "stake")}
    s["ante"] = number(raw.get("ante_num"))
    s["round_num"] = number(raw.get("round_num"))
    s["money"] = number(raw.get("money"))
    s["won"] = bool(raw.get("won"))
    s["round"] = {k: number(v) for k, v in _table(raw.get("round")).items()}
    s["blinds"] = _table(raw.get("blinds"))
    s["hands"] = _table(raw.get("hands"))
    s["used_vouchers"] = sorted(_table(raw.get("used_vouchers")).items())
    for name in AREAS:
        area = _table(raw.get(name))
        cards = area.get("cards") or []
        if isinstance(cards, dict):  # a sparse Lua array arrives with string keys
            cards = [cards[k] for k in sorted(cards, key=int)]
        s[name] = {
            "cards": [_card(c) for c in cards],
            "limit": int(number(area.get("limit"))),
            "select": int(number(area.get("highlighted_limit"))),
        }

    # Face-down cards could be anything not yet seen, so count them with the deck. They
    # must look exactly like deck cards, which the game also reports as hidden.
    unseen = [c for a in ("hand", "jokers") for c in s[a]["cards"] if c["hidden"]]
    s["cards"]["cards"] += [dict(c) for c in unseen if c["rank"]]
    for c in s["cards"]["cards"]:
        c["hidden"] = True
    s["cards"]["cards"].sort(key=lambda c: (c["key"], c["effect"], repr(c["modifier"])))
    for a in ("hand", "jokers"):
        s[a]["cards"] = [dict(HIDDEN_CARD) if c["hidden"] else c for c in s[a]["cards"]]
    return s


def current_blind(s: dict) -> dict:
    """The blind being played, or the next one up."""
    for status in ("CURRENT", "SELECT", "UPCOMING"):
        for name in ("small", "big", "boss"):
            blind = _table(s["blinds"].get(name))
            if blind.get("status") == status:
                return blind
    return {}


def blind_progress(s: dict) -> float:
    """Fraction of the current blind's required score reached, from 0 to 1."""
    target = number(current_blind(s).get("score"))
    return min(1.0, max(0.0, s["round"].get("chips", 0.0) / target)) if target > 0 else 0.0
