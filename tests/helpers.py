def raw_card(key="H_A", set="DEFAULT", effect="", rank=None, suit=None, buy=1, **state):
    if set == "DEFAULT" and rank is None:
        suit, rank = key.split("_")
    return {
        "id": 1, "key": key, "set": set, "label": key,
        "value": {"effect": effect, "rank": rank, "suit": suit},
        "modifier": [], "state": state or [], "cost": {"buy": buy, "sell": 1},
    }


def area(cards=(), limit=8, select=5):
    return {"cards": list(cards), "count": len(cards), "limit": limit, "highlighted_limit": select}


def raw_state(state="SELECTING_HAND", **over):
    hand = [raw_card(k) for k in ("H_A", "S_A", "D_5", "C_9", "H_2", "S_3", "D_K", "C_J")]
    hand = hand if state == "SELECTING_HAND" else []
    base = {
        "state": state, "deck": "GHOST", "stake": "WHITE", "seed": "SECRET12",
        "ante_num": 1, "round_num": 1, "money": 4, "won": False, "used_vouchers": [],
        "round": {"hands_left": 4, "discards_left": 3, "chips": 0, "reroll_cost": 5},
        "hands": {"Pair": {"level": 1, "chips": 10, "mult": 2, "played": 0, "played_this_round": 0}},
        "blinds": {
            n: {"type": n.upper(), "status": st, "name": n, "effect": "", "score": score,
                "tag_name": "", "tag_effect": ""}
            for n, st, score in (("small", "CURRENT", 300), ("big", "UPCOMING", 450), ("boss", "UPCOMING", 600))
        },
        "hand": area(hand), "jokers": area(limit=5), "consumables": area(limit=2),
        "cards": area([raw_card("S_7"), raw_card("H_3")]),
    }
    return base | over
