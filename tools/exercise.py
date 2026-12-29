"""Shake out the environment: random play, with cheats to reach the late game.

Usage: uv run python tools/exercise.py [seconds] [rng seed]
Never used for training. It exists to test the env against shops, packs and bosses.
"""

import collections
import random
import sys
import time

from jokerfish.actions import TargetRules
from jokerfish.client import Client
from jokerfish.env import BalatroEnv, random_seed

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 45
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
env = BalatroEnv(Client(), TargetRules())
verbs, used, problems = collections.Counter(), collections.Counter(), []

refused = env._refused


def log_refusal(action, error):
    card = env.state[action.area]["cards"][action.index]["key"] if action.area else ""
    problems.append(f"refused {action} {card}: {error}")
    return refused(action, error)


env._refused = log_refusal
start, steps = time.time(), 0
while time.time() - start < seconds:
    env.reset(random_seed(rng))
    done = False
    while not done and time.time() - start < seconds:
        by_verb = collections.defaultdict(list)
        for a in env.actions:
            by_verb[a.verb].append(a)
        action = rng.choice(by_verb[rng.choice(sorted(by_verb))])
        if action.verb == "play":
            env.client.call("set", chips=10**9)
        elif env.state["state"] == "SHOP" and env.state["money"] < 20:
            env.client.call("set", money=60)
        where = env.state["state"]
        name = env.state[action.area]["cards"][action.index]["key"] if action.area else ""
        t = time.time()
        _, done = env.step(action)
        if time.time() - t > 3:
            problems.append(f"slow {time.time() - t:.1f}s {where} {action} {name} -> {env.state['state']}")
        steps += 1
        verbs[action.verb] += 1
        if action.verb in ("use", "pack"):
            used[name] += 1
    e = env.episode
    print(f"{e.seed} ante {e.ante} blinds {e.blinds} steps {e.steps} won {e.won} {e.aborted}")

print(f"{steps / (time.time() - start):.1f} decisions/s", dict(verbs))
print("consumables and pack cards used:", dict(used))
print("\n".join(["problems:"] + problems) if problems else "no problems")
