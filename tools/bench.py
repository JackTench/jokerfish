"""How fast is the game, and does it still play the same? USES THE LIVE GAME.

Plays fixed seeds with the greedy policy and records every move.

    uv run python tools/bench.py --out before.json
    (change something: a setting, the mod, the environment code)
    uv run python tools/bench.py --out after.json --compare before.json

Use the same checkpoint both times, or the moves will differ for that reason.
"""

import argparse
import collections
import json
import random
import time
from pathlib import Path

from jokerfish.actions import TargetRules
from jokerfish.client import Client
from jokerfish.env import BalatroEnv, random_seed
from jokerfish.gamelog import describe
from jokerfish.model import act
from jokerfish.observe import encode
from jokerfish.train import load_net, pick_device

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, default=Path("runs/ghost-white/latest.pt"))
p.add_argument("--port", type=int, default=12346)
p.add_argument("--seconds", type=float, default=60)
p.add_argument("--out", type=Path)
p.add_argument("--compare", type=Path)
a = p.parse_args()

device = pick_device()
net, _ = load_net(a.checkpoint, device)
client = Client(port=a.port)
env, rng = BalatroEnv(client, TargetRules()), random.Random(777)
calls, call = collections.defaultdict(list), client.call


def timed(method, **params):
    t = time.time()
    try:
        return call(method, **params)
    finally:
        calls[method].append(time.time() - t)


client.call = timed
games, decisions, start = {}, 0, time.time()
while time.time() - start < a.seconds:
    seed = random_seed(rng)
    env.reset(seed)
    moves, done = [], False
    while not done and time.time() - start < a.seconds:
        state, actions = env.state, env.actions
        choice = actions[act(net, encode(state, actions), device, greedy=True).choice]
        _, done = env.step(choice)
        decisions += 1
        moves.append([describe(state, choice), env.last_score])
    if done:
        games[seed] = moves

print(f"{decisions / (time.time() - start):.2f} decisions/s, {len(games)} finished games")
for method, times in sorted(calls.items(), key=lambda kv: -sum(kv[1])):
    print(f"  {method:10} {1000 * sum(times) / len(times):6.0f} ms x {len(times)}")
if a.out:
    a.out.write_text(json.dumps(games))
if a.compare:
    old = json.loads(a.compare.read_text())
    shared = [s for s in old if s in games]
    print(f"{sum(old[s] == games[s] for s in shared)} of {len(shared)} shared games identical")
    for s in shared:
        for i, (x, y) in enumerate(zip(old[s], games[s])):
            if x != y:
                print(f"  {s} differs at move {i}: {x} -> {y}")
                break
