# Working on jokerfish

A reinforcement-learning bot that teaches itself Balatro through the BalatroBot mod's
JSON-RPC API. `README.md` covers usage and design; this file is what you need to change
the code safely.

## Before you do anything

1. **There is one live game, on `127.0.0.1:12346`, and only one client can use it.** Check
   whether training is using it: `pgrep -af 'bin/jokerfish'`. If so, do not call the API,
   even to read. If not, still ask the user before you use the game.
2. **Never stop, restart or launch Balatro or the user's training.** They run both in their
   own terminals. Give them the command instead.
3. **`runs/ghost-white/` is the user's trained model: hours of play, not in git.** Never
   write to it. Copy `latest.pt` and `memory.npz` (and `savepoints/` if needed) to a
   temporary folder and pass that with `--run`. Reading its logs is always fine.
4. Editing code while training runs is safe, but only takes effect after a restart.

## Commands

| Command | Needs the game? |
| --- | --- |
| `uv run pytest -q` (about 30 s) | no |
| `uv run jokerfish stats` | no |
| `uv run jokerfish show [SEED or file]` | no |
| `uv run python tools/analyse.py [run]`: is it learning, and what | no |
| `uv run python tools/bench.py`: speed, and same-game check | **yes** |
| `uv run python tools/exercise.py 50`: random play with cheats, to stress `env.py` | **yes** |
| `uv run jokerfish --run COPY train --minutes 1 --rollout 64` | **yes** |
| `uv run jokerfish eval` or `watch` | **yes** |

`--run`, `--deck`, `--stake` and `--port` go before the subcommand. The user starts the game
with `uvx balatrobot serve --fast --headless` plus machine-specific `--lovely-path` and
`--love-path`.

## How a decision flows

```
client.call -> state.visible_state -> actions.legal_actions -> observe.encode -> model.act
     ^                                                                              |
     +------ env.step: does it, plays forced moves, returns the reward <-----------+
```

`train.Trainer` collects 512 decisions, runs `ppo.update` (strategy), then
`ScoreMemory.train` (200 batches of predicting chips from remembered plays), saves, repeats.

## Rules to keep

- **No strategy in code.** The user wants it to work things out itself. Legality rules and
  the reward (`env.Rewards`) are the only game knowledge allowed. Do not add poker-hand
  detection, joker values, or rewards for money, hand types and so on. Tools and tests may.
  The one agreed exception is `lessons.py`, which teaches what the standard poker hands are and
  score. It must never say when to go for one.
- **No cheating.** The API leaks the draw order, face-down cards and the seed. Only
  `state.py` handles raw state, and it removes them. Never use `add` or `set` in training.
- **Ask the user before changing the design**, and prefer measuring to guessing.
- Changing `FEATURES`, `VOCAB`, `VERBS` or the network's shape breaks existing checkpoints,
  which means losing the trained model or writing a migration. Changing what a word or
  number slot means loads without error but silently confuses it. Ask first.
- Commit often, as `area: What changed` (for example `env: Handle skip-tag packs`).

## Traps, all found the hard way

**The game and mod** (mod source is in the Proton prefix, under
`AppData/Roaming/Balatro/Mods/balatrobot-*/src/lua/`; it is more accurate than its docs)
- `skip` answers before the tag it earned takes effect. Acting in that gap probably crashed
  the game once. `env._hold_still` waits it out.
- `pack` never answers for packs opened by a skip tag, though it works. `env` uses a short
  timeout, then re-reads the state.
- `pack` does not check that a card is usable, and forcing one (Hex with no jokers) can crash
  or hang the game. `actions._usable` copies the game's own rule; keep it in step.
- Every card in the draw pile is reported as `hidden`. Face-down hand cards are listed with the
  pile and must look the same, or the bot can tell what they are.
- Lua sends an empty table as `[]`, so fields that are normally objects can be lists.
- Consumable target counts are read from card text, then corrected from error messages
  (`actions.TargetRules`), not listed in a table.

**Learning**
- Practice needs its **own optimiser**. With PPO's, 200 batches taught almost nothing.
- Practice must also be **anchored to the current policy**, or it overwrites the strategy
  (KL about 0.8 after 8 rounds, against about 0.005 with the anchor).
- The pairwise "agree" term in `model.py` matters: without it the network was much slower to
  notice matching cards (R² 0.51 against 0.96 at the same step).
- **Straights and flushes** were never found by play alone (0.1% and 0.02% of hands), since four of a
  suit scores nothing extra and 20,000 remembered plays held only about 35. `lessons.py` now makes
  1,600 example hands per practice session. Its scoring matched the game on all 7,634 checkable
  real plays. On a copy, after 7 rounds and in joker-free states, a held flush was rated above a
  pair 64% of the time (from 0%). Whether it then *plays* them is not yet known.
  - Tried and dropped: replaying surprising plays more; the game's own hand guide (one example per
    hand, so it memorised it); near-miss lessons (flush preferred less often, little gain).
  - Known cost: it overrates high-card hands somewhat, and overall prediction error rises from
    0.047 to about 0.06. Flushes are still undervalued, more so with jokers.
- Hand-made states from `tests/helpers.py` differ from real ones, and lessons in them barely carry
  over: 3,000 varied hands did nothing until placed in real states. Use observations from
  `memory.npz`, for training and for judging predictions.
- A 5-card play contains a pair or better about 50% of the time by chance. Compare against
  chance before claiming the bot has learned something.

**Reading results**
- `blinds` (full games only) is the measure of success; a win is about 24. `last 100` is
  noisy, so use `tools/analyse.py`, which prints error bars. Entropy and score error only
  help explain why.
- Practice games (`"practice"` above 0 in `log.jsonl`) start mid-game. Keep them out of
  headline numbers.

## Where things stand (29 December 2026; check the logs for newer)

- 80,896 decisions and 5,336 games on Ghost Deck, White Stake. No wins, best ante 6.
- Last 300 games averaged 3.4 blinds. 21% beat none; 25% beat exactly two, mostly losing to
  the first boss. Random play beat 0 in 17 games.
- Lasting progress began soon after the practice fix (`eed6efc`, game 2,900). It was not tested
  side by side, and there was a brief rise to 0.33 blinds just before it.
- Weak spots: hardly uses consumables (including the starting Hex), rarely rerolls or sells.
- Speed: about 7 decisions/s headless, 3 without. About 95% of the time is spent in the game.
- Save-point practice (`0d5a140`) works, but **whether it helps is not yet known**.

Ideas not started: several game instances at once (the user chose one, so ask), reordering
the hand (Death needs it), going into debt with Credit Card.

Keep this section current when results change, and delete what is no longer true.
