# jokerfish

A bot that teaches itself Balatro, in the spirit of SethBling's MarI/O. It plays the
real game through [BalatroBot](https://coder.github.io/balatrobot/latest/api/), and
learns only from how its runs turn out.

## Running it

Start Balatro with BalatroBot. Headless mode is about twice as fast to train with:

```sh
uvx balatrobot serve --fast --headless
```

Then:

```sh
uv sync
uv run jokerfish train              # learn until Ctrl-C; run again to resume
uv run jokerfish stats              # progress so far
uv run jokerfish watch              # play one game, printing every move
uv run jokerfish show               # explain the latest logged game (or: show SEED)
uv run jokerfish eval --games 50    # strength on seeds it never trains on
uv run jokerfish eval --random      # the same, playing randomly
```

The default is Ghost Deck on White Stake. `--deck`, `--stake`, `--port` and `--run`
go before the command: `uv run jokerfish --deck RED --run runs/red train`.

Models and logs go in `runs/<name>/`: `latest.pt` after every update, `best.pt` for the
best average over 100 runs, `win-<seed>.pt` for each win, `memory.npz` for the plays it
still practises scoring on, and `log.jsonl`. If Balatro
closes, training waits for it to come back.

## Practising late antes

A game that ends in ante 1 teaches nothing about ante 5. So whenever the bot leaves a shop
in ante 2 or later, that moment is saved to `runs/<name>/savepoints/` (the newest 50 per
ante), and 30% of training games start from a random save point. Those games are logged,
but are left out of `blinds`, `wins`, `best.pt` and `stats`, which only cover full games.
In the training output, `practice +1.50` means practice games beat 1.5 more blinds on
average from where they started. Change the share with `jokerfish train --practice 0.5`.

On 1 in 10 training turns it plays whatever it predicts will score most, instead of its usual
choice, so that it finds out what happens. It remembers these and practises them, making the ones
that went well more likely. Change that with `jokerfish train --trials 0.05`.

## Game logs

Every game gets its own file, `runs/<name>/games/<date>/<time>-<seed>.jsonl`, with one
line per decision: what the bot saw, what it chose and how likely that was, the
runners-up, expected and actual chips, the reward, and the cards that swayed it most.
`jokerfish show` prints one readably.

The bot does not think in words, so nothing here is a written explanation. Influences are
measured: each visible card is hidden in turn, and the effect is the change in the log of
the choice's probability. Above 0 means the card argued for the choice.

Early games take about 8 KB each, which at 1,500 games an hour is around 300 MB a day.
Turn logs off with `jokerfish train --no-game-logs`.

## How it works

| File | Job |
| --- | --- |
| `client.py` | Talks to the BalatroBot API |
| `state.py` | Removes what a player could not see: draw order, face-down cards, the seed |
| `actions.py` | Lists every legal action |
| `env.py` | Plays runs, hands out rewards, recovers from hangs |
| `observe.py` | Turns the table into numbers, reading each card's own text |
| `model.py` | Transformer that scores every legal action |
| `lessons.py` | Makes example poker hands to practise on |
| `ppo.py` | Learns from the results (PPO) |
| `savepoints.py` | Keeps mid-game saves to practise from |
| `gamelog.py` | Writes and prints the per-game logs |
| `train.py`, `cli.py` | Training loop, evaluation, commands |

**What it is told:** the rules on which actions are legal, and the rewards: up to 0.5 for
chips towards a blind, 1 for beating a blind, 10 for winning. It is also shown example poker
hands with their scores, because it was not finding straights and flushes by itself. The rewards can be changed
with `--reward-score`, `--reward-blind` and `--reward-win`.

**What it is not told:** when to go for a hand, what any joker does, or that money,
synergies or levelling hands matter. It reads card descriptions as words and has to work
out what they mean.

It also learns to predict how many chips each play will score. Past plays are replayed for
this, because it stays true however the strategy changes.
This practice has its own optimiser, and is held to the bot's current choices so that it
cannot scramble them (as in Phasic Policy Gradient).

## Known limits

- The bot cannot reorder its hand, which matters for a few cards such as Death.
- It cannot go into debt with Credit Card, because the API does not report the limit.
- The network has no memory between decisions beyond what is on the table.

## Development

`AGENTS.md` has the working notes for people and AI assistants changing the code.

```sh
uv run pytest                        # no game needed
uv run python tools/exercise.py 50   # needs the game; cheats to reach late antes
uv run python tools/analyse.py       # what it has learned, from the logs
uv run python tools/bench.py         # needs the game; speed and same-game check
```
