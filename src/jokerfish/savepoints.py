"""Mid-game saves to practise from, so late antes are not seen only by the rare good run."""

import random
from pathlib import Path

FIRST_ANTE = 2      # ante 1 is where every normal game starts anyway
PER_ANTE = 50       # newest kept; turnover stops the bot memorising particular saves
WELL_STOCKED = 20   # an ante with fewer saves than this is used proportionally less


class SavePoints:
    def __init__(self, folder: Path):
        self.folder = folder.resolve()  # the game needs absolute paths

    def files(self) -> dict[int, list[Path]]:
        """Saves for each ante, oldest first."""
        out = {}
        for d in sorted(self.folder.glob("ante*")):
            found = sorted(d.glob("*.jkr"), key=lambda p: (p.stat().st_mtime_ns, p.name))
            if found:
                out[int(d.name.removeprefix("ante"))] = found
        return out

    def keep(self, env) -> Path | None:
        """Save the game as it stands, if it is far enough along to be worth it."""
        ante = int(env.state["ante"])
        if ante < FIRST_ANTE:
            return None
        d = self.folder / f"ante{ante}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{env.episode.seed}-round{int(env.state['round_num'])}.jkr"
        if not env.save_game(path):
            return None
        for old in self.files().get(ante, [])[:-PER_ANTE]:
            old.unlink()
        return path

    def pick(self, rng: random.Random) -> Path | None:
        antes = self.files()
        if not antes:
            return None
        weights = [min(len(f), WELL_STOCKED) for f in antes.values()]
        return rng.choice(rng.choices(list(antes.values()), weights)[0])
