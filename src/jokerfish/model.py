"""The network: a transformer over everything on the table that scores each action."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .actions import VERBS
from .observe import FEATURES, VOCAB, Observation

PLAY = VERBS.index("play")
TYPICAL_SCORE = 1.0  # about 150 chips, as score_target measures them
TRUST_SCALE = 20  # score gaps are small numbers, so this lets the trust be one too


@dataclass
class Batch:
    words: torch.Tensor
    offsets: torch.Tensor
    numbers: torch.Tensor
    slot: torch.Tensor      # position of each entity in the padded (B, E) grid
    mask: torch.Tensor      # (B, E), True where there is an entity
    verbs: torch.Tensor
    subjects: torch.Tensor  # grid positions
    targets: torch.Tensor   # grid positions, -1 for none
    owner: torch.Tensor     # which observation each action belongs to
    first: torch.Tensor     # index of each observation's first action


def collate(obs: list[Observation], device) -> Batch:
    n_ent = np.array([len(o.offsets) for o in obs])
    n_act = np.array([len(o.verbs) for o in obs])
    width = int(n_ent.max())
    word_base = np.cumsum([0] + [len(o.words) for o in obs[:-1]])
    base = np.arange(len(obs)) * width
    mask = np.arange(width) < n_ent[:, None]

    def put(x, dtype=torch.long):
        return torch.as_tensor(np.ascontiguousarray(x)).to(device, dtype, non_blocking=True)

    return Batch(
        words=put(np.concatenate([o.words for o in obs])),
        offsets=put(np.concatenate([o.offsets + b for o, b in zip(obs, word_base)])),
        numbers=put(np.concatenate([o.numbers for o in obs]), torch.float32),
        slot=put(np.flatnonzero(mask)),
        mask=put(mask, torch.bool),
        verbs=put(np.concatenate([o.verbs for o in obs])),
        subjects=put(np.concatenate([o.subjects + b for o, b in zip(obs, base)])),
        targets=put(np.concatenate(
            [np.where(o.targets >= 0, o.targets + b, -1) for o, b in zip(obs, base)])),
        owner=put(np.repeat(np.arange(len(obs)), n_act)),
        first=put(np.cumsum(n_act) - n_act),
    )


class Net(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.config = {"dim": dim, "layers": layers, "heads": heads}
        self.words = nn.EmbeddingBag(VOCAB, dim, mode="sum")
        nn.init.normal_(self.words.weight, std=0.1)
        self.numbers = nn.Linear(FEATURES, dim)
        self.entity = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

        self.verb = nn.Embedding(len(VERBS), dim)
        # Selected cards are pooled by sum, by max, and by how strongly each pair of
        # them agrees. That is enough to notice "all one suit" or "two of a rank"
        # without being told that poker hands exist.
        self.pick = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.action = nn.Sequential(
            nn.LayerNorm(dim * 6), nn.Linear(dim * 6, dim * 2), nn.GELU(),
            nn.Linear(dim * 2, dim), nn.GELU())
        self.policy = nn.Linear(dim + 1, 1)
        self.score = nn.Linear(dim, 1)  # predicts chips scored by an action
        self.value = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        for head in (self.policy, self.score, self.value[-1]):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
        # What the selected cards have in common, taken from their words before anything
        # else is mixed in. "All one suit" pays nothing until it is complete, so without
        # this the network took very long to notice it. The last layer starts at zero, so
        # adding it to a trained model changes nothing at first. Keep it last: see
        # load_optimiser.
        self.common = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.common[-1].weight)
        nn.init.zeros_(self.common[-1].bias)
        # How far to trust the score predictions when choosing between plays, given the
        # situation. It learns this from every hand, so it carries over to rare ones.
        # Also starts at zero, and also has to stay after everything older.
        self.trust = nn.Linear(dim, 1)
        nn.init.zeros_(self.trust.weight)
        nn.init.zeros_(self.trust.bias)

    def forward(self, b: Batch, blank: torch.Tensor | None = None):
        """Returns (log-prob per action, predicted score per action, value per observation).

        `blank` lists entities (counted across the batch) to hide from the network.
        """
        rows, width = b.mask.shape
        words = self.words(b.words, b.offsets)
        flat = self.entity(words + self.numbers(b.numbers))
        if blank is not None:
            flat, words = flat.index_fill(0, blank, 0.0), words.index_fill(0, blank, 0.0)
        grid = flat.new_zeros(rows * width, flat.shape[-1]).index_copy(0, b.slot, flat)
        said = words.new_zeros(rows * width, words.shape[-1]).index_copy(0, b.slot, words)
        seen = self.norm(self.encoder(
            grid.view(rows, width, -1), src_key_padding_mask=~b.mask)).reshape(rows * width, -1)
        table = seen.view(rows, width, -1)[:, 0]  # the global entity summarises the table

        chosen = (b.targets >= 0).unsqueeze(-1)
        at = b.targets.clamp(min=0)
        picks = self.pick(torch.cat([grid[at], seen[at]], -1))
        total = (picks * chosen).sum(1)
        agree = (total.square() - (picks.square() * chosen).sum(1)) / 2  # sum over pairs
        peak = picks.masked_fill(~chosen, -1e4).amax(1) * chosen.any(1)
        x = self.action(torch.cat(
            [table[b.owner], self.verb(b.verbs), seen[b.subjects], total, peak, agree], -1))
        said = said[at] * chosen
        x = x + self.common((said.sum(1).square() - said.square().sum(1)) / 2)
        score = self.score(x)
        # The policy sees what it expects to score, but cannot distort that estimate.
        logits = self.policy(torch.cat([x, score.detach()], -1)).squeeze(-1).float()
        # The same estimate again, as a direct push: between plays, and for or against
        # playing at all, since moves that are not plays get none.
        push = torch.where(b.verbs == PLAY, score.detach().squeeze(-1).float() - TYPICAL_SCORE, 0.0)
        logits = logits + TRUST_SCALE * self.trust(table).squeeze(-1).float()[b.owner] * push
        return (
            segment_log_softmax(logits, b.owner, rows),
            score.squeeze(-1).float(),
            self.value(table).squeeze(-1).float(),
        )


def segment_log_softmax(logits: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """log_softmax within each observation's own actions."""
    top = logits.new_full((n,), -torch.inf).scatter_reduce(0, owner, logits.detach(), "amax")
    shifted = logits - top[owner]
    return shifted - logits.new_zeros(n).index_add(0, owner, shifted.exp()).log()[owner]


def segment_entropy(logp: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    return -logp.new_zeros(n).index_add(0, owner, logp.exp() * logp)


def load_weights(net: Net, saved: dict) -> None:
    """Load a checkpoint's weights, including from before `common` or `trust` existed."""
    missing, unexpected = net.load_state_dict(saved, strict=False)
    if unexpected or any(not k.startswith(("common.", "trust.")) for k in missing):
        raise ValueError(f"Checkpoint does not fit this network: {missing} {unexpected}")


def load_optimiser(opt: torch.optim.Optimizer, saved: dict) -> None:
    """Restore an optimiser, leaving parameters added since (at the end) to start fresh."""
    params = opt.state_dict()["param_groups"][0]["params"]
    group = saved["param_groups"][0] | {"params": params}
    opt.load_state_dict({"state": saved["state"], "param_groups": [group]})


@dataclass
class Thought:
    """A choice and everything that went into it."""

    choice: int
    logp: float
    value: float         # total future reward expected from here
    probs: np.ndarray    # chance of picking each action
    scores: np.ndarray   # chips expected from each action (only means anything for plays)


@torch.no_grad()
def act(net: Net, obs: Observation, device, greedy: bool = False) -> Thought:
    logp, score, value = net(collate([obs], device))
    logp = logp.cpu()
    probs = F.softmax(logp, 0)
    i = int(logp.argmax()) if greedy else int(torch.multinomial(probs, 1))
    chips = np.expm1(np.clip(score.cpu().numpy() * 5, 0, 700).astype(np.float64))
    return Thought(i, float(logp[i]), float(value), probs.numpy(), chips)


def try_best_play(obs: Observation, thought: Thought) -> bool:
    """Switch a choice to the play predicted to score most. False if nothing changed.

    The policy can know a hand is worth a lot and still never pick it, so never find out
    what happens when it does. The log-probability kept is the policy's own, not the
    odds of this trial, so that a rarely picked play that goes well is reinforced in full.
    """
    plays = np.flatnonzero(obs.verbs == PLAY)
    if not len(plays):
        return False
    best = int(plays[np.argmax(thought.scores[plays])])
    if best == thought.choice:
        return False
    thought.choice = best
    thought.logp = float(np.log(max(float(thought.probs[best]), 1e-8)))
    return True


@torch.no_grad()
def influences(net: Net, obs: Observation, choice: int, device, max_rows: int = 40_000) -> dict[int, float]:
    """How much each visible thing swayed a choice.

    Hides one entity at a time and re-asks the network. The result is the change in
    the choice's log-probability due to that entity: above 0, it argued for the
    choice; below 0, against. This measures the network, it is not a story about it.
    """
    named = [i for i, name in enumerate(obs.names) if name]
    n_ent, n_act = len(obs.offsets), len(obs.verbs)
    chunk = max(1, max_rows // n_act - 1)
    out = {}
    for at in range(0, len(named), chunk):
        part = named[at : at + chunk]
        b = collate([obs] * (len(part) + 1), device)  # the last copy is left intact
        blank = torch.tensor([row * n_ent + e for row, e in enumerate(part)], device=device)
        logp = net(b, blank)[0][b.first + choice].cpu().numpy()
        out |= {e: float(logp[-1] - x) for e, x in zip(part, logp[:-1])}
    return out
