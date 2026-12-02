"""How alike two models' keys are, by measures that never run a model.

Every measure takes the keys of the SAME facts in two models (row i of each is
one fact). None of them says whether a swap works; stage 1 sets them against
the swap itself.

- ``cka``: linear centred kernel alignment (Kornblith et al. 2019). 1 when one
  set of keys is a rotation and scaling of the other.
- ``mutual_knn``: the share of each fact's k nearest neighbours that the two
  models have in common, the measure of the Platonic Representation Hypothesis
  paper (Huh et al. 2024): cosine likeness of the keys as they are. The centred
  variant takes the mean key off first.
- ``procrustes``: how much of the keys' joint spread a rotation lines up, on
  the facts it was fitted on (0 to 1).
- ``explained`` and ``cosine``: how well a fitted map lands on the recipient's
  own keys for facts it was NOT fitted on.
"""
from __future__ import annotations

import torch

from . import maps


def gram(z: torch.Tensor) -> torch.Tensor:
    _, c = maps.centre(z)
    return c @ c.T


def cka(gram_a: torch.Tensor, gram_b: torch.Tensor) -> float:
    return ((gram_a * gram_b).sum() / (torch.linalg.norm(gram_a) * torch.linalg.norm(gram_b))).item()


def neighbours(z: torch.Tensor, k: int = 10, centred: bool = False) -> torch.Tensor:
    """Each fact's k nearest other facts by cosine likeness: (facts, k) indices."""
    x = z.to(torch.float64)
    if centred:
        x = x - x.mean(0)
    x = torch.nn.functional.normalize(x, dim=1)
    sim = x @ x.T
    sim.fill_diagonal_(-float("inf"))
    return sim.topk(k, dim=1).indices


def mutual_knn(near_a: torch.Tensor, near_b: torch.Tensor) -> float:
    shared = (near_a[:, :, None] == near_b[:, None, :]).any(-1)
    return shared.double().mean().item()


def procrustes(a: maps.Basis, b: maps.Basis, k: int | None = None) -> float:
    """Sum of the singular values of Z_B^T Z_A over |Z_A| |Z_B|; with ``k``,
    of the keys' top k principal components only."""
    a = maps.Basis(a.mu, a.u[:, :k], a.s[:k], a.v[:, :k])
    b = maps.Basis(b.mu, b.u[:, :k], b.s[:k], b.v[:, :k])
    inner = (b.u * b.s).T @ (a.u * a.s)
    lam, _ = maps.eigh(inner @ inner.T if inner.shape[0] <= inner.shape[1] else inner.T @ inner)
    return (lam.clamp_min(0).sqrt().sum() / (torch.linalg.norm(a.s) * torch.linalg.norm(b.s))).item()


def explained(fit, z_a: torch.Tensor, z_b: torch.Tensor) -> float:
    """1 - |fit(z_A) - z_B|^2 / |z_B - mean|^2 on facts held out of the fit."""
    z_b = z_b.to(torch.float64)
    miss = torch.linalg.norm(fit(z_a) - z_b) ** 2
    return (1 - miss / torch.linalg.norm(z_b - fit.mu_b) ** 2).item()


def cosine(fit, z_a: torch.Tensor, z_b: torch.Tensor) -> float:
    """Mean cosine between the mapped key and the recipient's own, both taken
    from the recipient's mean key, on facts held out of the fit."""
    z_b = z_b.to(torch.float64)
    return torch.nn.functional.cosine_similarity(fit(z_a) - fit.mu_b, z_b - fit.mu_b, dim=1).mean().item()


def rank_of_own(query: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """LOOKUP. Row i of ``query`` and row i of ``index`` are the same fact. For
    each query, how many rows of the index are nearer to it (by cosine) than
    its own row: 0 means the search's first hit is the right one."""
    q = torch.nn.functional.normalize(query.to(torch.float64), dim=1)
    c = torch.nn.functional.normalize(index.to(torch.float64), dim=1)
    sim = q @ c.T
    return (sim > sim.diagonal()[:, None]).sum(1)


def rank_of_same(query: torch.Tensor, index: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """As ``rank_of_own``, but any row of the index with the query's LABEL is a
    right answer: the number of rows nearer than the nearest right one.

    Used with the fact's subject as the label. Two facts about one subject
    whose prompts begin alike ("Who is X's father", "Who is X's mother") have
    the same key at X: the model has not yet read which was asked. A search
    cannot tell them apart and should not be marked down for it."""
    q = torch.nn.functional.normalize(query.to(torch.float64), dim=1)
    c = torch.nn.functional.normalize(index.to(torch.float64), dim=1)
    sim = q @ c.T
    same = labels[:, None] == labels[None, :]
    best = sim.masked_fill(~same, -float("inf")).max(1).values
    return (sim > best[:, None]).sum(1)
