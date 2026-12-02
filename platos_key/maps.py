"""Maps from one model's keys to another's.

The map of the post ("Plato's Key", Hazy Research, 2026-11-25):

    z_B_hat = mu_B + s * R (z_A - mu_A)

with R the orthogonal Procrustes rotation between the centred keys (a
semi-orthogonal matrix when the widths differ, reflections allowed) and one
scale s = |Z_B| / |Z_A| (Frobenius norms of the centred keys), which gives the
mapped keys the recipient's overall spread.

Keys are held one per ROW here: Z_A is (facts, d_A), Z_B is (facts, d_B), and R
is (d_B, d_A). Everything is float64 torch on whatever device the keys are on.

The rotation is the polar factor of M = Z_B^T Z_A. A singular value
decomposition is slow on this GPU and an eigendecomposition is fast, so the
polar factor is taken from the eigenvectors of the smaller Gram matrix of M.
Directions whose singular value is below ``RANK_TOL`` of the largest are left
out (they are mapped to zero): with fewer facts than dimensions the keys do not
say where those directions go.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

RANK_TOL = 1e-6


@dataclass
class Map:
    mu_a: torch.Tensor   # (d_A,)
    mu_b: torch.Tensor   # (d_B,)
    scale: float
    rot: torch.Tensor    # (d_B, d_A)

    def __call__(self, z_a: torch.Tensor) -> torch.Tensor:
        z = z_a.to(self.rot.dtype)
        return self.mu_b + self.scale * (z - self.mu_a) @ self.rot.T

    @property
    def rank(self) -> int:
        return int(torch.linalg.matrix_rank(self.rot.cpu(), tol=1e-3))


def polar(m: torch.Tensor) -> torch.Tensor:
    """U V^T for M = U S V^T, over the singular values that are not negligible."""
    m = m.to(torch.float64)
    d_b, d_a = m.shape
    if d_a <= d_b:
        lam, v = torch.linalg.eigh(m.T @ m)
        keep = lam > (RANK_TOL ** 2) * lam.max()
        v, lam = v[:, keep], lam[keep]
        return (m @ v) * lam.rsqrt() @ v.T
    lam, u = torch.linalg.eigh(m @ m.T)
    keep = lam > (RANK_TOL ** 2) * lam.max()
    u, lam = u[:, keep], lam[keep]
    return u * lam.rsqrt() @ (u.T @ m)


def centre(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = z.to(torch.float64)
    mu = z.mean(0)
    return mu, z - mu


def fit_rotation(z_a: torch.Tensor, z_b: torch.Tensor) -> Map:
    """The post's map, from paired keys (row i of each is the same fact)."""
    mu_a, ca = centre(z_a)
    mu_b, cb = centre(z_b)
    rot = polar(cb.T @ ca)
    scale = (torch.linalg.norm(cb) / torch.linalg.norm(ca)).item()
    return Map(mu_a, mu_b, scale, rot)


def fit_shuffled(z_a: torch.Tensor, z_b: torch.Tensor, seed: int) -> Map:
    """Control: the same fit with the donor's facts paired to the wrong facts."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(z_a.shape[0], generator=g).to(z_a.device)
    return fit_rotation(z_a[perm], z_b)


def fit_random(z_a: torch.Tensor, z_b: torch.Tensor, seed: int) -> Map:
    """Control: a random (semi-)orthogonal matrix, the post's means and scale."""
    mu_a, ca = centre(z_a)
    mu_b, cb = centre(z_b)
    d_a, d_b = ca.shape[1], cb.shape[1]
    g = torch.Generator().manual_seed(seed)
    big, small = max(d_a, d_b), min(d_a, d_b)
    q, _ = torch.linalg.qr(torch.randn(big, small, generator=g, dtype=torch.float64))
    rot = (q if d_b >= d_a else q.T).to(ca.device)
    scale = (torch.linalg.norm(cb) / torch.linalg.norm(ca)).item()
    return Map(mu_a, mu_b, scale, rot)


def principal_axes(centred: torch.Tensor, k: int) -> torch.Tensor:
    """The top k principal directions of centred keys, as columns (d, k)."""
    lam, v = torch.linalg.eigh(centred.T @ centred)
    return v[:, torch.argsort(lam, descending=True)[:k]]


def fit_compressed(z_a: torch.Tensor, z_b: torch.Tensor, k: int) -> Map:
    """The post's map between the top k principal components of each model.

    The recipient's other components are left at their training mean, which is
    what a (d_B, d_A) matrix of rank k does here.
    """
    mu_a, ca = centre(z_a)
    mu_b, cb = centre(z_b)
    pa, pb = principal_axes(ca, k), principal_axes(cb, k)
    ya, yb = ca @ pa, cb @ pb
    rot_k = polar(yb.T @ ya)
    scale = (torch.linalg.norm(yb) / torch.linalg.norm(ya)).item()
    return Map(mu_a, mu_b, scale, pb @ rot_k @ pa.T)


def compose(first: Map, second: Map) -> Map:
    """A -> B then B -> C as one A -> C map (the chain of the post).

    ``second`` was fitted on its own facts, so its donor mean need not equal
    ``first``'s recipient mean; the difference goes into the new recipient mean.
    """
    rot = second.rot @ first.rot
    mu_c = second.mu_b + second.scale * (first.mu_b - second.mu_a) @ second.rot.T
    return Map(first.mu_a, mu_c, first.scale * second.scale, rot)
