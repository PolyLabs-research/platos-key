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

# Above this size an eigendecomposition is made on the CPU. On this machine the
# GPU library's routine overwrites the process's memory at size 2,473 (it still
# returns the right answer, and the process dies later, somewhere else); sizes
# up to 2,300 ran clean in the same test. See docs/decisions.md, D4.
GPU_EIGH_LIMIT = 2048


def eigh(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if m.is_cuda and m.shape[-1] > GPU_EIGH_LIMIT:
        lam, v = torch.linalg.eigh(m.cpu())
        return lam.to(m.device), v.to(m.device)
    return torch.linalg.eigh(m)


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
        lam, v = eigh(m.T @ m)
        keep = lam > (RANK_TOL ** 2) * lam.max()
        v, lam = v[:, keep], lam[keep]
        return (m @ v) * lam.rsqrt() @ v.T
    lam, u = eigh(m @ m.T)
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
    lam, v = eigh(centred.T @ centred)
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


# ---- the same fit, factored ---------------------------------------------------
#
# A scan fits a rotation for every pair of layers. Done as above that is one
# large eigendecomposition for each pair. Instead, decompose each layer's
# centred keys once (Z = U S V^T, facts by directions); then for a pair of
# layers M = Z_B^T Z_A = V_B (S_B U_B^T U_A S_A) V_A^T, and the rotation is
# V_B polar(S_B U_B^T U_A S_A) V_A^T: a small problem per pair, the same answer.
# Keeping only the first k columns is the post's fit on the top k principal
# components.

@dataclass
class Basis:
    mu: torch.Tensor   # (d,)
    u: torch.Tensor    # (facts, r)  one row per fact, in the order given
    s: torch.Tensor    # (r,)        descending
    v: torch.Tensor    # (d, r)


def basis(z: torch.Tensor) -> Basis:
    mu, c = centre(z)
    n, d = c.shape
    if n <= d:
        lam, u = eigh(c @ c.T)
        order = torch.argsort(lam, descending=True)
        lam, u = lam[order], u[:, order]
        keep = lam > (RANK_TOL ** 2) * lam[0]
        s, u = lam[keep].sqrt(), u[:, keep]
        return Basis(mu, u, s, (c.T @ u) / s)
    lam, v = eigh(c.T @ c)
    order = torch.argsort(lam, descending=True)
    lam, v = lam[order], v[:, order]
    keep = lam > (RANK_TOL ** 2) * lam[0]
    s, v = lam[keep].sqrt(), v[:, keep]
    return Basis(mu, (c @ v) / s, s, v)


def shuffled(a: Basis, seed: int) -> Basis:
    """Control: the donor's facts paired to the wrong facts."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(a.u.shape[0], generator=g).to(a.u.device)
    return Basis(a.mu, a.u[perm], a.s, a.v)


@dataclass
class FactoredMap:
    mu_a: torch.Tensor
    mu_b: torch.Tensor
    scale: float
    va: torch.Tensor   # (d_A, r_A)
    p: torch.Tensor    # (r_B, r_A)
    vb: torch.Tensor   # (d_B, r_B)

    def __call__(self, z_a: torch.Tensor) -> torch.Tensor:
        z = z_a.to(self.p.dtype)
        return self.mu_b + self.scale * (((z - self.mu_a) @ self.va) @ self.p.T) @ self.vb.T

    @property
    def rot(self) -> torch.Tensor:
        return self.vb @ self.p @ self.va.T


def fit_bases(a: Basis, b: Basis, k: int | None = None) -> FactoredMap:
    """The post's map from two bases over the same facts; with ``k``, between
    the top k principal components of each (the rest of the recipient's key is
    left at its training mean)."""
    ua, sa, va = a.u[:, :k], a.s[:k], a.v[:, :k]
    ub, sb, vb = b.u[:, :k], b.s[:k], b.v[:, :k]
    p = polar((ub * sb).T @ (ua * sa))
    scale = (torch.linalg.norm(sb) / torch.linalg.norm(sa)).item()
    return FactoredMap(a.mu, b.mu, scale, va, p, vb)


def compose_factored(first: FactoredMap, second: FactoredMap) -> FactoredMap:
    """A -> B then B -> C as one map; see ``compose``."""
    p = second.p @ (second.va.T @ first.vb) @ first.p
    mu_c = second.mu_b + second.scale * (((first.mu_b - second.mu_a) @ second.va) @ second.p.T) @ second.vb.T
    return FactoredMap(first.mu_a, mu_c, first.scale * second.scale, first.va, p, second.vb)
