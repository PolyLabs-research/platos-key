"""The likeness measures against cases whose answer is known."""
import torch

from platos_key import likeness, maps
from tests.test_maps import planted


def test_rotated_copy_is_fully_alike():
    z_a, z_b, _ = planted(300, 30, 48, seed=21)
    assert abs(likeness.cka(likeness.gram(z_a), likeness.gram(z_b)) - 1) < 1e-9
    a, b = maps.basis(z_a), maps.basis(z_b)
    assert abs(likeness.procrustes(a, b) - 1) < 1e-9
    for centred in (False, True):
        na, nb = likeness.neighbours(z_a - z_a.mean(0), 10, centred), likeness.neighbours(z_b - z_b.mean(0), 10, centred)
        assert likeness.mutual_knn(na, nb) > 0.999
    fit = maps.fit_bases(maps.basis(z_a[:200]), maps.basis(z_b[:200]))
    assert likeness.explained(fit, z_a[200:], z_b[200:]) > 0.999
    assert likeness.cosine(fit, z_a[200:], z_b[200:]) > 0.999


def test_unrelated_keys_are_not_alike():
    g = torch.Generator().manual_seed(22)
    z_a = torch.randn(400, 30, generator=g, dtype=torch.float64)
    z_b = torch.randn(400, 48, generator=g, dtype=torch.float64)
    assert likeness.cka(likeness.gram(z_a), likeness.gram(z_b)) < 0.25
    near = likeness.mutual_knn(likeness.neighbours(z_a), likeness.neighbours(z_b))
    assert near < 0.08                      # chance is k / (n - 1) = 0.025
    fit = maps.fit_bases(maps.basis(z_a[:300]), maps.basis(z_b[:300]))
    assert likeness.explained(fit, z_a[300:], z_b[300:]) < 0.05
    assert abs(likeness.cosine(fit, z_a[300:], z_b[300:])) < 0.1


def test_neighbours_exclude_self():
    g = torch.Generator().manual_seed(23)
    z = torch.randn(50, 8, generator=g, dtype=torch.float64)
    near = likeness.neighbours(z, 5)
    assert near.shape == (50, 5)
    assert not (near == torch.arange(50)[:, None]).any()


def test_procrustes_on_top_components():
    z_a, z_b, _ = planted(300, 30, 48, seed=24, noise=0.5)
    a, b = maps.basis(z_a), maps.basis(z_b)
    full, top = likeness.procrustes(a, b), likeness.procrustes(a, b, 8)
    assert 0 < full <= 1 and 0 < top <= 1
    assert abs(likeness.procrustes(a, b, 10_000) - full) < 1e-12


def test_rank_of_own():
    z_a, z_b, _ = planted(200, 30, 48, seed=25, noise=0.05)
    fit = maps.fit_bases(maps.basis(z_a[:150]), maps.basis(z_b[:150]))
    rank = likeness.rank_of_own(fit(z_a[150:]) - fit.mu_b, z_b[150:] - fit.mu_b)
    assert (rank == 0).all()
    g = torch.Generator().manual_seed(26)
    unrelated = likeness.rank_of_own(torch.randn(50, 48, generator=g), torch.randn(50, 48, generator=g))
    assert (unrelated == 0).double().mean() < 0.2
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]]); idx = torch.tensor([[0.0, 2.0], [0.0, 3.0]])
    assert likeness.rank_of_own(q, idx).tolist() == [0, 0]      # ties are not counted as nearer


def test_rank_of_same_counts_any_row_with_the_label():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    idx = torch.tensor([[1.0, 0.1], [1.0, 0.0], [0.0, 1.0]])
    # rows 0 and 1 are one subject: row 1 of the index is nearest to query 0, and that is right
    assert likeness.rank_of_own(q, idx).tolist() == [1, 0, 0]
    assert likeness.rank_of_same(q, idx, torch.tensor([7, 7, 9])).tolist() == [0, 0, 0]
    assert likeness.rank_of_same(q, idx, torch.tensor([1, 2, 3])).tolist() == [1, 0, 0]
