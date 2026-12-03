"""The shared space against a case whose answer is known."""
import torch

from platos_key import hub as hub_mod
from platos_key import maps


def planted_views(n, k, widths, seed, noise=0.0):
    """Views that are all one hidden set of points, each through its own rotation, scale and shift."""
    g = torch.Generator().manual_seed(seed)
    latent = torch.randn(n, k, generator=g, dtype=torch.float64) * torch.linspace(2.0, 0.5, k, dtype=torch.float64)
    views = {}
    for i, d in enumerate(widths):
        q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
        shift = torch.randn(d, generator=g, dtype=torch.float64)
        views[("m%d" % i, 0)] = shift + (1.0 + i) * latent @ q.T + noise * torch.randn(n, d, generator=g, dtype=torch.float64)
    return latent, views


def test_hub_recovers_planted_views():
    _, views = planted_views(400, 12, (20, 28, 36, 24), seed=1)
    fit = {key: maps.basis(z[:300]) for key, z in views.items()}
    hub = hub_mod.fit_hub(fit, 12)
    keys = list(views)
    for a in keys:
        for b in keys:
            assert torch.allclose(hub.across(a, b, views[a][300:]), views[b][300:], atol=1e-6)
    # every view's held-out keys land on the same points in the hub
    h = [hub.into(key, views[key][300:]) for key in keys]
    for other in h[1:]:
        assert torch.allclose(h[0], other, atol=1e-7)
    for v in hub.views.values():
        assert torch.allclose(v.q.T @ v.q, torch.eye(12, dtype=torch.float64), atol=1e-9)


def test_hub_of_two_views_matches_the_pair_rotation():
    _, views = planted_views(400, 10, (16, 22), seed=2, noise=0.05)
    (a, za), (b, zb) = views.items()
    hub = hub_mod.fit_hub({a: maps.basis(za[:300]), b: maps.basis(zb[:300])}, 10)
    pair = maps.fit_bases(maps.basis(za[:300]), maps.basis(zb[:300]), 10)
    got, want = hub.across(a, b, za[300:]), pair(za[300:])
    assert torch.nn.functional.cosine_similarity(got - hub.views[b].mu, want - pair.mu_b, dim=1).min() > 0.99


def test_added_view_joins_a_hub_built_without_it():
    _, views = planted_views(400, 12, (20, 28, 36, 24), seed=3, noise=0.02)
    keys = list(views)
    hub = hub_mod.fit_hub({key: maps.basis(views[key][:300]) for key in keys[:3]}, 12)
    hub.views[keys[3]] = hub_mod.add_view(hub, maps.basis(views[keys[3]][:300]))
    back = hub.across(keys[3], keys[0], views[keys[3]][300:])
    cos = torch.nn.functional.cosine_similarity(back - hub.views[keys[0]].mu, views[keys[0]][300:] - hub.views[keys[0]].mu, dim=1)
    assert cos.mean() > 0.99


def test_fewer_dimensions_than_the_views_have():
    _, views = planted_views(400, 12, (20, 28, 36), seed=4)
    hub = hub_mod.fit_hub({key: maps.basis(z[:300]) for key, z in views.items()}, 5)
    assert hub.k == 5
    a, b = list(views)[:2]
    out = hub.across(a, b, views[a][300:]) - hub.views[b].mu
    assert int(torch.linalg.matrix_rank(out, tol=1e-6)) == 5


def test_save_and_load(tmp_path):
    _, views = planted_views(200, 6, (10, 12), seed=5)
    hub = hub_mod.fit_hub({key: maps.basis(z) for key, z in views.items()}, 6)
    hub_mod.save(hub, tmp_path / "h.pt")
    again = hub_mod.load(tmp_path / "h.pt", device="cpu")
    a, b = list(views)
    assert torch.allclose(hub.across(a, b, views[a]), again.across(a, b, views[a]))
