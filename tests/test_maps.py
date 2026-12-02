"""The maps against known answers. No model is loaded; everything is on the CPU."""
import numpy as np
import torch

from platos_key import maps


def planted(n, d_a, d_b, seed, noise=0.0, spread=(3.0, 0.3)):
    """Keys of a made-up model B that is model A through a known rotation."""
    g = torch.Generator().manual_seed(seed)
    z_a = torch.randn(n, d_a, generator=g, dtype=torch.float64) * torch.linspace(*spread, d_a, dtype=torch.float64)
    big, small = max(d_a, d_b), min(d_a, d_b)
    q, _ = torch.linalg.qr(torch.randn(big, small, generator=g, dtype=torch.float64))
    rot = q if d_b >= d_a else q.T
    mu_a = torch.randn(d_a, generator=g, dtype=torch.float64)
    mu_b = torch.randn(d_b, generator=g, dtype=torch.float64)
    z_b = mu_b + 2.5 * z_a @ rot.T + noise * torch.randn(n, d_b, generator=g, dtype=torch.float64)
    return z_a + mu_a, z_b, rot


def test_polar_matches_svd():
    g = torch.Generator().manual_seed(0)
    for shape in ((40, 25), (25, 40), (30, 30)):
        m = torch.randn(*shape, generator=g, dtype=torch.float64)
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        assert torch.allclose(maps.polar(m), u @ vh, atol=1e-9)


def test_planted_rotation_is_recovered_wider_recipient():
    z_a, z_b, rot = planted(400, 30, 48, seed=1)
    fit = maps.fit_rotation(z_a, z_b)
    assert torch.allclose(fit.rot, rot, atol=1e-8)
    assert abs(fit.scale - 2.5) < 1e-8
    assert torch.allclose(fit(z_a), z_b, atol=1e-7)


def test_planted_projection_narrower_recipient():
    # d_B < d_A: B sees a projection of A. The best rotation equals the planted
    # projection only when A's keys are spread evenly over their directions;
    # with an uneven spread it leans toward A's wide directions (a property of
    # the fit, not a fault), and still maps held-out keys close to the truth.
    z_a, z_b, rot = planted(6000, 48, 30, seed=2, spread=(1.0, 1.0))
    fit = maps.fit_rotation(z_a[:5000], z_b[:5000])
    assert (fit.rot - rot).abs().max() < 0.05
    z_a, z_b, rot = planted(6000, 48, 30, seed=2)
    fit = maps.fit_rotation(z_a[:5000], z_b[:5000])
    assert (fit.rot - rot).abs().max() > 0.05
    assert torch.allclose(fit.rot @ fit.rot.T, torch.eye(30, dtype=torch.float64), atol=1e-9)
    held, true = fit(z_a[5000:]) - fit.mu_b, z_b[5000:] - fit.mu_b
    assert torch.nn.functional.cosine_similarity(held, true, dim=1).mean() > 0.8


def test_fewer_facts_than_dimensions_gives_partial_isometry():
    z_a, z_b, _ = planted(20, 30, 48, seed=3)
    fit = maps.fit_rotation(z_a, z_b)
    sing = torch.linalg.svdvals(fit.rot)
    kept = sing[sing > 0.5]
    assert len(kept) == 19                     # 20 facts, centred
    assert torch.allclose(kept, torch.ones_like(kept), atol=1e-8)
    assert torch.allclose(fit(z_a), z_b, atol=1e-6)


def test_noise_tolerated():
    z_a, z_b, rot = planted(2000, 30, 48, seed=4, noise=0.2)
    fit = maps.fit_rotation(z_a, z_b)
    assert (fit.rot - rot).abs().max() < 0.05


def test_shuffled_and_random_controls_do_not_recover():
    z_a, z_b, rot = planted(400, 30, 48, seed=5)
    for control in (maps.fit_shuffled(z_a, z_b, seed=7), maps.fit_random(z_a, z_b, seed=7)):
        assert control.rot.shape == rot.shape
        overlap = (control.rot * rot).sum() / (rot * rot).sum()
        assert abs(overlap) < 0.3
    rnd = maps.fit_random(z_a, z_b, seed=7)
    assert torch.allclose(rnd.rot.T @ rnd.rot, torch.eye(30, dtype=torch.float64), atol=1e-10)


def test_compressed_equals_full_when_all_components_kept():
    z_a, z_b, _ = planted(400, 30, 30, seed=6)
    full, comp = maps.fit_rotation(z_a, z_b), maps.fit_compressed(z_a, z_b, 30)
    assert torch.allclose(full(z_a), comp(z_a), atol=1e-7)
    low = maps.fit_compressed(z_a, z_b, 5)
    assert int(torch.linalg.matrix_rank(low.rot, tol=1e-6)) == 5


def test_chain_of_planted_rotations_equals_direct():
    g = torch.Generator().manual_seed(8)
    z_a = torch.randn(500, 24, generator=g, dtype=torch.float64)
    q1, _ = torch.linalg.qr(torch.randn(32, 24, generator=g, dtype=torch.float64))
    q2, _ = torch.linalg.qr(torch.randn(40, 32, generator=g, dtype=torch.float64))
    z_b = 1.0 + 2.0 * z_a @ q1.T
    z_c = -0.5 + 0.5 * z_b @ q2.T
    # the two legs are fitted on different facts, as in the experiment
    ab = maps.fit_rotation(z_a[:300], z_b[:300])
    bc = maps.fit_rotation(z_b[200:], z_c[200:])
    chain = maps.compose(ab, bc)
    assert torch.allclose(chain(z_a), z_c, atol=1e-7)


def test_split_is_by_subject_and_stable():
    from platos_key import facts
    fs = facts.all_facts()
    by_subject = {}
    for f in fs:
        assert by_subject.setdefault(f.subject, f.split) == f.split
    counts = {s: sum(f.split == s for f in fs) for s in ("train", "val", "test")}
    assert counts == {"train": 6750, "val": 980, "test": 1916}
    assert len({(f.relation, f.subject) for f in fs}) == len(fs) == 9646
    assert [f.index for f in fs] == list(range(len(fs)))


def test_prompt_span():
    from platos_key import facts
    prompt, a, b = facts.prompt_and_span("The capital of {} is", "New Zealand")
    assert prompt == "The capital of New Zealand is" and prompt[a:b] == "New Zealand"


def test_factored_fit_equals_direct_fit():
    for n, d_a, d_b, seed in ((400, 30, 48, 11), (400, 48, 30, 12), (25, 30, 48, 13), (25, 48, 30, 14)):
        z_a, z_b, _ = planted(n + 50, d_a, d_b, seed=seed, noise=0.3)
        direct = maps.fit_rotation(z_a[:n], z_b[:n])
        fact = maps.fit_bases(maps.basis(z_a[:n]), maps.basis(z_b[:n]))
        assert abs(direct.scale - fact.scale) < 1e-9
        assert torch.allclose(direct.rot, fact.rot, atol=1e-7)
        assert torch.allclose(direct(z_a[n:]), fact(z_a[n:]), atol=1e-6)


def test_factored_compressed_equals_direct_compressed():
    z_a, z_b, _ = planted(400, 30, 48, seed=15, noise=0.3)
    for k in (5, 12, 30):
        direct = maps.fit_compressed(z_a, z_b, k)
        fact = maps.fit_bases(maps.basis(z_a), maps.basis(z_b), k)
        assert abs(direct.scale - fact.scale) < 1e-9
        assert torch.allclose(direct(z_a), fact(z_a), atol=1e-6)


def test_factored_shuffle_equals_direct_shuffle():
    z_a, z_b, _ = planted(300, 30, 48, seed=16, noise=0.3)
    direct = maps.fit_shuffled(z_a, z_b, seed=9)
    fact = maps.fit_bases(maps.shuffled(maps.basis(z_a), seed=9), maps.basis(z_b))
    assert torch.allclose(direct(z_a), fact(z_a), atol=1e-6)


def test_factored_chain_equals_dense_chain():
    g = torch.Generator().manual_seed(17)
    z_a = torch.randn(500, 24, generator=g, dtype=torch.float64)
    z_b = torch.randn(500, 32, generator=g, dtype=torch.float64) + z_a @ torch.randn(24, 32, generator=g, dtype=torch.float64)
    z_c = torch.randn(500, 40, generator=g, dtype=torch.float64) + z_b @ torch.randn(32, 40, generator=g, dtype=torch.float64)
    dense = maps.compose(maps.fit_rotation(z_a[:300], z_b[:300]), maps.fit_rotation(z_b[200:], z_c[200:]))
    fact = maps.compose_factored(maps.fit_bases(maps.basis(z_a[:300]), maps.basis(z_b[:300])),
                                 maps.fit_bases(maps.basis(z_b[200:]), maps.basis(z_c[200:])))
    assert torch.allclose(dense(z_a), fact(z_a), atol=1e-6)


def test_to_device_copies_in_pieces_without_change():
    import numpy as np
    from platos_key import experiment as ex
    rng = np.random.default_rng(0)
    for shape in ((700, 3072), (3, 5), (0, 4)):
        arr = rng.standard_normal(shape).astype(np.float32)
        assert np.array_equal(ex.to_device(arr, "cpu").numpy(), arr)


def test_large_eigh_goes_to_the_cpu_and_agrees():
    g = torch.Generator().manual_seed(31)
    c = torch.randn(60, 80, generator=g, dtype=torch.float64)
    m = c @ c.T
    lam, v = maps.eigh(m)
    assert torch.allclose((v * lam) @ v.T, m, atol=1e-9)
    assert maps.GPU_EIGH_LIMIT <= 2300      # sizes above 2,300 are not known to be safe on the GPU
