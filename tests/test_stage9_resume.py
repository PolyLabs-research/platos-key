import numpy as np
import pytest

from experiments import stage9_resume as resume


def vectors(ids):
    return np.full((len(ids), resume.s9.K), np.array(ids)[:, None], dtype=np.float16)


def test_interrupted_index_preserves_order_and_reuses_only_finished_blocks(tmp_path):
    target, work = tmp_path / "index.npy", tmp_path / "blocks"
    old = target.with_suffix(".part.npy")
    old.write_bytes(b"unverified")
    texts = list(range(1, 8))
    seen = []

    def interrupt(ids):
        seen.extend(ids)
        if ids[0] == 4:
            raise InterruptedError
        return vectors(ids)

    with pytest.raises(InterruptedError):
        resume.extend(target, work, texts, interrupt, 3, block=3)
    assert not target.exists()
    assert seen == texts[:6]
    seen.clear()

    def continue_run(ids):
        seen.extend(ids)
        return vectors(ids)

    assert not resume.extend(target, work, texts, continue_run, 1, block=3)
    assert not target.exists()
    assert resume.extend(target, work, texts, continue_run, 1, block=3)
    assert seen == texts[3:]
    np.testing.assert_array_equal(np.load(target), vectors(texts))
    assert old.read_bytes() == b"unverified"
    with pytest.raises(FileExistsError):
        resume.extend(target, work, texts, vectors, 1, block=3)


@pytest.mark.parametrize("bad", [0, np.inf, np.nan])
def test_incomplete_rows_never_published(tmp_path, bad):
    target, work = tmp_path / "index.npy", tmp_path / "blocks"
    with pytest.raises(ValueError):
        resume.extend(target, work, [1, bad], vectors, 1)
    assert not target.exists()
    assert not list(work.iterdir())
    np.save(work / "0-2.npy", vectors([1, bad]))
    with pytest.raises(ValueError):
        resume.extend(target, work, [1, 2], vectors, 1)
    assert not target.exists()


def test_verify_checks_last_short_block(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, "BLOCK", 2)
    path = tmp_path / "example.npy"
    np.save(path, vectors([1, 2, 3]))
    resume.verify_array(path, 3, resume.s9.K)
    with pytest.raises(ValueError):
        resume.verify_array(path, 2, resume.s9.K)
    np.save(path, vectors([1, 2, 0]))
    with pytest.raises(ValueError):
        resume.verify_array(path, 3, resume.s9.K)


def test_margin_uses_second_distinct_index_even_on_ties():
    from experiments.stage9_margin import first_two
    index = np.eye(3, dtype=np.float32)
    queries = np.tile(np.array([[0.4, 0.6, 0.5], [0.9, 0.1, 0.9]], dtype=np.float32), (65, 1))
    best, gap = first_two(queries, index)
    np.testing.assert_array_equal(best, np.tile([1, 0], 65))
    np.testing.assert_allclose(gap, np.tile([0.1, 0], 65), atol=1e-6)


def test_report_counts_predictions_as_groups():
    import json
    from experiments import stage9_report as report
    bars = json.loads((report.ROOT / "docs/predictions/stage9.json").read_text())
    sample = json.loads((report.ROOT / "docs/data/stage9/across1/result.json").read_text())
    verdicts = {k: {"bar": v, "holds": i > 1} for i, (k, v) in enumerate(bars.items())}
    text = report.report(sample, verdicts, bars)
    assert "9 of 10 predictions held" in text
    assert "| P1 | Retrieval of different names | failed | 1/3 |" in text
    assert "| P10 | Scrambled controls | held | 2/2 |" in text
    assert "19.16%" in text
    with pytest.raises(ValueError):
        report.report(sample, {}, bars)


def test_bare_restart_restores_input_order(tmp_path):
    target, work = tmp_path / "index.npy", tmp_path / "blocks"
    batches = [np.array([4, 1]), np.array([0, 3, 2])]
    texts = list(range(1, 6))
    assert not resume.extend(target, work, texts, vectors, 1, batches=batches)
    assert resume.extend(target, work, texts, vectors, 1, batches=batches)
    np.testing.assert_array_equal(np.load(target), vectors(texts))


def test_repeated_or_omitted_rows_block_publication(tmp_path):
    target, work = tmp_path / "index.npy", tmp_path / "blocks"
    with pytest.raises(ValueError, match="exactly once"):
        resume.extend(target, work, [1, 2, 3], vectors, 2, batches=[np.array([2]), np.array([0, 2])])
    assert not target.exists()


def test_original_bare_batch_boundaries_survive_replay():
    rows = [[0] * length for length in (4, 12, 18, 31, 65) for _ in range(1127)]
    plan = list(resume.s9.padded_batches(rows, list(range(len(rows)))))
    np.testing.assert_array_equal(np.concatenate(plan), np.arange(len(rows)))
    assert len(plan[0]) == 1024
    for idx in plan:
        sub = [rows[i] for i in idx]
        replay = list(resume.s9.padded_batches(sub, list(range(len(sub)))))
        assert len(replay) == 1
        assert len(replay[0]) == len(idx)
