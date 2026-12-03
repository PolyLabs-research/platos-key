"""The fresh facts: split by subject, and none of their subjects among stage 0's."""
from platos_key import facts, popqa


def test_fresh_facts_are_fresh_and_split_by_subject():
    fresh, views = popqa.all_facts()
    old = {f.subject.lower() for f in facts.all_facts()}
    assert len(fresh) == len(views) == 12737
    assert not any(f.subject.lower() in old for f in fresh)
    split = {}
    for f in fresh:
        assert split.setdefault(f.subject, f.split) == f.split
    assert {s: sum(f.split == s for f in fresh) for s in ("train", "val", "test")} == {"train": 3858, "val": 2564, "test": 6315}
    assert set(f.relation for f in fresh) == set(popqa.CANDIDATES)
    assert all(len(c) == 2 and all(t.count("{}") == 1 for t in c) for c in popqa.CANDIDATES.values())
