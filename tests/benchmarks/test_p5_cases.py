"""P5.0 case builder: the fixed SimJEB dev subset (no morph is run)."""

import pytest
from rsbench import mode3_p5 as p5


def test_subset_size_and_split():
    cases, _ = p5.build_p5_dev_cases()
    assert len(cases) == 12
    assert len({c.case_id for c in cases}) == 12
    assert all(c.split == "dev" for c in cases)
    assert [c.model for c in cases][-2:] == list(p5.LOOSE_MODELS)


def test_subset_is_deterministic_and_matches_the_rule():
    a, _ = p5.build_p5_dev_cases()
    b, _ = p5.build_p5_dev_cases()
    assert a == b
    tight = p5.select_tight_models()
    assert len(tight) == 10
    assert tight == [m for m, _ in p5.P5_DEV_SUBSET[:10]]
    faces = [p5.DEV_REFERENCE[m][0] for m in tight]
    assert faces == sorted(faces)
    assert tight[-1] == "394"  # the largest model
    assert all(p5.DEV_REFERENCE[m][1] < 0.05 for m in tight)
    assert all(p5.DEV_REFERENCE[m][1] >= 0.05 for m in p5.LOOSE_MODELS)


def test_exclusions_have_reasons_and_cover_the_dev_split():
    cases, excluded = p5.build_p5_dev_cases()
    ex = {e["model"]: e["reason"] for e in excluded}
    assert all(ex.values())
    for m in p5.INVALID_STEP_DEV:
        assert "invalid" in ex[m]
    assert len(cases) + len(excluded) == 32  # dev split of the SimJEB subset
    assert not ({c.model for c in cases} & set(ex))


@pytest.mark.parametrize("model", ["459", "417", "394"])
def test_load_case_is_the_largest_displacement(model):
    chosen = dict(p5.P5_DEV_SUBSET)[model]
    assert p5.best_load_case(model) == chosen
