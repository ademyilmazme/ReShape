"""Dataset readers and subset manifests. Data-dependent tests skip when data are absent."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from rsbench.datasets import abc, fit4cad, miniyaml, simjeb, subsets
from rsbench.manifest import MANIFEST_ROOT, split_of

SUBSET_NAMES = ["abc", "fusion_recon", "fusion_seg", "simjeb", "thingi", "fit4cad"]


def _manifest(name: str) -> dict:
    path = subsets.manifest_path(name)
    if not path.is_file():
        pytest.skip(f"manifest {path.name} not built")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- pure selection logic


def test_stratified_pick_is_deterministic_and_order_independent():
    items = [(f"m{i}", "a" if i % 3 else "b") for i in range(200)]
    q = {"a": 10, "b": 5}
    first = subsets.stratified_pick("t", items, q)
    second = subsets.stratified_pick("t", list(reversed(items)), q)
    assert first == second
    assert sum(1 for _, s in first if s == "a") == 10
    assert sum(1 for _, s in first if s == "b") == 5
    assert subsets.stratified_pick("other", items, q) != first  # dataset name is part of the salt


def test_stratified_pick_takes_all_when_stratum_small():
    assert len(subsets.stratified_pick("t", [("x", "a"), ("y", "a")], {"a": 5})) == 2


def test_bin_label_and_terciles():
    labels = ("lo", "mid", "hi")
    assert subsets.bin_label(5, (10, 100), labels) == "lo"
    assert subsets.bin_label(10, (10, 100), labels) == "mid"
    assert subsets.bin_label(1e9, (10, 100), labels) == "hi"
    terc = subsets.rank_terciles({f"k{i}": float(i) for i in range(9)})
    assert sorted(set(terc.values())) == ["large", "medium", "small"]
    assert terc["k0"] == "small"
    assert terc["k8"] == "large"


def test_stl_triangle_count_from_size():
    assert subsets.stl_triangles(84 + 50 * 123) == 123


def test_split_is_stable():
    assert split_of("abc:00000006_x_001") == split_of("abc:00000006_x_001")
    counts = {s: 0 for s in ("dev", "val", "test")}
    for i in range(2000):
        counts[split_of(f"k{i}")] += 1
    assert 1100 < counts["dev"] < 1300
    assert 300 < counts["test"] < 500


# ---------------------------------------------------------------- manifests


@pytest.mark.parametrize("name", SUBSET_NAMES)
def test_manifest_well_formed(name):
    doc = _manifest(name)
    assert doc["items"]
    assert doc["n_items"] == len(doc["items"])
    assert len({it["id"] for it in doc["items"]}) == len(doc["items"])
    for it in doc["items"]:
        assert it["split"] in ("dev", "val", "test")
        assert it["split"] == split_of(f"{subsets.dataset_key(name)}:{it['id']}")
        for m in it["members"].values():
            assert "name" in m
            if "sha256" in m:
                assert len(m["sha256"]) == 64
                assert m["size"] >= 0
    path = MANIFEST_ROOT / f"subset_{name}.json"
    assert path.stat().st_size < 400_000


def _ids(doc: dict) -> list[str]:
    return [it["id"] for it in doc["items"]]


def test_selection_reproduces_simjeb_manifest():
    doc = _manifest("simjeb")
    try:
        sel = subsets.select_simjeb()
    except FileNotFoundError:
        pytest.skip("SimJEB metadata not present")
    assert _ids(sel) == _ids(doc)


def test_selection_reproduces_fit4cad_manifest():
    doc = _manifest("fit4cad")
    if not fit4cad.FIT4CAD_DIR.is_dir():
        pytest.skip("Fit4CAD not present")
    assert _ids(subsets.select_fit4cad()) == _ids(doc)


def test_selection_reproduces_abc_manifest():
    doc = _manifest("abc")
    if not (abc.INDEX_DIR / "abc_index_step.json").is_file():
        pytest.skip("ABC index cache not built")
    assert _ids(subsets.select_abc()) == _ids(doc)


def test_selection_reproduces_thingi_manifest():
    from rsbench.datasets import thingi

    doc = _manifest("thingi")
    if not thingi.MEMBER_CACHE.is_file():
        pytest.skip("Thingi10K member cache not built")
    assert _ids(subsets.select_thingi()) == _ids(doc)


def test_extracted_files_match_manifest_sizes():
    doc = _manifest("simjeb")
    for it in doc["items"][:5]:
        for role, m in it["members"].items():
            path = subsets.SUBSET_ROOT / "simjeb" / role / m["name"]
            if not path.is_file():
                pytest.skip("subset data not extracted")
            assert path.stat().st_size == m["size"]


# ---------------------------------------------------------------- readers on synthetic input


def test_miniyaml_block_and_flow():
    text = (
        "curves:\n- closed: false\n  knots: [0.0, 1.5,\n    2.5]\n  type: BSpline\n"
        "- direction: [0.0, 0.0, -1.0]\n  type: Line\n"
        "surfaces:\n- coefficients: [1, 0, 0, -2.5e-1]\n"
        "  type: Plane\n  name: 'a b'\n"
    )
    d = miniyaml.loads(text)
    assert d["curves"][0]["knots"] == [0.0, 1.5, 2.5]
    assert d["curves"][0]["closed"] is False
    assert d["curves"][1]["type"] == "Line"
    assert d["surfaces"][0]["coefficients"] == [1, 0, 0, -0.25]
    assert d["surfaces"][0]["name"] == "a b"


def test_read_stl_binary_and_weld():
    tris = np.array(
        [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]]], dtype="<f4"
    )
    blob = bytearray(80) + struct.pack("<I", 2)
    for t in tris:
        blob += struct.pack("<3f", 0, 0, 1) + t.tobytes() + b"\x00\x00"
    v, tri, binary = abc.read_stl(bytes(blob))
    assert binary
    assert v.shape == (6, 3)
    assert tri.shape == (2, 3)
    wv, wt = abc.weld(v, tri)
    assert len(wv) == 4
    assert wt.shape == (2, 3)


def test_abc_member_parsing():
    path = "00000006\\00000006_d4fe04f0f5f84b52bd4f10e4_trimesh_001.stl"
    assert abc.model_key(path) == "00000006_d4fe04f0f5f84b52bd4f10e4_001"
    assert abc.model_key("00000006") is None


def test_simjeb_check_model_synthetic():
    obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    cols = ["id", "surf", "x", "y", "z"]
    for c in simjeb.CASES:
        cols += [f"{c}_xdisp", f"{c}_ydisp", f"{c}_zdisp", f"{c}_magdisp", f"{c}_stress"]
    rows = [
        [1, 1, 0, 0, 0],
        [2, 2, 1, 0, 0],
        [3, 3, 0, 1, 0.0],
        [4, 0, 5, 5, 5],
    ]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(x) for x in r + [0.0] * 20))
    rec = simjeb.check_model(obj, ("\n".join(lines) + "\n").encode())
    assert rec["max_coord_diff"] == 0.0
    assert rec["n_surf_nodes"] == 3
    assert rec["surf_nodes_are_first_ids"]
    assert rec["ids_contiguous_1_n"]
    assert rec["obj_faces_use_only_surf_nodes"]


def test_parse_deck_loads_fixed_fields():
    deck = (
        b"SUBCASE        1\nMAT1           1113800.0        0.342   4.43-9\n"
        b"FORCE          2  129265       01.0     0.0     0.0     35585.77\n"
        b"MOMENT         5  129265       01.0     0.0     0.0     564924.2\n"
        b"SPC            1  129261  123456     0.0\n"
    )
    d = simjeb.parse_deck_loads(deck)
    assert d["subcases"] == 1
    assert d["n_spc"] == 1
    assert d["forces"][0][-1] == "35585.77"
    assert d["moments"][0][-1] == "564924.2"


def test_fit4cad_parametric_parser_tolerates_repeated_type(tmp_path):
    split_dir = tmp_path / "dataset" / "training_set"
    split_dir.mkdir(parents=True)
    (split_dir / "PC1_parametric.txt").write_text(
        "Primitive1:=[Torus, [Torus, [1 2 3]];\n\nPrimitive2 :=[Plane, [0 0 1 -2]];\n"
    )
    prims = fit4cad.read_primitives("PC1", "train", root=tmp_path)
    assert [p["type"] for p in prims] == ["Torus", "Plane"]
    assert prims[1]["params"] == [0.0, 0.0, 1.0, -2.0]
    assert fit4cad.count_malformed_primitives("PC1", "train", root=tmp_path) == 1


def test_miniyaml_nested_sequences():
    text = (
        "poles:\n- - [1.0, 2.0, 3.0]\n  - [4.0, 5.0, 6.0]\n"
        "- - [7.0, 8.0, 9.0]\n  - [0.0, 0.0, 1.0]\nx: 1\n"
    )
    d = miniyaml.loads(text)
    assert d["x"] == 1
    assert d["poles"][0] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert d["poles"][1][1] == [0.0, 0.0, 1.0]
