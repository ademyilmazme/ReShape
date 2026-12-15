# ruff: noqa: PT018, PT011
"""Nodal reader: header and delimiter variants, typed errors, units only when declared."""

from __future__ import annotations

import numpy as np
import pytest
from rsbench.deform import write_nodal_file

from reshape.core.config import ConfigError, FieldSemantics
from reshape.core.errors import InputError
from reshape.core.files import sha256_file
from reshape.morph import NodalField, parse_nodal_text, read_nodal_file

ROWS = [(1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0), (2, 1.0, 2.0, 3.0, 0.0, -0.2, 0.3)]


def _csv(header="Node ID,X,Y,Z,UX,UY,UZ", delim=",", rows=ROWS, prefix=""):
    lines = [prefix] if prefix else []
    if header:
        lines.append(header)
    lines += [delim.join(str(v) for v in r) for r in rows]
    return "\n".join(lines) + "\n"


def _code(text, **kw):
    with pytest.raises(InputError) as info:
        parse_nodal_text(text, name="t.csv", **kw)
    return info.value.code


def test_basic_parse_fields_and_labels():
    f = parse_nodal_text(
        "# units: mm\n# coordinate_system: global\n" + _csv(),
        name="t.csv",
        semantics="forward",
        direction="hot_to_cold",
    )
    assert isinstance(f, NodalField) and f.n == 2
    assert f.node_ids.tolist() == [1, 2] and f.X[1].tolist() == [1, 2, 3]
    assert f.U[1].tolist() == [0.0, -0.2, 0.3]
    assert f.semantics is FieldSemantics.FORWARD and f.direction == "hot_to_cold"
    assert f.coordinate_system == "global" and f.unit_factor == 1.0
    assert f.source.metadata["units"] == "mm" and f.source.delimiter == "comma"
    assert f.source.header_map == ("id", "x", "y", "z", "ux", "uy", "uz")
    assert f.validation is None


@pytest.mark.parametrize(
    "header",
    [
        "Node ID,X,Y,Z,UX,UY,UZ",
        "node_id,x,y,z,ux,uy,uz",
        "NID,X(mm),Y(mm),Z(mm),U1,U2,U3",
        "Label,Xcoord,Ycoord,Zcoord,Dx,Dy,Dz",
        "ID, x , y , z , dispX, dispY, dispZ",
        "Node,X,Y,Z,UX,UY,UZ",
    ],
)
def test_header_aliases(header):
    f = parse_nodal_text(_csv(header), name="t.csv")
    assert f.n == 2 and f.U[0].tolist() == [0.1, 0.0, 0.0]


@pytest.mark.parametrize(("delim", "name"), [(",", "comma"), (";", "semicolon"),
                                              ("\t", "tab"), (" ", "whitespace")])  # fmt: skip
def test_delimiters(delim, name):
    header = delim.join(["NodeID", "X", "Y", "Z", "UX", "UY", "UZ"])
    f = parse_nodal_text(_csv(header, delim), name="t.csv")
    assert f.n == 2 and f.source.delimiter == name and f.X[1].tolist() == [1, 2, 3]


def test_whitespace_header_with_spaced_node_id():
    f = parse_nodal_text("Node ID X Y Z UX UY UZ\n1 0 0 0 1 2 3\n", name="t.txt")
    assert f.n == 1 and f.U[0].tolist() == [1, 2, 3] and f.source.delimiter == "whitespace"


def test_semicolon_with_decimal_commas_is_not_taken_for_comma():
    text = "NodeID;X;Y;Z;UX;UY;UZ\n1;0,5;0;0;0;0;0\n"
    assert _code(text) == "INPUT.NON_NUMERIC"  # decimal commas are refused, not misparsed


def test_comments_blank_lines_no_header_and_reordered_header():
    f = parse_nodal_text("// note\n# free text\n\n1 0 0 0 0.1 0 0\n\n2 1 0 0 0.1 0 0\n", name="t")
    assert f.n == 2 and not f.source.has_header
    g = parse_nodal_text("X,Y,Z,UX,UY,UZ,Node ID\n1,2,3,0,0,1,9\n", name="t")
    assert (
        g.node_ids.tolist() == [9] and g.X[0].tolist() == [1, 2, 3] and g.U[0].tolist() == [0, 0, 1]
    )


def test_extra_columns_are_ignored_and_recorded():
    f = parse_nodal_text("NodeID,X,Y,Z,UX,UY,UZ,Temp\n1,0,0,0,1,2,3,300\n", name="t")
    assert f.U[0].tolist() == [1, 2, 3] and f.source.ignored_columns == ("Temp",)
    assert f.source.n_columns == 8


def test_bom_and_crlf(tmp_path):
    p = tmp_path / "b.csv"
    p.write_bytes(("﻿" + _csv()).replace("\n", "\r\n").encode("utf-8"))
    assert read_nodal_file(p).n == 2


def test_error_missing_columns():
    assert _code("1,2,3,4,5,6\n") == "INPUT.MISSING_COLUMNS"  # headerless, six columns
    assert _code("NodeID,X,Y,Z,UX,UY\n1,2,3,4,5,6\n") == "INPUT.MISSING_COLUMNS"
    assert _code("a,b,c\n1,2,3\n") == "INPUT.MISSING_COLUMNS"
    assert _code("1 2 3 4 5 6 7 8\n") == "INPUT.MISSING_COLUMNS"


def test_error_bad_header_duplicate_alias():
    assert _code("NodeID,X,Y,Z,UX,UY,UZ,Xcoord\n1,2,3,4,5,6,7,8\n") == "INPUT.BAD_HEADER"


def test_error_ragged_rows_names_the_line():
    text = "NodeID,X,Y,Z,UX,UY,UZ\n1,0,0,0,0,0,0\n2,0,0,0,0,0\n"
    with pytest.raises(InputError) as info:
        parse_nodal_text(text, name="t.csv")
    assert info.value.code == "INPUT.RAGGED_ROWS" and "line 3" in info.value.issue.message


def test_error_non_numeric_names_line_and_column():
    text = "NodeID,X,Y,Z,UX,UY,UZ\n1,0,0,0,0,0,0\n2,0,abc,0,0,0,0\n"
    with pytest.raises(InputError) as info:
        parse_nodal_text(text, name="t.csv")
    msg = info.value.issue.message
    assert info.value.code == "INPUT.NON_NUMERIC" and "line 3" in msg and "column 3" in msg


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "-inf"])
def test_error_non_finite_values(bad):
    text = f"NodeID,X,Y,Z,UX,UY,UZ\n1,0,0,0,0,0,0\n2,{bad},0,0,0,0,0\n"
    assert _code(text) == "INPUT.NON_FINITE"


def test_error_non_integer_id():
    assert _code("NodeID,X,Y,Z,UX,UY,UZ\n1.5,0,0,0,0,0,0\n") == "INPUT.NON_INTEGER_ID"


def test_error_duplicate_ids():
    text = "NodeID,X,Y,Z,UX,UY,UZ\n1,0,0,0,0,0,0\n2,0,0,0,0,0,0\n1,5,5,5,0,0,0\n"
    with pytest.raises(InputError) as info:
        parse_nodal_text(text, name="t.csv")
    assert info.value.code == "NODAL.DUPLICATE_IDS" and "[1]" in info.value.issue.message


def test_error_empty_comment_only_and_header_only():
    assert _code("") == "INPUT.EMPTY_FILE"
    assert _code("# units: mm\n# nothing else\n\n") == "INPUT.EMPTY_FILE"
    assert _code("NodeID,X,Y,Z,UX,UY,UZ\n") == "INPUT.EMPTY_FILE"


def test_file_level_errors(tmp_path):
    with pytest.raises(InputError) as missing:
        read_nodal_file(tmp_path / "none.csv")
    assert missing.value.code == "INPUT.FILE_NOT_FOUND"
    empty = tmp_path / "e.csv"
    empty.write_bytes(b"")
    with pytest.raises(InputError) as e:
        read_nodal_file(empty)
    assert e.value.code == "INPUT.EMPTY_FILE"
    binary = tmp_path / "b.csv"
    binary.write_bytes(b"\xff\xfe\x00\x01\x80\x81")
    with pytest.raises(InputError) as b:
        read_nodal_file(binary)
    assert b.value.code == "INPUT.UNREADABLE"


def test_unit_factor_applies_only_when_declared():
    text = "# units: m\n" + _csv()
    plain = parse_nodal_text(text, name="t")
    assert plain.unit_factor == 1.0 and plain.X[1].tolist() == [1, 2, 3]  # never inferred
    scaled = parse_nodal_text(text, name="t", unit_factor=1000.0)
    assert scaled.unit_factor == 1000.0
    assert scaled.X[1].tolist() == [1000, 2000, 3000] and scaled.U[1].tolist() == [0, -200, 300]
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        assert _code(text, unit_factor=bad) == "INPUT.BAD_UNIT_FACTOR"


@pytest.mark.parametrize("direction", ["hot_to_cold", "cold_to_hot", "unspecified"])
@pytest.mark.parametrize("semantics", list(FieldSemantics))
def test_u_is_never_reversed_or_modified_by_labels(direction, semantics):
    f = parse_nodal_text(_csv(), name="t", semantics=semantics, direction=direction)
    assert f.U.tolist() == [[0.1, 0, 0], [0, -0.2, 0.3]]
    assert f.direction == direction and f.semantics is semantics


def test_label_validation():
    with pytest.raises(ConfigError):
        parse_nodal_text(_csv(), name="t", direction="sideways")
    with pytest.raises(ConfigError):
        parse_nodal_text(_csv(), name="t", semantics="backward")


def test_arrays_are_read_only_and_source_has_checksum(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text(_csv())
    f = read_nodal_file(p)
    for arr in (f.node_ids, f.X, f.U):
        assert not arr.flags.writeable
    assert f.source.sha256 == sha256_file(p) and f.source.name == "n.csv"
    assert f.source.size_bytes == p.stat().st_size
    assert str(tmp_path) not in str(f.summary())  # no directory in the shareable summary


def test_roundtrip_with_the_rsbench_writer_is_lossless(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.arange(100, 150)
    X, U = rng.normal(size=(50, 3)) * 30, rng.normal(size=(50, 3)) * 1e-3
    for delim in ("comma", "semicolon", "tab", "space"):
        p = write_nodal_file(tmp_path / f"{delim}.txt", ids, X, U, {"units": "mm"}, delimiter=delim)
        f = read_nodal_file(p)
        assert (f.node_ids == ids).all() and np.array_equal(f.X, X) and np.array_equal(f.U, U)


def test_cross_check_against_the_rsbench_reader(tmp_path):
    from rsbench.deform import read_nodal_file as rs_read

    rng = np.random.default_rng(1)
    X, U = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
    p = write_nodal_file(tmp_path / "n.csv", np.arange(20), X, U, {"units": "mm"})
    ours, theirs = read_nodal_file(p), rs_read(p)
    assert np.array_equal(ours.X, theirs.X) and np.array_equal(ours.U, theirs.U)
    assert ours.source.metadata == theirs.metadata
