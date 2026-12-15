"""Minimal YAML subset reader (PyYAML is not installed).

Supports what the ABC feature files use: block mappings, block sequences, multi-line flow
sequences of scalars, and plain/quoted scalars. Not a general YAML parser; anchors, tags,
block scalars and flow mappings are not supported (``ValueError`` is raised on them).
"""

from __future__ import annotations

import json
import re

_NUM = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def _scalar(tok: str):
    tok = tok.strip()
    if tok in ("", "~", "null", "Null", "NULL"):
        return None
    if tok in ("true", "True", "TRUE"):
        return True
    if tok in ("false", "False", "FALSE"):
        return False
    if tok[0] in "'\"":
        if tok[0] == '"':
            return json.loads(tok)
        return tok[1:-1].replace("''", "'")
    if _NUM.fullmatch(tok):
        try:
            return int(tok)
        except ValueError:
            return float(tok)
    low = tok.lower()
    if low in (".inf", "+.inf"):
        return float("inf")
    if low == "-.inf":
        return float("-inf")
    if low == ".nan":
        return float("nan")
    return tok


def _flow(text: str):
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"unsupported flow value: {text[:40]}")
    inner = text[1:-1].strip()
    if not inner:
        return []
    if "[" in inner or "{" in inner:
        raise ValueError("nested flow collections are not supported")
    return [_scalar(t) for t in inner.split(",")]


def _logical_lines(text: str) -> list[tuple[int, str]]:
    raw = text.splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(raw):
        line = raw[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        # join multi-line flow sequences
        if (
            body.count("[") > body.count("]")
            and body.rstrip().endswith((",", "["))
            or ("[" in body and "]" not in body.split("[", 1)[1])
        ):
            while "]" not in body.split("[", 1)[1] and i < len(raw):
                body += " " + raw[i].strip()
                i += 1
        out.append((indent, body))
    return out


def _split_key(body: str) -> tuple[str, str] | None:
    if body[0] in "'\"":
        q = body[0]
        end = body.find(q, 1)
        if end > 0 and body[end + 1 : end + 2] == ":":
            return body[1:end], body[end + 2 :].strip()
        return None
    m = re.match(r"([^\s:\[\]{},#][^:]*?):(?:\s+(.*))?$", body)
    if m is None:
        return None
    return m.group(1), (m.group(2) or "").strip()


def _value(text: str):
    if text.startswith("["):
        return _flow(text)
    if text[:1] in "{&*!|>":
        raise ValueError(f"unsupported YAML construct: {text[:40]}")
    return _scalar(text)


def _parse_block(lines: list[tuple[int, str]], pos: int, indent: int):
    if lines[pos][1].startswith("- ") or lines[pos][1] == "-":
        return _parse_seq(lines, pos, indent)
    return _parse_map(lines, pos, indent)


def _parse_map(lines, pos, indent):
    result: dict = {}
    while pos < len(lines) and lines[pos][0] == indent and not lines[pos][1].startswith("- "):
        kv = _split_key(lines[pos][1])
        if kv is None:
            raise ValueError(f"cannot parse mapping line: {lines[pos][1][:60]}")
        key, rest = kv
        pos += 1
        if rest:
            result[key] = _value(rest)
        elif pos < len(lines) and (
            lines[pos][0] > indent or (lines[pos][0] == indent and lines[pos][1].startswith("- "))
        ):
            result[key], pos = _parse_block(lines, pos, lines[pos][0])
        else:
            result[key] = None
    return result, pos


def _parse_seq(lines, pos, indent):
    result: list = []
    while (
        pos < len(lines)
        and lines[pos][0] == indent
        and (lines[pos][1].startswith("- ") or lines[pos][1] == "-")
    ):
        body = lines[pos][1][1:].strip()
        if not body:
            pos += 1
            if pos < len(lines) and lines[pos][0] > indent:
                item, pos = _parse_block(lines, pos, lines[pos][0])
            else:
                item = None
            result.append(item)
            continue
        if body.startswith("- ") or body == "-":  # nested sequence opened on the same line
            sub_indent = indent + (len(lines[pos][1]) - len(lines[pos][1][1:].lstrip()))
            lines[pos] = (sub_indent, body)
            item, pos = _parse_seq(lines, pos, sub_indent)
            result.append(item)
            continue
        kv = _split_key(body) if not body.startswith("[") else None
        if kv is None:
            result.append(_value(body))
            pos += 1
            continue
        # inline mapping start: rewrite as a mapping at indent+2
        sub_indent = indent + (len(lines[pos][1]) - len(lines[pos][1][1:].lstrip()))
        lines[pos] = (sub_indent, body)
        item, pos = _parse_map(lines, pos, sub_indent)
        result.append(item)
    return result, pos


def loads(text: str):
    lines = _logical_lines(text)
    if not lines:
        return None
    value, pos = _parse_block(lines, 0, lines[0][0])
    if pos != len(lines):
        raise ValueError(f"trailing content at logical line {pos}: {lines[pos][1][:60]}")
    return value
