"""A small reader for PDS3 labels and the simple-cylindrical images they describe.

Enough of PDS3 for the map products this project reads (Kaguya GRS, LOLA):
``KEY = VALUE`` pairs, nested ``OBJECT``/``END_OBJECT`` blocks, values with
``<unit>`` suffixes, quoted strings, and an ``IMAGE`` of integer or float
samples in either byte order. The label is believed: byte order, sample type,
scaling and offset, missing and invalid constants and the map projection
are all read from it, never assumed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_PAIR = re.compile(r"^\s*([A-Z0-9_^:]+)\s*=\s*(.*?)\s*$")
_UNIT = re.compile(r"\s*<[^>]*>\s*$")


def _value(text):
    text = _UNIT.sub("", text.strip())
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1].strip()
    if text.startswith("("):
        return text
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_label(text):
    """A PDS3 label as nested dicts: top-level keys and ``OBJECT`` blocks.

    An object appears under its name (``label["IMAGE"]``); repeated objects
    of one name keep the last. Multi-line quoted values are joined.
    """
    root, stack = {}, []
    current = root
    lines = iter(text.splitlines())
    for line in lines:
        if line.strip() == "END":
            break
        m = _PAIR.match(line)
        if not m:
            continue
        key, val = m.groups()
        while val.count('"') % 2 == 1:          # quoted value spills over
            try:
                val += " " + next(lines).strip()
            except StopIteration:
                break
        if key == "OBJECT":
            block = {}
            current[val.strip()] = block
            stack.append(current)
            current = block
        elif key == "END_OBJECT":
            current = stack.pop() if stack else root
        else:
            current[key] = _value(val)
    return root


def read_label(path):
    return parse_label(Path(path).read_text(encoding="latin-1", errors="replace"))


_TYPES = {
    ("LSB_UNSIGNED_INTEGER", 8): "u1", ("MSB_UNSIGNED_INTEGER", 8): "u1",
    ("UNSIGNED_INTEGER", 8): "u1",
    ("LSB_UNSIGNED_INTEGER", 16): "<u2", ("MSB_UNSIGNED_INTEGER", 16): ">u2",
    ("LSB_INTEGER", 16): "<i2", ("MSB_INTEGER", 16): ">i2",
    ("LSB_UNSIGNED_INTEGER", 32): "<u4", ("MSB_UNSIGNED_INTEGER", 32): ">u4",
    ("LSB_INTEGER", 32): "<i4", ("MSB_INTEGER", 32): ">i4",
    ("PC_REAL", 32): "<f4", ("IEEE_REAL", 32): ">f4",
    ("PC_REAL", 64): "<f8", ("IEEE_REAL", 64): ">f8",
}


def read_image(label_path, image_path=None, offset_sign=1.0):
    """The ``IMAGE`` of a PDS3 product, scaled to physical values.

    Returns ``(values, label)``: ``values`` is float, row 0 as stored (north
    up for every product read here), with ``MISSING_CONSTANT`` and
    ``INVALID_CONSTANT`` set to NaN and ``value = stored * SCALING_FACTOR +
    offset_sign * OFFSET``. ``offset_sign`` exists because some products say
    in a comment that the offset is subtracted; the caller decides.
    """
    label_path = Path(label_path)
    label = read_label(label_path)
    image = label["IMAGE"]
    if image_path is None:
        pointer = str(label.get("^IMAGE", ""))
        name = re.search(r'"?([\w.\-]+\.(?:img|IMG|dat|DAT))"?', pointer)
        image_path = label_path.with_name(name.group(1) if name else
                                          label_path.stem + ".img")
    lines, samples = int(image["LINES"]), int(image["LINE_SAMPLES"])
    bands = int(image.get("BANDS", 1))
    key = (str(image["SAMPLE_TYPE"]), int(image["SAMPLE_BITS"]))
    if key not in _TYPES:
        raise ValueError(f"unsupported PDS3 sample type {key}")
    raw = np.fromfile(image_path, dtype=_TYPES[key])
    expected = lines * samples * bands
    if raw.size < expected:
        raise ValueError(f"{image_path}: {raw.size} samples, label says {expected}")
    raw = raw[:expected].reshape((bands, lines, samples) if bands > 1
                                 else (lines, samples))
    values = raw.astype(float)
    bad = np.zeros(raw.shape, bool)
    for k in ("MISSING_CONSTANT", "INVALID_CONSTANT", "NULL_CONSTANT"):
        if k in image and isinstance(image[k], (int, float)):
            bad |= raw == image[k]
    values = values * float(image.get("SCALING_FACTOR", 1.0)) \
        + offset_sign * float(image.get("OFFSET", 0.0))
    values[bad] = np.nan
    return values, label
