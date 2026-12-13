# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
Unit tests for RIFF framing, SF3 smpl alignment, and SF2.04 sm24 handling.
"""

import struct

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import make_ogg_bytes, write_sf_project


def _find_chunk_sizes(sf_bytes: bytes) -> dict[bytes, int]:
    """Returns ckSize values for top-level LIST chunks and sdta sub-chunks."""
    pos = 12
    sizes = {}
    while pos + 8 <= len(sf_bytes):
        cid = sf_bytes[pos:pos + 4]
        csize = struct.unpack("<I", sf_bytes[pos + 4:pos + 8])[0]
        if cid == b"LIST":
            ltype = sf_bytes[pos + 8:pos + 12]
            sizes[ltype] = csize
            if ltype == b"sdta":
                sub_pos = pos + 12
                sub_end = pos + 8 + csize
                while sub_pos + 8 <= sub_end:
                    scid = sf_bytes[sub_pos:sub_pos + 4]
                    ssize = struct.unpack("<I", sf_bytes[sub_pos + 4:sub_pos + 8])[0]
                    sizes[scid] = ssize
                    sub_pos += 8 + ssize + (ssize % 2)
        pos += 8 + csize + (csize % 2)
    return sizes


def test_sf3_odd_smpl_padded_to_even_cksize(tmp_path):
    """Odd-length OGG data in SF3 produces an even smpl ckSize without altering OGG bytes."""
    ogg_bytes = b""
    for n in range(400, 700):
        candidate = make_ogg_bytes(tmp_path, f"cand_{n}.ogg", num_samples=n)
        if len(candidate) % 2 == 1:
            ogg_bytes = candidate
            break
    assert len(ogg_bytes) % 2 == 1

    src_dir = write_sf_project(
        tmp_path / "src_sf3",
        version="3.01",
        bank_name="OddSF3",
        sample_name="OddSample",
        audio_ext=".ogg",
        audio_bytes=ogg_bytes,
    )

    out_sf3 = tmp_path / "out.sf3"
    SoundFontCompiler(src_dir, str(out_sf3)).compile()

    sizes = _find_chunk_sizes(out_sf3.read_bytes())
    assert sizes[b"smpl"] == len(ogg_bytes) + 1
    assert sizes[b"smpl"] % 2 == 0
    assert sizes[b"sdta"] == 4 + 8 + sizes[b"smpl"]

    re_dir = tmp_path / "decompiled"
    SoundFontDecompiler(out_sf3, re_dir).decompile()
    assert (re_dir / "samples" / "OddSample.ogg").read_bytes() == ogg_bytes

    parser = SoundFontParser(out_sf3)
    parser.parse()
    shdr = parser.get_sample_headers()[0]
    assert shdr["start"] == 0
    assert shdr["end"] == len(ogg_bytes)
