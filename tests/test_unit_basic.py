# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
Baseline unit tests for SF2/SF3 roundtrip using synthetic fixtures.
"""

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import build_minimal_sf2


def test_minimal_sf2_roundtrip(tmp_path):
    sf2_in = build_minimal_sf2(tmp_path / "minimal.sf2")
    out_dir = tmp_path / "decompiled"
    sf2_out = tmp_path / "rebuilt.sf2"

    SoundFontDecompiler(sf2_in, out_dir).decompile()
    SoundFontCompiler(out_dir, str(sf2_out)).compile()

    parser = SoundFontParser(sf2_out)
    parser.parse()

    assert parser.info_data["bank_name"] == "Test Bank"
    assert parser.info_data["version"] == "2.04"
    assert len(parser.get_sample_headers()) == 1
    assert parser.get_sample_headers()[0]["name"] == "SineA4"
    assert len(parser.get_instrument_headers()) == 1
    assert len(parser.get_preset_headers()) == 1
