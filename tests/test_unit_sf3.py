"""
Unit tests for SF3 compilation.
"""

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import build_minimal_sf2


def test_cross_format_conversion_uses_target_default_version(tmp_path):
    """Cross-format conversion uses target default version instead of mixing major/minor."""
    sf2_in = build_minimal_sf2(tmp_path / "src.sf2", num_samples=512)
    sf2_dir = tmp_path / "sf2_dir"
    SoundFontDecompiler(sf2_in, sf2_dir).decompile()

    out_sf3 = tmp_path / "converted.sf3"
    SoundFontCompiler(sf2_dir, str(out_sf3)).compile()
    assert SoundFontParser(out_sf3).get_version() == "3.01"

    sf3_dir = tmp_path / "sf3_dir"
    SoundFontDecompiler(out_sf3, sf3_dir).decompile()
    out_sf2 = tmp_path / "back.sf2"
    SoundFontCompiler(sf3_dir, str(out_sf2)).compile()
    assert SoundFontParser(out_sf2).get_version() == "2.04"
