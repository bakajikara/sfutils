"""
Unit tests for SF3 compilation.
"""

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import build_minimal_sf2, make_ogg_bytes, write_sf_project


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


def test_sf3_gain_reencodes_existing_ogg_and_zero_gain_passes_through(tmp_path):
    """Existing .ogg passes through when gain is 0, and re-encodes with gain when non-zero."""
    import numpy as np
    import soundfile as sf

    mono_ogg = make_ogg_bytes(tmp_path, "mono_src.ogg", num_samples=1024)
    src_dir = write_sf_project(
        tmp_path / "gain_dir",
        version="3.01",
        bank_name="GainTest",
        sample_name="Tone",
        audio_ext=".ogg",
        audio_bytes=mono_ogg,
    )

    out_plain = tmp_path / "plain.sf3"
    SoundFontCompiler(src_dir, str(out_plain)).compile()
    p_plain = SoundFontParser(out_plain)
    p_plain.parse()
    shdr = p_plain.get_sample_headers()[0]
    assert p_plain.smpl_data[shdr["start"]:shdr["end"]] == mono_ogg

    out_gained = tmp_path / "gained.sf3"
    SoundFontCompiler(src_dir, str(out_gained), gain=-6.0).compile()
    gained_dir = tmp_path / "gained_dec"
    SoundFontDecompiler(out_gained, gained_dir).decompile()
    orig_pcm, _ = sf.read(src_dir / "samples" / "Tone.ogg", dtype="float32")
    gained_pcm, _ = sf.read(gained_dir / "samples" / "Tone.ogg", dtype="float32")
    assert np.max(np.abs(gained_pcm)) < np.max(np.abs(orig_pcm)) * 0.7
