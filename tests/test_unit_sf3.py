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


def test_sf3_stereo_ogg_split_and_mono_2ch_error(tmp_path):
    """2ch stereo .ogg with stereo sample_type splits to mono L/R; with mono raises ValueError."""
    import json
    import pytest
    import soundfile as sf

    stereo_ogg = make_ogg_bytes(tmp_path, "stereo_src.ogg", num_samples=512, channels=2)
    src_dir = write_sf_project(
        tmp_path / "stereo_ogg_dir",
        version="3.01",
        bank_name="StereoOgg",
        sample_name="St",
        sample_type="stereo",
        audio_ext=".ogg",
        audio_bytes=stereo_ogg,
    )

    out_sf3 = tmp_path / "stereo_out.sf3"
    SoundFontCompiler(src_dir, str(out_sf3)).compile()

    re_dir = tmp_path / "re_stereo"
    SoundFontDecompiler(out_sf3, re_dir).decompile()
    assert sf.info(re_dir / "samples" / "St_L.ogg").channels == 1
    assert sf.info(re_dir / "samples" / "St_R.ogg").channels == 1

    meta = json.loads((src_dir / "samples" / "St.json").read_text(encoding="utf-8"))
    meta["sample_type"] = "mono"
    (src_dir / "samples" / "St.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected mono audio"):
        SoundFontCompiler(src_dir, str(tmp_path / "bad_mono.sf3")).compile()


def test_sf3_oga_passthrough(tmp_path):
    """Mono Vorbis .oga passes through directly when gain is 0."""
    mono_ogg = make_ogg_bytes(tmp_path, "mono_src.ogg", num_samples=512)
    src_dir = write_sf_project(
        tmp_path / "oga_dir",
        version="3.01",
        bank_name="OgaTest",
        sample_name="Tone",
        audio_ext=".oga",
        audio_bytes=mono_ogg,
    )

    out_sf3 = tmp_path / "plain.sf3"
    SoundFontCompiler(src_dir, str(out_sf3)).compile()
    parser = SoundFontParser(out_sf3)
    parser.parse()
    shdr = parser.get_sample_headers()[0]
    assert parser.smpl_data[shdr["start"]:shdr["end"]] == mono_ogg


def test_sf3_invalid_loop_points_reset_on_compile(tmp_path):
    """Out-of-range SF3 loop points reset to 0 during compilation."""
    mono_ogg = make_ogg_bytes(tmp_path, "mono_src.ogg", num_samples=1024)
    src_dir = write_sf_project(
        tmp_path / "loop_dir",
        version="3.01",
        bank_name="LoopTest",
        sample_name="Tone",
        audio_ext=".ogg",
        audio_bytes=mono_ogg,
        start_loop=-50,
        end_loop=999999,
    )

    out_sf3 = tmp_path / "compiled.sf3"
    SoundFontCompiler(src_dir, str(out_sf3)).compile()
    p_out = SoundFontParser(out_sf3)
    p_out.parse()
    shdr = p_out.get_sample_headers()[0]
    assert shdr["start_loop"] == 0 and shdr["end_loop"] == 0
