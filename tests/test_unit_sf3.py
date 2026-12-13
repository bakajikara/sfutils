"""
Unit tests for SF3 per-sample Vorbis handling, format conversion, and OGG/OGA processing.
"""

import json

import numpy as np
import soundfile as sf

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import (
    build_minimal_sf2,
    build_sf_bytes,
    make_ogg_bytes,
    make_sine_pcm16,
    pack_bag,
    pack_gen,
    pack_inst,
    pack_phdr,
    pack_shdr,
    write_sf_project,
)


def test_sf3_mixed_pcm_and_vorbis_samples_decompile(tmp_path):
    """SF3 files containing both uncompressed PCM and Vorbis samples decompile cleanly."""
    pcm = make_sine_pcm16(64)
    pcm_bytes = pcm.tobytes() + b"\x00" * (46 * 2)
    ogg_bytes = make_ogg_bytes(tmp_path, "vorbis.ogg", num_samples=512)
    smpl = pcm_bytes + ogg_bytes
    if len(smpl) % 2 == 1:
        smpl += b"\x00"

    sf3_path = tmp_path / "mixed.sf3"
    sf3_path.write_bytes(build_sf_bytes(
        version=(3, 1),
        smpl_bytes=smpl,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True), pack_gen(53, 1, unsigned=True)],
        shdr_records=[
            pack_shdr("RawPCM", 0, 64, 10, 50, 44100, 60, 0, 0, 1),
            pack_shdr("CompOgg", len(pcm_bytes), len(pcm_bytes) + len(ogg_bytes), 20, 400, 44100, 60, 0, 0, 0x0011),
        ],
    ))

    out_dir = tmp_path / "out_mixed"
    SoundFontDecompiler(sf3_path, out_dir).decompile()

    assert (out_dir / "samples" / "RawPCM.flac").exists()
    assert not (out_dir / "samples" / "RawPCM.ogg").exists()
    pcm_out, sr_out = sf.read(out_dir / "samples" / "RawPCM.flac", dtype="int16")
    assert sr_out == 44100
    assert np.array_equal(pcm_out, pcm)
    raw_meta = json.loads((out_dir / "samples" / "RawPCM.json").read_text(encoding="utf-8"))
    assert raw_meta["start_loop"] == 10 and raw_meta["end_loop"] == 50

    assert (out_dir / "samples" / "CompOgg.ogg").read_bytes() == ogg_bytes
    ogg_meta = json.loads((out_dir / "samples" / "CompOgg.json").read_text(encoding="utf-8"))
    assert ogg_meta["start_loop"] == 20 and ogg_meta["end_loop"] == 400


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
