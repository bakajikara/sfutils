"""
Unit tests for stereo auto-split, name collisions, special sample types, and non-ASCII text.
"""

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from tests.sf_builder import (
    build_sf_bytes,
    make_sine_pcm16,
    pack_bag,
    pack_gen,
    pack_inst,
    pack_phdr,
    pack_shdr,
)


def test_stereo_pair_with_differing_lr_metadata_auto_splits_losslessly(tmp_path):
    """Stereo pairs with different L/R metadata auto-split and roundtrip losslessly."""
    left_pcm = make_sine_pcm16(80, freq=440.0)
    right_pcm = make_sine_pcm16(100, freq=660.0)
    pad = b"\x00" * (46 * 2)
    smpl = left_pcm.tobytes() + pad + right_pcm.tobytes() + pad
    right_start = 80 + 46

    sf_in = tmp_path / "asym_stereo.sf2"
    sf_in.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True), pack_gen(53, 1, unsigned=True)],
        shdr_records=[
            pack_shdr("Asym_L", 0, 80, 10, 70, 44100, 60, -2, 1, 4),
            pack_shdr("Asym_R", right_start, right_start + 100, right_start + 20, right_start + 90, 48000, 62, 5, 0, 2),
        ],
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_in, out_dir, split_stereo=False).decompile()

    assert (out_dir / "samples" / "Asym_L.flac").exists()
    assert (out_dir / "samples" / "Asym_R.flac").exists()
    assert not (out_dir / "samples" / "Asym.flac").exists()

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()

    parser = SoundFontParser(rebuilt)
    parser.parse()
    shdrs = {s["sample_type"]: s for s in parser.get_sample_headers()}
    left_s, right_s = shdrs[4], shdrs[2]

    assert (left_s["end"] - left_s["start"]) == 80
    assert (right_s["end"] - right_s["start"]) == 100
    assert left_s["sample_rate"] == 44100 and right_s["sample_rate"] == 48000
    assert left_s["original_key"] == 60 and right_s["original_key"] == 62
    assert left_s["correction"] == -2 and right_s["correction"] == 5
    assert (left_s["start_loop"] - left_s["start"], left_s["end_loop"] - left_s["start"]) == (10, 70)
    assert (right_s["start_loop"] - right_s["start"], right_s["end_loop"] - right_s["start"]) == (20, 90)
