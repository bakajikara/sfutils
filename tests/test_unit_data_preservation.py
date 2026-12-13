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


def test_sample_instrument_preset_collision_avoidance_and_roundtrip(tmp_path):
    """Duplicate names, case collisions, split stereo collisions, and reserved names do not overwrite."""
    from sfutils.decompiler import sanitize_filename

    assert sanitize_filename("CON") == "CON_"
    assert sanitize_filename("aux.txt") == "aux.txt_"
    assert sanitize_filename("Piano...") == "Piano"
    assert sanitize_filename("   ") == "unnamed"

    pcm = make_sine_pcm16(64)
    pad = b"\x00" * (46 * 2)
    stride = 64 + 46
    smpl = (pcm.tobytes() + pad) * 7
    shdrs = [
        pack_shdr("Piano_L_C4", 0 * stride, 0 * stride + 64, 0, 0, 44100, 60, 0, 1, 4),
        pack_shdr("Piano_R_C4", 1 * stride, 1 * stride + 64, 0, 0, 44100, 60, 0, 0, 2),
        pack_shdr("Piano_C4_L", 2 * stride, 2 * stride + 64, 0, 0, 44100, 60, 0, 0, 1),
        pack_shdr("Dup", 3 * stride, 3 * stride + 64, 0, 0, 44100, 60, 0, 0, 1),
        pack_shdr("Dup", 4 * stride, 4 * stride + 64, 0, 0, 44100, 60, 0, 0, 1),
        pack_shdr("Dup_1", 5 * stride, 5 * stride + 64, 0, 0, 44100, 60, 0, 0, 1),
        pack_shdr("dup", 6 * stride, 6 * stride + 64, 0, 0, 44100, 60, 0, 0, 1),
    ]

    sf_in = tmp_path / "collisions.sf2"
    sf_in.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        phdr_records=[
            pack_phdr("P", preset=0, bank=0, bag_ndx=0),
            pack_phdr("P", preset=0, bank=0, bag_ndx=1),
        ],
        pbag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True), pack_gen(41, 1, unsigned=True)],
        inst_records=[
            pack_inst("Inst", bag_ndx=0),
            pack_inst("Inst", bag_ndx=2),
        ],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0), pack_bag(2, 0)],
        igen_records=[
            pack_gen(53, 0, unsigned=True),
            pack_gen(53, 1, unsigned=True),
            pack_gen(53, 2, unsigned=True),
        ],
        shdr_records=shdrs,
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_in, out_dir, split_stereo=True).decompile()

    assert len(list((out_dir / "samples").glob("*.json"))) == 7
    assert len(list((out_dir / "instruments").glob("*.json"))) == 2
    assert len(list((out_dir / "presets").glob("*.json"))) == 2
    assert (out_dir / "samples" / "Piano_C4_L.json").exists()
    assert (out_dir / "samples" / "Piano_C4_R.json").exists()

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()
    p2 = SoundFontParser(rebuilt)
    p2.parse()
    assert len(p2.get_sample_headers()) == 7
    assert len(p2.get_instrument_headers()) == 2
    assert len(p2.get_preset_headers()) == 2


def test_broken_stereo_rom_and_linked_samples_roundtrip(tmp_path):
    """Broken stereo halves, ROM samples, and linkedSample roundtrip accurately."""
    import json
    import struct
    from sfutils.riff import make_zstr

    pcm = make_sine_pcm16(64)
    pad = b"\x00" * (46 * 2)
    stride = 64 + 46
    smpl = (pcm.tobytes() + pad) * 2

    sf_in = tmp_path / "special_types.sf2"
    sf_in.write_bytes(build_sf_bytes(
        extra_info_chunks=[
            (b"irom", make_zstr("1MGM")),
            (b"iver", struct.pack("<HH", 1, 0)),
        ],
        smpl_bytes=smpl,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0), pack_bag(2, 0)],
        igen_records=[
            pack_gen(53, 0, unsigned=True),
            pack_gen(53, 1, unsigned=True),
            pack_gen(53, 2, unsigned=True),
        ],
        shdr_records=[
            pack_shdr("BrokenHalf", 0, 64, 0, 0, 44100, 60, 0, 99, 4),
            pack_shdr("LinkedSmp", stride, stride + 64, 0, 0, 44100, 60, 0, 0, 8),
            pack_shdr("RomPiano", 100000, 105000, 101000, 104000, 22050, 60, 0, 0, 0x8001),
        ],
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_in, out_dir).decompile()

    broken_json = json.loads((out_dir / "samples" / "BrokenHalf.json").read_text(encoding="utf-8"))
    assert broken_json["sample_type"] == "stereo_left"
    assert broken_json["linked"] is False

    linked_json = json.loads((out_dir / "samples" / "LinkedSmp.json").read_text(encoding="utf-8"))
    assert linked_json["sample_type"] == "linked"
    assert linked_json["sample_link"] == 0

    rom_json = json.loads((out_dir / "samples" / "RomPiano.json").read_text(encoding="utf-8"))
    assert rom_json["is_rom"] is True
    assert rom_json["start"] == 100000 and rom_json["end"] == 105000
    assert not (out_dir / "samples" / "RomPiano.flac").exists()

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()
    p2 = SoundFontParser(rebuilt)
    p2.parse()
    by_name = {s["name"]: s for s in p2.get_sample_headers()}

    assert "BrokenHalf" in by_name
    assert by_name["BrokenHalf"]["sample_type"] == 4
    assert by_name["LinkedSmp"]["sample_type"] == 8
    assert by_name["RomPiano"]["sample_type"] == 0x8001
    assert by_name["RomPiano"]["start"] == 100000 and by_name["RomPiano"]["end"] == 105000
    assert by_name["RomPiano"]["start_loop"] == 101000 and by_name["RomPiano"]["end_loop"] == 104000
    assert by_name["RomPiano"]["sample_rate"] == 22050


def test_non_ascii_cp1252_decode_and_utf8_byte_boundary_roundtrip(tmp_path):
    """Non-ASCII cp1252 bytes decode cleanly and UTF-8 names truncate on character boundaries."""
    from sfutils.riff import make_fixed_str

    fixed = make_fixed_str("グランドピアノ音源", 20, suffix="_L")
    assert len(fixed) == 20
    decoded = fixed.split(b"\x00", 1)[0].decode("utf-8")
    assert decoded.endswith("_L")
    assert len(decoded.encode("utf-8")) <= 20

    pcm = make_sine_pcm16(64)
    smpl = pcm.tobytes() + b"\x00" * (46 * 2)
    cp1252_cop = "© 2025 Café".encode("cp1252") + b"\x00"
    if len(cp1252_cop) % 2 == 1:
        cp1252_cop += b"\x00"

    sf_in = tmp_path / "non_ascii.sf2"
    sf_in.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        extra_info_chunks=[(b"ICOP", cp1252_cop)],
        phdr_records=[pack_phdr("ピアノ".encode("utf-8"), 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("楽器A".encode("utf-8"), 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True)],
        shdr_records=[pack_shdr("波形1".encode("utf-8"), 0, 64, 0, 0, 44100, 60, 0, 0, 1)],
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_in, out_dir).decompile()

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()

    p2 = SoundFontParser(rebuilt)
    p2.parse()
    assert p2.info_data["copyright"] == "© 2025 Café"
    assert p2.get_preset_headers()[0]["name"] == "ピアノ"
    assert p2.get_instrument_headers()[0]["name"] == "楽器A"
    assert p2.get_sample_headers()[0]["name"] == "波形1"
