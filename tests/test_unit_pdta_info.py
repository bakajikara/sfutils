"""
Unit tests for pdta terminal records, generator types, INFO chunks, and reference errors.
"""

import pytest

from sfutils import SoundFontDecompiler, SoundFontParser
from tests.sf_builder import (
    build_sf_bytes,
    make_sine_pcm16,
    pack_bag,
    pack_gen,
    pack_inst,
    pack_phdr,
    pack_shdr,
)


def test_pdta_terminal_records_parsed_by_position(tmp_path):
    """Records starting with EOP/EOI/EOS, empty names, and custom terminal names are parsed by position."""
    pcm = make_sine_pcm16(64)
    smpl = (pcm.tobytes() + b"\x00" * (46 * 2)) * 2

    sf_path = tmp_path / "eop_names.sf2"
    sf_path.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        phdr_records=[
            pack_phdr("EOP Piano", preset=0, bank=0, bag_ndx=0),
            pack_phdr("", preset=1, bank=0, bag_ndx=1),
        ],
        pbag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True), pack_gen(41, 1, unsigned=True)],
        inst_records=[
            pack_inst("EOI Organ", bag_ndx=0),
            pack_inst("After EOI", bag_ndx=1),
        ],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True), pack_gen(53, 1, unsigned=True)],
        shdr_records=[
            pack_shdr("EOS Synth", 0, 64, 0, 0, 44100, 60, 0, 0, 1),
            pack_shdr("After EOS", 110, 174, 0, 0, 44100, 60, 0, 0, 1),
        ],
        eop_name=b"TerminalP",
        eoi_name=b"TerminalI",
        eos_name=b"TerminalS",
    ))

    parser = SoundFontParser(sf_path)
    parser.parse()

    assert [p["name"] for p in parser.get_preset_headers()] == ["EOP Piano", ""]
    assert [i["name"] for i in parser.get_instrument_headers()] == ["EOI Organ", "After EOI"]
    assert [s["name"] for s in parser.get_sample_headers()] == ["EOS Synth", "After EOS"]
    assert len(parser.get_preset_zones(1)) == 1
    assert len(parser.get_instrument_zones(1)) == 1

    out_dir = tmp_path / "out"
    SoundFontDecompiler(sf_path, out_dir).decompile()
    assert (out_dir / "presets" / "000-001_.json").exists()


def test_unsigned_generator_amount_above_32767(tmp_path):
    """sampleID, instrument, and sampleModes pack and unpack as unsigned 16-bit integers."""
    from sfutils import SoundFontCompiler

    sf_path = tmp_path / "high_id.sf2"
    sf_path.write_bytes(build_sf_bytes(
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 40000, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[
            pack_gen(54, 40001, unsigned=True),
            pack_gen(53, 40002, unsigned=True),
        ],
        shdr_records=[pack_shdr("S", 0, 0, 0, 0, 44100, 60, 0, 0, 1)],
    ))

    parser = SoundFontParser(sf_path)
    parser.parse()
    assert parser.get_preset_generators()[0]["amount"] == 40000
    assert parser.get_instrument_generators()[0]["amount"] == 40001
    assert parser.get_instrument_generators()[1]["amount"] == 40002
    assert SoundFontCompiler._pack_generator(54, 40001) == pack_gen(54, 40001, unsigned=True)


def test_generator_ordering_and_unknown_roundtrip_and_typo_error(tmp_path):
    """Misplaced range and trailing generators are ignored; unknown_<id> roundtrips; typos error."""
    import json
    from sfutils import SoundFontCompiler

    pcm = make_sine_pcm16(64)
    smpl = pcm.tobytes() + b"\x00" * (46 * 2)

    sf_path = tmp_path / "gen_order.sf2"
    sf_path.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[
            pack_gen(17, 100),
            pack_gen(43, 10 | (50 << 8), unsigned=True),
            pack_gen(41, 0, unsigned=True),
            pack_gen(48, 200),
        ],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[
            pack_gen(43, 0 | (127 << 8), unsigned=True),
            pack_gen(99, 1234),
            pack_gen(53, 0, unsigned=True),
            pack_gen(17, -500),
        ],
        shdr_records=[pack_shdr("S", 0, 64, 0, 0, 44100, 60, 0, 0, 1)],
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_path, out_dir).decompile()

    p_gens = json.loads((out_dir / "presets" / "000-000_P.json").read_text(encoding="utf-8"))["zones"][0]["generators"]
    assert "keyRange" not in p_gens
    assert "initialAttenuation" not in p_gens
    assert p_gens["pan"] == 100

    inst_json = json.loads((out_dir / "instruments" / "I.json").read_text(encoding="utf-8"))
    i_gens = inst_json["zones"][0]["generators"]
    assert "pan" not in i_gens
    assert i_gens["unknown_99"] == 1234

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()
    p2 = SoundFontParser(rebuilt)
    p2.parse()
    zone_gens = p2.get_instrument_zones(0)[0]["generators"]
    assert any(g["oper"] == 99 and g["amount"] == 1234 for g in zone_gens)

    inst_json["zones"][0]["generators"]["atackVolEnv"] = -5000
    (out_dir / "instruments" / "I.json").write_text(json.dumps(inst_json), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown generator name"):
        SoundFontCompiler(out_dir, str(tmp_path / "typo.sf2")).compile()


def test_info_irom_iver_extra_and_length_validation(tmp_path):
    """irom, binary iver, and extra INFO chunks roundtrip and oversized strings fail."""
    import json
    import struct
    from sfutils import SoundFontCompiler
    from sfutils.riff import make_zstr

    pcm = make_sine_pcm16(64)
    smpl = pcm.tobytes() + b"\x00" * (46 * 2)

    sf_path = tmp_path / "info_full.sf2"
    sf_path.write_bytes(build_sf_bytes(
        smpl_bytes=smpl,
        extra_info_chunks=[
            (b"irom", make_zstr("1MGM")),
            (b"iver", struct.pack("<HH", 2, 8)),
            (b"IART", make_zstr("Custom Artist")),
        ],
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True)],
        shdr_records=[pack_shdr("S", 0, 64, 0, 0, 44100, 60, 0, 0, 1)],
    ))

    out_dir = tmp_path / "decompiled"
    SoundFontDecompiler(sf_path, out_dir).decompile()

    info = json.loads((out_dir / "info.json").read_text(encoding="utf-8"))
    assert info["rom_name"] == "1MGM"
    assert info["rom_version"] == "2.08"
    assert info["IART"] == "Custom Artist"

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(out_dir, str(rebuilt)).compile()
    p2 = SoundFontParser(rebuilt)
    p2.parse()
    assert p2.info_data["rom_name"] == "1MGM"
    assert p2.info_data["rom_version"] == "2.08"
    assert p2.info_data["IART"] == "Custom Artist"

    info["bank_name"] = "A" * 260
    (out_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds max length"):
        SoundFontCompiler(out_dir, str(tmp_path / "too_long.sf2")).compile()


def test_unresolved_sample_and_instrument_references_raise_error(tmp_path):
    """Missing sample or instrument references raise ValueError."""
    import json
    from sfutils import SoundFontCompiler
    from tests.sf_builder import build_minimal_sf2

    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    work_dir = tmp_path / "work"
    SoundFontDecompiler(sf2_in, work_dir).decompile()

    inst_path = work_dir / "instruments" / "TestInst.json"
    inst_data = json.loads(inst_path.read_text(encoding="utf-8"))
    inst_data["zones"][0]["generators"]["sample"] = "DoesNotExist"
    inst_path.write_text(json.dumps(inst_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Sample reference not found"):
        SoundFontCompiler(work_dir, str(tmp_path / "bad_sample.sf2")).compile()

    inst_data["zones"][0]["generators"]["sample"] = "SineA4"
    inst_path.write_text(json.dumps(inst_data), encoding="utf-8")

    preset_path = work_dir / "presets" / "000-000_TestPreset.json"
    preset_data = json.loads(preset_path.read_text(encoding="utf-8"))
    preset_data["zones"][0]["generators"]["instrument"] = "NoSuchInstrument"
    preset_path.write_text(json.dumps(preset_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Instrument reference not found"):
        SoundFontCompiler(work_dir, str(tmp_path / "bad_inst.sf2")).compile()


def test_non_ascii_cp1252_decode_and_utf8_byte_boundary_roundtrip(tmp_path, caplog):
    """Non-ASCII cp1252 bytes decode cleanly and UTF-8 names truncate on character boundaries with warnings."""
    import logging
    from sfutils import SoundFontCompiler
    from sfutils.riff import make_fixed_str

    with caplog.at_level(logging.WARNING, logger="sfutils.riff"):
        fixed = make_fixed_str("グランドピアノ音源", 20, suffix="_L")
    assert len(fixed) == 20
    decoded = fixed.split(b"\x00", 1)[0].decode("utf-8")
    assert decoded.endswith("_L")
    assert len(decoded.encode("utf-8")) <= 20
    assert any("exceeds 20 bytes; truncating" in r.message for r in caplog.records)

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
