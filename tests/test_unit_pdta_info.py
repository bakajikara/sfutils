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
