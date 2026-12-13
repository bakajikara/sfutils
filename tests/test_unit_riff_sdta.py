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


def test_sf2_odd_sample_count_sm24_has_even_cksize(tmp_path):
    """Odd sample counts in 24-bit SF2 produce an even sm24 ckSize and roundtrip losslessly."""
    import numpy as np
    import soundfile as sf

    num_samples = 101
    pcm24 = (np.arange(num_samples, dtype=np.int32) * 257) << 8
    src_dir = write_sf_project(
        tmp_path / "src_24",
        version="2.04",
        bank_name="Odd24",
        sample_name="Odd24",
        start_loop=10,
        end_loop=90,
    )
    sf.write(src_dir / "samples" / "Odd24.flac", pcm24, 44100, subtype="PCM_24")

    out_sf2 = tmp_path / "odd24.sf2"
    SoundFontCompiler(src_dir, str(out_sf2)).compile()

    sizes = _find_chunk_sizes(out_sf2.read_bytes())
    expected_samples = num_samples + 46
    assert sizes[b"smpl"] == expected_samples * 2
    assert sizes[b"sm24"] == expected_samples + 1
    assert sizes[b"sm24"] % 2 == 0

    re_dir = tmp_path / "re_24"
    SoundFontDecompiler(out_sf2, re_dir).decompile()
    data_out, sr_out = sf.read(re_dir / "samples" / "Odd24.flac", dtype="int32")
    assert sr_out == 44100
    assert (data_out == pcm24).all()


def test_sf2_sm24_validation_and_stereo_24bit_detection(tmp_path):
    """sm24 is preserved when size matches even for version < 2.04, ignored on size mismatch, and stereo 24-bit uses OR."""
    import numpy as np
    import soundfile as sf
    from tests.sf_builder import build_sf_bytes, make_sine_pcm16, pack_bag, pack_gen, pack_inst, pack_phdr, pack_shdr

    num_samples = 64
    pcm = make_sine_pcm16(num_samples)
    smpl = pcm.tobytes() + b"\x00" * (46 * 2)
    valid_sm24 = bytes([0x55] * (num_samples + 46))

    # Version 2.01 with matching sm24 size preserves 24-bit data
    sf_201 = tmp_path / "v201.sf2"
    sf_201.write_bytes(build_sf_bytes(
        version=(2, 1),
        smpl_bytes=smpl,
        sm24_bytes=valid_sm24,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True)],
        shdr_records=[pack_shdr("S", 0, num_samples, 0, 0, 44100, 60, 0, 0, 1)],
    ))
    out_201 = tmp_path / "out_201"
    SoundFontDecompiler(sf_201, out_201).decompile()
    assert sf.info(out_201 / "samples" / "S.flac").subtype == "PCM_24"

    # Mismatched sm24 size ignores sm24
    sf_bad = tmp_path / "bad_sm24.sf2"
    sf_bad.write_bytes(build_sf_bytes(
        version=(2, 4),
        smpl_bytes=smpl,
        sm24_bytes=b"\x55" * 10,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True)],
        shdr_records=[pack_shdr("S", 0, num_samples, 0, 0, 44100, 60, 0, 0, 1)],
    ))
    out_bad = tmp_path / "out_bad"
    SoundFontDecompiler(sf_bad, out_bad).decompile()
    assert sf.info(out_bad / "samples" / "S.flac").subtype == "PCM_16"

    # Stereo pair with non-zero LSB only on left channel preserves 24-bit output
    stereo_smpl = smpl + make_sine_pcm16(num_samples, freq=880.0).tobytes() + b"\x00" * (46 * 2)
    stereo_sm24 = bytes([0x37] * num_samples) + b"\x00" * 46 + b"\x00" * (num_samples + 46)
    sf_stereo = tmp_path / "stereo24.sf2"
    sf_stereo.write_bytes(build_sf_bytes(
        version=(2, 4),
        smpl_bytes=stereo_smpl,
        sm24_bytes=stereo_sm24,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0), pack_bag(1, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True), pack_gen(53, 1, unsigned=True)],
        shdr_records=[
            pack_shdr("Stereo_L", 0, num_samples, 0, 0, 44100, 60, 0, 1, 4),
            pack_shdr("Stereo_R", num_samples + 46, num_samples * 2 + 46, 0, 0, 44100, 60, 0, 0, 2),
        ],
    ))
    out_stereo = tmp_path / "out_stereo24"
    SoundFontDecompiler(sf_stereo, out_stereo).decompile()
    flac_path = out_stereo / "samples" / "Stereo.flac"
    assert sf.info(flac_path).subtype == "PCM_24"
    data, _ = sf.read(flac_path, dtype="int32")
    assert np.all(((data[:, 0] >> 8) & 0xFF) == 0x37)
    assert np.all(((data[:, 1] >> 8) & 0xFF) == 0x00)


def test_parser_validates_riff_chunk_sizes(tmp_path):
    """Parser skips invalid LIST chunks, clamps oversized RIFF size, and ignores trailing data."""
    from tests.sf_builder import build_minimal_sf2

    base_bytes = build_minimal_sf2(tmp_path / "base.sf2").read_bytes()
    inner_chunks = base_bytes[12:]

    # Invalid LIST chunk with size 2 before valid chunks is skipped cleanly
    bad_list = b"LIST" + struct.pack("<I", 2) + b"\x00\x00"
    body = b"sfbk" + bad_list + inner_chunks
    with_bad_list = tmp_path / "bad_list.sf2"
    with_bad_list.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    p1 = SoundFontParser(with_bad_list)
    p1.parse()
    assert len(p1.get_sample_headers()) == 1

    # RIFF header declaring extra bytes beyond EOF clamps cleanly
    over_size = tmp_path / "oversized_riff.sf2"
    over_size.write_bytes(b"RIFF" + struct.pack("<I", len(base_bytes) + 10) + base_bytes[8:])
    p2 = SoundFontParser(over_size)
    p2.parse()
    assert len(p2.get_sample_headers()) == 1

    # Trailing garbage beyond declared RIFF size is ignored
    trailing = tmp_path / "trailing.sf2"
    trailing.write_bytes(base_bytes + b"JUNK\xff\xff\xff\xff")
    p3 = SoundFontParser(trailing)
    p3.parse()
    assert len(p3.get_sample_headers()) == 1


def test_parser_reads_unpadded_odd_sf3(tmp_path):
    """Parser recovers leniently when RIFF pad bytes are missing after odd-sized chunks."""
    from tests.sf_builder import build_sf_bytes, pack_bag, pack_gen, pack_inst, pack_phdr, pack_shdr

    ogg_bytes = b""
    for n in range(400, 700):
        candidate = make_ogg_bytes(tmp_path, f"odd_{n}.ogg", num_samples=n)
        if len(candidate) % 2 == 1:
            ogg_bytes = candidate
            break
    assert len(ogg_bytes) % 2 == 1

    raw_smpl = b"smpl" + struct.pack("<I", len(ogg_bytes)) + ogg_bytes
    raw_sdta = b"LIST" + struct.pack("<I", 4 + len(raw_smpl)) + b"sdta" + raw_smpl

    sf3_path = tmp_path / "unpadded_odd.sf3"
    sf3_path.write_bytes(build_sf_bytes(
        version=(3, 1),
        raw_sdta_chunk=raw_sdta,
        phdr_records=[pack_phdr("P", 0, 0, 0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("I", 0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[pack_gen(53, 0, unsigned=True)],
        shdr_records=[pack_shdr("OddOgg", 0, len(ogg_bytes), 0, 0, 44100, 60, 0, 0, 0x0011)],
    ))

    out_dir = tmp_path / "out_unpadded"
    SoundFontDecompiler(sf3_path, out_dir).decompile()
    assert (out_dir / "samples" / "OddOgg.ogg").read_bytes() == ogg_bytes
