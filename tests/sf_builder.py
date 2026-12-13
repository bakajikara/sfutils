# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
Helper utilities to build minimal synthetic SF2/SF3 binary files for unit tests.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import soundfile as sf

from sfutils.riff import make_chunk, make_list_chunk, make_zstr


def make_sine_pcm16(num_samples: int = 100, freq: float = 440.0, sample_rate: int = 44100) -> np.ndarray:
    """Generates a deterministic 16-bit PCM sine wave."""
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    wave = np.sin(2.0 * np.pi * freq * t)
    return (wave * 16000.0).astype(np.int16)


def make_ogg_bytes(tmp_path: Path, name: str = "sample.ogg", num_samples: int = 512,
                   freq: float = 440.0, sample_rate: int = 44100, channels: int = 1) -> bytes:
    """Generates a valid Ogg Vorbis byte stream using soundfile."""
    path = tmp_path / name
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    mono = (np.sin(2.0 * np.pi * freq * t) * 0.5).astype(np.float32)
    if channels == 2:
        right = (np.cos(2.0 * np.pi * freq * t) * 0.5).astype(np.float32)
        data = np.column_stack((mono, right))
    else:
        data = mono
    sf.write(path, data, sample_rate, format="OGG", subtype="VORBIS")
    return path.read_bytes()


def pack_name20(name: str | bytes) -> bytes:
    """Packs a 20-byte fixed-width SoundFont name field."""
    raw = name if isinstance(name, bytes) else name.encode("utf-8")
    return raw[:20].ljust(20, b"\x00")


def pack_shdr(
    name: str | bytes,
    start: int,
    end: int,
    start_loop: int = 0,
    end_loop: int = 0,
    sample_rate: int = 44100,
    original_key: int = 60,
    correction: int = 0,
    sample_link: int = 0,
    sample_type: int = 1,
) -> bytes:
    """Packs a single 46-byte sfSample record."""
    return struct.pack(
        "<20sIIIIIBbHH",
        pack_name20(name),
        start,
        end,
        start_loop,
        end_loop,
        sample_rate,
        original_key,
        correction,
        sample_link,
        sample_type,
    )


def pack_phdr(
    name: str | bytes,
    preset: int = 0,
    bank: int = 0,
    bag_ndx: int = 0,
    library: int = 0,
    genre: int = 0,
    morphology: int = 0,
) -> bytes:
    """Packs a single 38-byte sfPresetHeader record."""
    return struct.pack(
        "<20sHHHIII",
        pack_name20(name),
        preset,
        bank,
        bag_ndx,
        library,
        genre,
        morphology,
    )


def pack_inst(name: str | bytes, bag_ndx: int = 0) -> bytes:
    """Packs a single 22-byte sfInst record."""
    return struct.pack("<20sH", pack_name20(name), bag_ndx)


def pack_bag(gen_ndx: int, mod_ndx: int = 0) -> bytes:
    """Packs a single 4-byte sfPresetBag / sfInstBag record."""
    return struct.pack("<HH", gen_ndx, mod_ndx)


def pack_gen(oper: int, amount: int, unsigned: bool = False) -> bytes:
    """Packs a single 4-byte sfGenList record."""
    fmt = "<HH" if unsigned else "<Hh"
    return struct.pack(fmt, oper, amount)


def pack_mod(
    src_oper: int = 0,
    dest_oper: int = 0,
    amount: int = 0,
    amt_src_oper: int = 0,
    trans_oper: int = 0,
) -> bytes:
    """Packs a single 10-byte sfModList record."""
    return struct.pack("<HHhHH", src_oper, dest_oper, amount, amt_src_oper, trans_oper)


def build_sf_bytes(
    *,
    version: tuple[int, int] = (2, 4),
    bank_name: str = "Test Bank",
    sound_engine: str = "EMU8000",
    extra_info_chunks: list[tuple[bytes, bytes]] | None = None,
    smpl_bytes: bytes = b"",
    sm24_bytes: bytes | None = None,
    phdr_records: list[bytes] | None = None,
    pbag_records: list[bytes] | None = None,
    pmod_records: list[bytes] | None = None,
    pgen_records: list[bytes] | None = None,
    inst_records: list[bytes] | None = None,
    ibag_records: list[bytes] | None = None,
    imod_records: list[bytes] | None = None,
    igen_records: list[bytes] | None = None,
    shdr_records: list[bytes] | None = None,
    raw_sdta_chunk: bytes | None = None,
    include_terminators: bool = True,
    eop_name: bytes = b"EOP",
    eoi_name: bytes = b"EOI",
    eos_name: bytes = b"EOS",
) -> bytes:
    """
    Constructs a complete SoundFont RIFF binary for tests.
    """
    # INFO-list
    info_data = b""
    info_data += make_chunk(b"ifil", struct.pack("<HH", version[0], version[1]))
    info_data += make_chunk(b"isng", make_zstr(sound_engine))
    info_data += make_chunk(b"INAM", make_zstr(bank_name))
    if extra_info_chunks:
        for cid, cdata in extra_info_chunks:
            info_data += make_chunk(cid, cdata)
    info_chunk = make_list_chunk(b"INFO", info_data)

    # sdta-list
    if raw_sdta_chunk is not None:
        sdta_chunk = raw_sdta_chunk
    else:
        sdta_data = make_chunk(b"smpl", smpl_bytes)
        if sm24_bytes is not None:
            sdta_data += make_chunk(b"sm24", sm24_bytes)
        sdta_chunk = make_list_chunk(b"sdta", sdta_data)

    # pdta-list
    phdr = list(phdr_records or [])
    pbag = list(pbag_records or [])
    pmod = list(pmod_records or [])
    pgen = list(pgen_records or [])
    inst = list(inst_records or [])
    ibag = list(ibag_records or [])
    imod = list(imod_records or [])
    igen = list(igen_records or [])
    shdr = list(shdr_records or [])

    if include_terminators:
        phdr.append(pack_phdr(eop_name, 0, 0, len(pbag)))
        pbag.append(pack_bag(len(pgen), len(pmod)))
        pmod.append(pack_mod())
        pgen.append(pack_gen(0, 0))
        inst.append(pack_inst(eoi_name, len(ibag)))
        ibag.append(pack_bag(len(igen), len(imod)))
        imod.append(pack_mod())
        igen.append(pack_gen(0, 0))
        shdr.append(pack_shdr(eos_name, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    pdta_data = b""
    pdta_data += make_chunk(b"phdr", b"".join(phdr))
    pdta_data += make_chunk(b"pbag", b"".join(pbag))
    pdta_data += make_chunk(b"pmod", b"".join(pmod))
    pdta_data += make_chunk(b"pgen", b"".join(pgen))
    pdta_data += make_chunk(b"inst", b"".join(inst))
    pdta_data += make_chunk(b"ibag", b"".join(ibag))
    pdta_data += make_chunk(b"imod", b"".join(imod))
    pdta_data += make_chunk(b"igen", b"".join(igen))
    pdta_data += make_chunk(b"shdr", b"".join(shdr))
    pdta_chunk = make_list_chunk(b"pdta", pdta_data)

    body = b"sfbk" + info_chunk + sdta_chunk + pdta_chunk
    return b"RIFF" + struct.pack("<I", len(body)) + body


def build_minimal_sf2(path: Path, sample_name: str = "SineA4", num_samples: int = 100) -> Path:
    """Writes a minimal valid mono SF2 file with 1 sample, 1 instrument, 1 preset."""
    pcm = make_sine_pcm16(num_samples)
    smpl_bytes = pcm.tobytes() + b"\x00" * (46 * 2)
    sf_bytes = build_sf_bytes(
        smpl_bytes=smpl_bytes,
        phdr_records=[pack_phdr("TestPreset", preset=0, bank=0, bag_ndx=0)],
        pbag_records=[pack_bag(0, 0)],
        pgen_records=[pack_gen(41, 0, unsigned=True)],
        inst_records=[pack_inst("TestInst", bag_ndx=0)],
        ibag_records=[pack_bag(0, 0)],
        igen_records=[
            pack_gen(43, 0 | (127 << 8), unsigned=True),
            pack_gen(53, 0, unsigned=True),
        ],
        shdr_records=[
            pack_shdr(sample_name, 0, num_samples, 10, num_samples - 10, 44100, 69, 0, 0, 1)
        ],
    )
    path.write_bytes(sf_bytes)
    return path


def write_sf_project(
    project_dir: Path,
    *,
    version: str = "2.04",
    bank_name: str = "TestBank",
    sample_name: str = "Sample1",
    sample_type: str = "mono",
    audio_ext: str = ".flac",
    audio_bytes: bytes | None = None,
    start_loop: int = 0,
    end_loop: int = 0,
    original_key: int = 60,
    correction: int = 0,
) -> Path:
    """Creates a minimal single-sample SoundFont project directory."""
    (project_dir / "samples").mkdir(parents=True, exist_ok=True)
    (project_dir / "instruments").mkdir(exist_ok=True)
    (project_dir / "presets").mkdir(exist_ok=True)

    (project_dir / "info.json").write_text(
        json.dumps({"version": version, "bank_name": bank_name}),
        encoding="utf-8",
    )
    if audio_bytes is not None:
        (project_dir / "samples" / f"{sample_name}{audio_ext}").write_bytes(audio_bytes)
    (project_dir / "samples" / f"{sample_name}.json").write_text(
        json.dumps({
            "sample_name": sample_name,
            "sample_type": sample_type,
            "start_loop": start_loop,
            "end_loop": end_loop,
            "original_key": original_key,
            "correction": correction,
        }),
        encoding="utf-8",
    )

    if sample_type == "stereo":
        zones = [
            {"generators": {"sample": sample_name, "sample_channel": "left"}},
            {"generators": {"sample": sample_name, "sample_channel": "right"}},
        ]
    else:
        zones = [{"generators": {"sample": sample_name}}]
    (project_dir / "instruments" / "Inst1.json").write_text(
        json.dumps({"name": "Inst1", "zones": zones}),
        encoding="utf-8",
    )
    (project_dir / "presets" / "000-000_Preset1.json").write_text(
        json.dumps({"name": "Preset1", "bank": 0, "preset_number": 0, "zones": [{"generators": {"instrument": "Inst1"}}]}),
        encoding="utf-8",
    )
    return project_dir

