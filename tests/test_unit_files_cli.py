"""
Unit tests for CLI output path handling and file validation.
"""

import numpy as np
import pytest
import soundfile as sf

from sfutils import SoundFontCompiler, SoundFontDecompiler, SoundFontParser
from sfutils.cli import main
from tests.sf_builder import build_minimal_sf2, write_sf_project


def test_cli_compile_default_output_path_with_dotted_directory(tmp_path, monkeypatch):
    """CLI compile without output_file preserves dots and resolves relative directory names."""
    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    dotted_dir = tmp_path / "MyFont_v1.2"
    SoundFontDecompiler(sf2_in, dotted_dir).decompile()

    assert main(["compile", str(dotted_dir), "--force"]) == 0
    assert (tmp_path / "MyFont_v1.2.sf2").exists()
    assert not (tmp_path / "MyFont_v1.sf2").exists()

    (tmp_path / "MyFont_v1.2.sf2").unlink()
    monkeypatch.chdir(dotted_dir / "samples")
    assert main(["compile", "..", "--force"]) == 0
    assert (tmp_path / "MyFont_v1.2.sf2").exists()


def test_unrecognized_duplicate_files_preserved_on_decompile(tmp_path):
    """Unrecognized files in multiple subdirectories do not cause duplicate errors."""
    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    work_dir = tmp_path / "work"
    (work_dir / "samples" / "a").mkdir(parents=True)
    (work_dir / "samples" / "b").mkdir(parents=True)
    (work_dir / "samples" / "a" / "README.md").write_text("note a", encoding="utf-8")
    (work_dir / "samples" / "b" / "README.md").write_text("note b", encoding="utf-8")

    SoundFontDecompiler(sf2_in, work_dir).decompile()
    assert (work_dir / "samples" / "a" / "README.md").read_text(encoding="utf-8") == "note a"
    assert (work_dir / "samples" / "b" / "README.md").read_text(encoding="utf-8") == "note b"


def test_mono_json_with_stereo_audio_raises_error(tmp_path):
    """Providing a 2-channel audio file for a mono sample raises ValueError."""
    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    work_dir = tmp_path / "work"
    SoundFontDecompiler(sf2_in, work_dir).decompile()

    stereo_data = np.zeros((100, 2), dtype=np.int16)
    sf.write(work_dir / "samples" / "SineA4.flac", stereo_data, 44100, subtype="PCM_16")

    with pytest.raises(ValueError, match="Expected mono audio"):
        SoundFontCompiler(work_dir, str(tmp_path / "out.sf2")).compile()


def test_separated_json_and_audio_subdirectories_compile(tmp_path):
    """Compiler resolves JSON and audio files in separate subdirectories under samples/."""
    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    work_dir = tmp_path / "work"
    SoundFontDecompiler(sf2_in, work_dir).decompile()

    json_dir = work_dir / "samples" / "meta"
    audio_dir = work_dir / "samples" / "audio"
    json_dir.mkdir()
    audio_dir.mkdir()
    (work_dir / "samples" / "SineA4.json").rename(json_dir / "SineA4.json")
    (work_dir / "samples" / "SineA4.flac").rename(audio_dir / "SineA4.flac")

    rebuilt = tmp_path / "rebuilt.sf2"
    SoundFontCompiler(work_dir, str(rebuilt)).compile()
    parser = SoundFontParser(rebuilt)
    parser.parse()
    assert len(parser.get_sample_headers()) == 1


def test_long_stereo_sample_name_preserves_lr_suffix(tmp_path):
    """Long stereo sample names truncate the base name while preserving _L/_R."""
    base_name = "GrandPiano_Forte_C4"
    src_dir = write_sf_project(
        tmp_path / "long_stereo",
        bank_name="LongName",
        sample_name=base_name,
        sample_type="stereo",
    )
    sf.write(src_dir / "samples" / f"{base_name}.flac", np.zeros((100, 2), dtype=np.int16), 44100, subtype="PCM_16")

    out_sf2 = tmp_path / "long.sf2"
    SoundFontCompiler(src_dir, str(out_sf2)).compile()

    parser = SoundFontParser(out_sf2)
    parser.parse()
    names = [s["name"] for s in parser.get_sample_headers()]
    assert names == ["GrandPiano_Forte_C_L", "GrandPiano_Forte_C_R"]
    assert all(len(n) <= 20 for n in names)
