"""
Unit tests for CLI output path handling, output formatting, and file validation.
"""

import io
import logging

import numpy as np
import pytest
import soundfile as sf

from sfutils import SoundFontCompiler, SoundFontDecompiler
from sfutils.cli import _ConsoleOutput, main
from tests.sf_builder import build_minimal_sf2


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


def test_cli_output_routing_quiet_and_single_error(tmp_path, capsys):
    """CLI routes INFO to stdout, WARNING/ERROR to stderr, supports --quiet, and prints errors once."""
    sf2_in = build_minimal_sf2(tmp_path / "base.sf2")
    work_dir = tmp_path / "work"

    assert main(["decompile", str(sf2_in), str(work_dir), "--force"]) == 0
    captured = capsys.readouterr()
    assert "Decompilation complete!" in captured.out
    assert "\r" not in captured.out
    assert captured.err == ""

    out_sf2 = tmp_path / "out.sf2"
    assert main(["compile", str(work_dir), str(out_sf2), "--quality", "0.5", "--quiet", "--force"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Warning: --quality option only affects SF3 files." in captured.err

    stereo_data = np.zeros((100, 2), dtype=np.int16)
    sf.write(work_dir / "samples" / "SineA4.flac", stereo_data, 44100, subtype="PCM_16")
    assert main(["compile", str(work_dir), str(out_sf2), "--force"]) == 1
    captured = capsys.readouterr()
    assert "ERROR" not in captured.out
    assert captured.err.count("Error:") == 1
    assert "Expected mono audio" in captured.err


def test_console_output_tty_progress_interleaved_warning():
    """TTY progress clears before interleaved warning output and restores until completion."""
    class _TtyStringIO(io.StringIO):
        def isatty(self):
            return True

    out_buf = _TtyStringIO()
    err_buf = io.StringIO()
    console = _ConsoleOutput(stdout=out_buf, stderr=err_buf, quiet=False)

    console.update_progress("Processing samples", 1, 2)
    console.write_log(logging.WARNING, "Sample warning")
    console.update_progress("Processing samples", 2, 2)

    assert err_buf.getvalue() == "Warning: Sample warning\n"
    out_text = out_buf.getvalue()
    assert "\r\x1b[KProcessing samples: 1/2 (50.0%)\r\x1b[K\r\x1b[KProcessing samples: 1/2 (50.0%)" in out_text
    assert out_text.endswith("\r\x1b[K")
    assert "100.0%" not in out_text


def test_decompiler_single_parse_and_library_logging(tmp_path, capsys, caplog):
    """Library decompilation parses once, emits no console output, and logs missing ifil once."""
    sf2_path = build_minimal_sf2(tmp_path / "no_ifil.sf2")
    raw = sf2_path.read_bytes().replace(b"ifil", b"xxxx", 1)
    sf2_path.write_bytes(raw)

    with caplog.at_level(logging.WARNING, logger="sfutils"):
        SoundFontDecompiler(sf2_path, tmp_path / "out").decompile()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    ifil_warnings = [r for r in caplog.records if "ifil" in r.getMessage()]
    assert len(ifil_warnings) == 1

