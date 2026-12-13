"""
Unit tests for CLI output path handling.
"""

from sfutils import SoundFontDecompiler
from sfutils.cli import main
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
