# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
Command-line interface for sfutils.

Provides subcommands:
- compile: build a SoundFont from an expanded folder
- decompile: expand a SoundFont into a folder

This module exposes small entry functions that can be used as console_scripts
entry points (they must be callables taking no arguments).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import logging
import sys
import threading
from pathlib import Path

from .compiler import SoundFontCompiler
from .decompiler import SoundFontDecompiler

logger = logging.getLogger(__name__)


class _ConsoleOutput:
    """Coordinates console logging and inline TTY progress updates."""

    def __init__(self, stdout=None, stderr=None, quiet: bool = False):
        self._stdout = stdout if stdout is not None else sys.stdout
        self._stderr = stderr if stderr is not None else sys.stderr
        self._quiet = quiet
        self._lock = threading.Lock()
        self._active_progress = ""

    def _is_tty(self) -> bool:
        isatty = getattr(self._stdout, "isatty", None)
        if callable(isatty):
            return bool(isatty())
        return False

    def write_log(self, level: int, message: str) -> None:
        with self._lock:
            # Clear the active progress line before emitting a log line
            if self._active_progress:
                self._stdout.write("\r\x1b[K")
                self._stdout.flush()

            # Route warnings and errors to stderr and normal info to stdout
            if level >= logging.ERROR:
                self._stderr.write(f"Error: {message}\n")
                self._stderr.flush()
            elif level >= logging.WARNING:
                self._stderr.write(f"Warning: {message}\n")
                self._stderr.flush()
            else:
                self._stdout.write(f"{message}\n")
                self._stdout.flush()

            # Redraw the active progress line below the log output
            if self._active_progress:
                self._stdout.write(self._active_progress)
                self._stdout.flush()

    def update_progress(self, label: str, current: int, total: int) -> None:
        # Skip inline progress when quiet mode is enabled or output is not a terminal
        if self._quiet or total <= 0 or not self._is_tty():
            return

        with self._lock:
            # Remove the temporary progress line once the step completes
            if current >= total:
                if self._active_progress:
                    self._stdout.write("\r\x1b[K")
                    self._stdout.flush()
                    self._active_progress = ""
                return

            # Overwrite the current terminal line with updated progress
            percent = (current / total) * 100
            line = f"\r\x1b[K{label}: {current}/{total} ({percent:.1f}%)"
            self._stdout.write(line)
            self._active_progress = line
            self._stdout.flush()

    def clear_progress(self) -> None:
        with self._lock:
            if self._active_progress:
                self._stdout.write("\r\x1b[K")
                self._stdout.flush()
                self._active_progress = ""

    def write_error(self, exc: Exception) -> None:
        # Clear any partial progress line before reporting the fatal error
        self.clear_progress()
        with self._lock:
            self._stderr.write(f"Error: {exc}\n")
            for note in getattr(exc, "__notes__", ()):
                self._stderr.write(f"  {note}\n")
            self._stderr.flush()


class _ConsoleLogHandler(logging.Handler):
    """Logging handler that forwards records to _ConsoleOutput."""

    def __init__(self, console: _ConsoleOutput):
        super().__init__()
        self._console = console

    def emit(self, record: logging.LogRecord) -> None:
        self._console.write_log(record.levelno, self.format(record))


@contextmanager
def _configure_cli_logging(console: _ConsoleOutput, quiet: bool):
    """Temporarily attaches the CLI handler to the sfutils package logger."""
    pkg_logger = logging.getLogger("sfutils")
    # Save existing logger configuration to restore on exit
    prev_handlers = list(pkg_logger.handlers)
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate

    # Route package logs exclusively through the CLI console handler
    handler = _ConsoleLogHandler(console)
    pkg_logger.handlers = [handler]
    pkg_logger.setLevel(logging.WARNING if quiet else logging.INFO)
    pkg_logger.propagate = False
    try:
        yield
    finally:
        # Restore previous logger state so repeated invocations do not leak handlers
        pkg_logger.handlers = prev_handlers
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate


def _confirm_overwrite(target: Path, action_label: str) -> bool:
    """Prompts for overwrite confirmation; returns False if cancelled or stdin is non-interactive."""
    try:
        response = input(f"Warning: \"{target}\" already exists. Overwrite? (y/n): ")
    except EOFError:
        print(
            f"{action_label} cancelled (non-interactive stdin; use --force to overwrite).",
            file=sys.stderr,
        )
        return False
    if response.lower() != "y":
        print(f"{action_label} cancelled.")
        return False
    return True


def _build_root_parser():
    parser = argparse.ArgumentParser(prog="sfutils", description="sfutils command-line tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser("compile", help="Compile a directory into a SoundFont file")
    compile_parser.add_argument("input_directory", help="Input directory with info.json, samples/, instruments/, presets/")
    compile_parser.add_argument("output_file", nargs="?", help="Output SoundFont file path (default: <input_dir_name>.sf2 or .sf3 based on info.json)")
    compile_parser.add_argument("-f", "--force", action="store_true", help="Force overwrite without confirmation")
    compile_parser.add_argument("--quiet", action="store_true", help="Suppress informational and progress output")
    compile_parser.add_argument("-q", "--quality", type=float, metavar="QUALITY", help="Ogg Vorbis quality for SF3 (0.0-1.0, default: 0.8)")
    compile_parser.add_argument("-g", "--gain", type=float, metavar="DB", help="Gain in dB to apply to samples for SF3 (e.g., -1 for 1dB reduction, default: 0.0)")

    decompile_parser = subparsers.add_parser("decompile", help="Decompile a SoundFont file into a directory")
    decompile_parser.add_argument("input_file", help="Input SoundFont file path")
    decompile_parser.add_argument("output_directory", nargs="?", help="Output directory to create (default: same name as input file)")
    decompile_parser.add_argument("-f", "--force", action="store_true", help="Force overwrite without confirmation")
    decompile_parser.add_argument("--quiet", action="store_true", help="Suppress informational and progress output")
    decompile_parser.add_argument("-s", "--split-stereo", action="store_true", help="Output stereo samples as separate left and right channel files for SF2. SF3 always splits them.")

    return parser


def main(argv=None):
    """
    Generic entry point for `python -m sfutils` or package-level CLI.

    Returns exit code (0 on success).
    """
    argv = list(argv) if argv is not None else None
    parser = _build_root_parser()
    args = parser.parse_args(argv)

    quiet = getattr(args, "quiet", False)
    console = _ConsoleOutput(quiet=quiet)

    with _configure_cli_logging(console, quiet=quiet):
        try:
            if args.command == "compile":
                input_dir = Path(args.input_directory)

                # Determine output file if not specified
                if args.output_file:
                    output_sf = Path(args.output_file)
                else:
                    # Read info.json to determine format
                    info_path = input_dir / "info.json"
                    if not info_path.exists():
                        raise FileNotFoundError(f"info.json not found in {input_dir}")

                    with open(info_path, "r", encoding="utf-8") as f:
                        info = json.load(f)

                    # Determine extension based on version
                    version = info.get("version", "2.01")
                    major_version = int(version.split(".")[0])
                    ext = ".sf3" if major_version >= 3 else ".sf2"

                    if input_dir.name not in ("", ".."):
                        output_sf = input_dir.parent / f"{input_dir.name}{ext}"
                    else:
                        resolved = input_dir.resolve()
                        output_sf = resolved.parent / f"{resolved.name}{ext}"

                # Warn if output file exists (unless --force is used)
                if output_sf.exists() and not args.force:
                    if not _confirm_overwrite(output_sf, "Compilation"):
                        return 0

                # Validate quality parameter if provided
                quality = args.quality
                if quality is not None:
                    if not 0.0 <= quality <= 1.0:
                        raise ValueError(f"Quality must be between 0.0 and 1.0, got {quality}")
                    # Check if output is SF3
                    if output_sf.suffix.lower() != ".sf3":
                        logger.warning("--quality option only affects SF3 files. This will be ignored for SF2.")

                # Validate gain parameter if provided
                gain = args.gain
                if gain is not None:
                    # Check if output is SF3
                    if output_sf.suffix.lower() != ".sf3":
                        logger.warning("--gain option only affects SF3 files. This will be ignored for SF2.")

                compiler = SoundFontCompiler(
                    input_dir,
                    str(output_sf),
                    quality=quality,
                    gain=gain,
                    progress_callback=console.update_progress,
                )
                compiler.compile()

            elif args.command == "decompile":
                input_sf = Path(args.input_file)

                # Determine output directory if not specified
                if args.output_directory:
                    output_dir = Path(args.output_directory)
                else:
                    # Use the stem of the input file
                    output_dir = input_sf.with_suffix("")

                # Warn if output directory exists (unless --force is used)
                if output_dir.exists() and not args.force:
                    if not _confirm_overwrite(output_dir, "Decompilation"):
                        return 0

                decompiler = SoundFontDecompiler(
                    input_sf,
                    output_dir,
                    split_stereo=args.split_stereo,
                    progress_callback=console.update_progress,
                )
                decompiler.decompile()

            else:
                parser.print_help()
                return 2
        except Exception as e:
            console.write_error(e)
            return 1
        finally:
            console.clear_progress()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
