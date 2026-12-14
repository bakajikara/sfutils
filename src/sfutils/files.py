# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
Shared filesystem scanning helpers for SoundFont project directories.
"""

from pathlib import Path

from .constants import RECOGNIZED_EXTENSIONS

PROJECT_SUBDIRS = ("samples", "instruments", "presets")


def scan_project_files(project_dir: Path, dir_label: str) -> dict[str, list[Path]]:
    """
    Scans samples/, instruments/, and presets/ under project_dir for recognized files.
    Raises ValueError if duplicate filenames exist within the same top-level subdirectory.
    """
    files_by_subdir: dict[str, list[Path]] = {}
    all_duplicates = []

    for subdir_name in PROJECT_SUBDIRS:
        subdir = project_dir / subdir_name
        subdir_files = []
        files_by_subdir[subdir_name] = subdir_files

        if not subdir.exists() or not subdir.is_dir():
            continue

        # For samples, check both JSON and audio files
        allowed_exts = RECOGNIZED_EXTENSIONS if subdir_name == "samples" else {".json"}
        seen_files: dict[str, Path] = {}

        # Walk files in sorted order and record any duplicate filenames
        for file_path in sorted(subdir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in allowed_exts:
                continue

            if file_path.name in seen_files:
                all_duplicates.append((
                    subdir_name,
                    file_path.name,
                    seen_files[file_path.name],
                    file_path,
                ))
            else:
                seen_files[file_path.name] = file_path

            subdir_files.append(file_path)

    # If duplicates were found, report all of them at once
    if all_duplicates:
        lines = [f"Duplicate filenames found in the {dir_label} directory:\n"]
        for subdir_name, filename, path1, path2 in all_duplicates:
            lines.append(f"Duplicate in {subdir_name}/: \"{filename}\"")
            lines.append(f"  1. {path1.relative_to(project_dir)}")
            lines.append(f"  2. {path2.relative_to(project_dir)}\n")
        lines.append("Please reorganize your files to avoid duplicate names within the same subdirectory.")
        raise ValueError("\n".join(lines))

    return files_by_subdir
