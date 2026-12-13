# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
SoundFont Decompiler - Decompiles a SoundFont file into a directory structure.

This tool expands a SoundFont file into the following structure:
- info.json: Metadata
- samples/: FLAC files (waveform data)
- instruments/: Instrument definitions (JSON)
- presets/: Preset definitions (JSON)
"""

import os
import sys
import json
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from abc import ABC, abstractmethod

import numpy as np
import soundfile as sf

from .parser import SoundFontParser
from .constants import GENERATOR_NAMES, RECOGNIZED_EXTENSIONS, SF_SAMPLETYPE_ROM, SF_SAMPLETYPE_VORBIS


_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def sanitize_filename(name, default="unnamed"):
    """
    Replaces characters that are invalid in filenames with underscores,
    strips trailing dots/whitespace, and avoids Windows reserved device names.

    Args:
        name: The original filename.
        default: Fallback name if the sanitized result is empty.

    Returns:
        The sanitized filename.
    """
    invalid_chars = "<>:\"/\\|?*"
    sanitized = "".join(
        char if ord(char) >= 32 and char not in invalid_chars else "_"
        for char in name
    ).strip().rstrip(".")

    if not sanitized:
        return default

    # Avoid Windows reserved device names
    stem = sanitized.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        sanitized = f"{sanitized}_"

    return sanitized


class SoundFontDecompiler(ABC):
    """
    Decompiles a SoundFont file into a directory structure.
    Automatically handles SF2 (PCM) and SF3 (Ogg Vorbis) formats.
    """
    def __new__(cls, sf_path, output_dir, split_stereo=False):
        """
        Factory method to create a SoundFontDecompiler instance.
        """
        parser_for_check = SoundFontParser(sf_path)
        version = parser_for_check.get_version()

        if version.startswith("3"):
            instance = super().__new__(_SF3Decompiler)
        else:
            instance = super().__new__(_SF2Decompiler)

        return instance

    def __init__(self, sf_path, output_dir, split_stereo=False):
        """
        Initializes the SoundFont Decompiler.

        Args:
            sf_path: The path to the SoundFont file.
            output_dir: The output directory path.
        """
        self.sf_path = sf_path
        self.output_dir = Path(output_dir)
        self.parser = SoundFontParser(sf_path)
        self.sample_id_to_name = {}
        self.inst_id_to_name = {}
        self.split_stereo = split_stereo

        # Track existing files in the output directory
        self.existing_files_map = {}  # Maps basename -> full path
        self.written_files = set()  # Track files written during this run
        self._written_files_lock = threading.Lock()

    def _record_written_file(self, path):
        """
        Thread-safely records a written output path.
        """
        with self._written_files_lock:
            self.written_files.add(path)

    def decompile(self):
        """
        Decompiles the file.
        """
        print(f"Parsing file: {self.sf_path}")
        self.parser.parse()

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Decompiling to: {self.output_dir}")

        # Scan existing files in subdirectories
        self._scan_existing_files()

        # Decompile each part
        self._export_bank_info()
        self._export_samples()
        self._export_instruments()
        self._export_presets()

        # Clean up unwritten files
        self._cleanup_unwritten_files()

        print("Decompilation complete!")

    def _scan_existing_files(self):
        """
        Scans the output directory for existing files in samples/, instruments/, and presets/ subdirectories.
        Creates a mapping of (subdir_name, basename) -> full path for later lookup.
        Raises an error if duplicate filenames with the same extension are found within the same subdirectory hierarchy.
        """
        all_duplicates = []  # Collect all duplicates before raising error

        for subdir_name in ["samples", "instruments", "presets"]:
            subdir = self.output_dir / subdir_name
            if subdir.exists() and subdir.is_dir():
                allowed_exts = RECOGNIZED_EXTENSIONS if subdir_name == "samples" else {".json"}
                # Track filenames within this subdirectory to detect duplicates
                seen_files = {}  # Maps (filename) -> path for duplicate detection

                for file_path in sorted(subdir.rglob("*")):
                    if file_path.is_file() and file_path.suffix.lower() in allowed_exts:
                        # Check for duplicate full filename (same name + same extension)
                        if file_path.name in seen_files:
                            all_duplicates.append((
                                subdir_name,
                                file_path.name,
                                seen_files[file_path.name],
                                file_path
                            ))
                        else:
                            seen_files[file_path.name] = file_path

                        # Store with full filename including extension
                        key_full = (subdir_name, file_path.name)
                        self.existing_files_map[key_full] = file_path

                        # Also store with stem only (without extension) for matching
                        key_stem = (subdir_name, file_path.stem)
                        # Only store if not already present to avoid overwriting
                        if key_stem not in self.existing_files_map:
                            self.existing_files_map[key_stem] = file_path

        # If duplicates were found, report all of them at once
        if all_duplicates:
            error_msg = "Duplicate filenames found in the output directory:\n\n"
            for subdir_name, filename, path1, path2 in all_duplicates:
                error_msg += f"Duplicate in {subdir_name}/: \"{filename}\"\n"
                error_msg += f"  1. {path1.relative_to(self.output_dir)}\n"
                error_msg += f"  2. {path2.relative_to(self.output_dir)}\n\n"
            error_msg += "Please reorganize your files to avoid duplicate names within the same subdirectory."
            raise ValueError(error_msg)

    def _find_existing_file(self, subdir_name, basename, extension):
        """
        Finds an existing file in the subdirectory hierarchy.

        Args:
            subdir_name: The subdirectory name (samples, instruments, presets)
            basename: The base filename without extension
            extension: The file extension (e.g., ".flac", ".json")

        Returns:
            Path object if found, None otherwise
        """
        full_filename = f"{basename}{extension}"

        # Try exact match with extension first (subdir_name + full filename)
        key_full = (subdir_name, full_filename)
        if key_full in self.existing_files_map:
            return self.existing_files_map[key_full]

        # Try basename match (for files with same stem but different extension)
        key_stem = (subdir_name, basename)
        if key_stem in self.existing_files_map:
            existing_path = self.existing_files_map[key_stem]
            # Verify it's in the correct subdirectory
            if subdir_name in existing_path.parts:
                return existing_path

        return None

    def _get_output_path(self, subdir_name, basename, extension):
        """
        Gets the output path for a file, either overwriting an existing file or creating at default location.

        Args:
            subdir_name: The subdirectory name (samples, instruments, presets)
            basename: The base filename without extension
            extension: The file extension (e.g., ".flac", ".json")

        Returns:
            Path object for the output file
        """
        existing = self._find_existing_file(subdir_name, basename, extension)

        if existing:
            # Remove extension and re-add to ensure correct extension
            output_path = existing.parent / f"{basename}{extension}"
            return output_path
        else:
            # Create at default location
            return self.output_dir / subdir_name / f"{basename}{extension}"

    def _cleanup_unwritten_files(self):
        """
        Removes files in samples/, instruments/, and presets/ that were not written during this decompilation.
        Only removes files with extensions recognized by the compiler.
        Does not remove files outside these directories or files with other extensions (e.g., README).
        """
        removed_count = 0

        for subdir_name in ["samples", "instruments", "presets"]:
            subdir = self.output_dir / subdir_name
            if subdir.exists() and subdir.is_dir():
                allowed_exts = RECOGNIZED_EXTENSIONS if subdir_name == "samples" else {".json"}
                for file_path in list(subdir.rglob("*")):
                    if file_path.is_file() and file_path not in self.written_files:
                        # Only remove files with recognized extensions
                        if file_path.suffix.lower() in allowed_exts:
                            try:
                                file_path.unlink()
                                removed_count += 1
                                print(f"  Removed: {file_path.relative_to(self.output_dir)}")
                            except Exception as e:
                                print(f"  Warning: Could not remove {file_path}: {e}")

                # Remove empty directories
                for dir_path in sorted(subdir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                    if dir_path.is_dir() and not any(dir_path.iterdir()):
                        try:
                            dir_path.rmdir()
                        except Exception:
                            pass

        if removed_count > 0:
            print(f"  Cleaned up {removed_count} old file(s)")

    def _export_bank_info(self):
        """
        Exports info.json.
        """
        output_path = self.output_dir / "info.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.parser.info_data, f, indent=2, ensure_ascii=False)
        print(f"  Created: info.json")

    def _export_samples(self):
        """
        Exports FLAC files and metadata to the samples directory.
        """
        samples_dir = self.output_dir / "samples"
        samples_dir.mkdir(exist_ok=True)

        sample_headers = self.parser.get_sample_headers()
        smpl_data = self.parser.smpl_data
        sm24_data = self._get_valid_sm24_data(smpl_data, self.parser.sm24_data)

        # Prepare tasks for parallel processing
        tasks = self._prepare_sample_tasks(sample_headers)

        # Process tasks in parallel
        results = self._process_sample_tasks_parallel(tasks, smpl_data, sm24_data, sample_headers)

        # Update sample ID to name mappings
        for result in results:
            self.sample_id_to_name.update(result)

        print(f"  Created: {len(results)} sample files in samples/")

    def _get_valid_sm24_data(self, smpl_data, sm24_data):
        """
        Returns sm24_data if its size matches smpl_data, otherwise b"".
        """
        if not sm24_data or not smpl_data:
            return b""

        # Validate sm24 size against half of smpl size
        half_size = len(smpl_data) // 2
        even_half_size = half_size + (half_size % 2)
        if len(sm24_data) not in (half_size, even_half_size):
            print(
                f"  Warning: Ignoring sm24 chunk due to size mismatch "
                f"(sm24={len(sm24_data)}, expected={even_half_size})."
            )
            return b""

        # Warn if SoundFont version is below 2.04, but preserve 24-bit data
        version_str = self.parser.get_version()
        try:
            major, minor = map(int, version_str.split(".")[:2])
        except ValueError:
            major, minor = 2, 1
        if (major, minor) < (2, 4):
            print(
                f"  Warning: sm24 chunk found in version {version_str}; "
                "preserving 24-bit data."
            )

        return sm24_data

    @staticmethod
    def _allocate_unique_name(initial_name, used_lower, extra_suffixes=()):
        """
        Allocates a case-insensitive unique filename, ensuring neither the base
        nor any derived suffixed filenames collide with already allocated names.
        """
        def _keys(candidate):
            keys = {candidate.lower()}
            for suffix in extra_suffixes:
                keys.add(f"{candidate}{suffix}".lower())
            return keys

        candidate = initial_name
        keys = _keys(candidate)
        if not (keys & used_lower):
            used_lower.update(keys)
            return candidate, None

        count = 1
        while True:
            candidate = f"{initial_name}_{count}"
            keys = _keys(candidate)
            if not (keys & used_lower):
                used_lower.update(keys)
                return candidate, initial_name
            count += 1

    def _will_split_stereo(self, left_h, right_h):
        """
        Returns True if the given stereo pair will be exported as separate _L/_R files.
        """
        return True

    def _prepare_sample_tasks(self, sample_headers):
        """
        Prepares tasks for parallel sample processing.
        Detects stereo pairs and generates unique filenames.
        """
        tasks = []
        processed = set()
        used_names_lower = set()

        for idx, header in enumerate(sample_headers):
            if idx in processed:
                continue

            # sample_type: 1=mono, 2=right, 4=left, 8=linked, 0x8000+N=ROM
            is_rom = bool(header["sample_type"] & SF_SAMPLETYPE_ROM)
            is_stereo = (header["sample_type"] & 6) and not is_rom
            is_pair_valid = False

            if is_stereo:
                linked_idx = header["sample_link"]
                if linked_idx < len(sample_headers) and linked_idx not in processed:
                    linked_header = sample_headers[linked_idx]

                    is_mutual_link = (linked_header["sample_link"] == idx)
                    is_correct_types = ((header["sample_type"] & 6) + (linked_header["sample_type"] & 6) == 6)
                    is_same_rom = not (linked_header["sample_type"] & SF_SAMPLETYPE_ROM)

                    if is_mutual_link and is_correct_types and is_same_rom:
                        is_pair_valid = True

            if is_pair_valid:
                # Prepare combined stereo task
                linked_idx = header["sample_link"]
                linked_header = sample_headers[linked_idx]
                left_h, right_h = (header, linked_header) if header["sample_type"] & 4 else (linked_header, header)

                # Determine basename
                common_name = self._extract_common_name(left_h["name"], right_h["name"]) or f"sample_{idx}_{linked_idx}"
                initial_basename = sanitize_filename(common_name)

                # Reserve _L/_R suffixed names as well when stereo will be split
                extra_suffixes = ("_L", "_R") if self._will_split_stereo(left_h, right_h) else ()
                final_basename, original_name = self._allocate_unique_name(
                    initial_basename, used_names_lower, extra_suffixes=extra_suffixes
                )

                tasks.append({
                    "type": "combined_stereo",
                    "idx": idx,
                    "header": header,
                    "linked_idx": linked_idx,
                    "linked_header": linked_header,
                    "basename": final_basename,
                    "original_name": original_name
                })
                processed.add(idx)
                processed.add(linked_idx)
            else:
                if is_stereo:
                    print(f"    WARNING: Invalid or broken stereo pair found for sample \"{header["name"]}\". Treating as a single channel.")

                # Prepare mono task
                initial_basename = sanitize_filename(header["name"])

                # Make basename unique
                final_basename, original_name = self._allocate_unique_name(
                    initial_basename, used_names_lower
                )

                tasks.append({
                    "type": "single_channel",
                    "idx": idx,
                    "header": header,
                    "basename": final_basename,
                    "original_name": original_name,
                    "is_broken_pair": bool(is_stereo)
                })
                processed.add(idx)

        return tasks

    def _process_sample_tasks_parallel(self, tasks, smpl_data, sm24_data, sample_headers):
        """
        Processes sample tasks in parallel with progress display.
        """
        total_tasks = len(tasks)
        print(f"  Processing {total_tasks} samples...")

        # Show warnings for duplicates
        for task in tasks:
            if task.get("original_name"):
                print(f"    WARNING: Duplicate sample name found. Original: \"{task["original_name"]}\"")
                print(f"      -> Renaming to: \"{task["basename"]}\"")

        results = []
        with ThreadPoolExecutor() as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(
                    self._process_sample_task,
                    task,
                    smpl_data,
                    sm24_data,
                    sample_headers
                ): task for task in tasks
            }

            # Process completed tasks with progress
            for completed, future in enumerate(as_completed(future_to_task), 1):
                try:
                    result = future.result()
                    if result:
                        results.append(result)

                        # Show progress inline
                        progress = (completed / total_tasks) * 100
                        print(f"    Progress: {completed}/{total_tasks} ({progress:.1f}%)", end="\r")
                except Exception as e:
                    task = future_to_task[future]
                    print(f"\n  ERROR processing sample {task.get("idx", "unknown")}: {e}")
                    raise

            # Print newline after progress is complete
            print()

        return results

    def _process_sample_task(self, task, smpl_data, sm24_data, sample_headers):
        """
        Processes a sample task (single or combined).
        Returns a mapping of sample IDs to basenames.
        """

        if task["type"] == "single_channel":
            return self._process_single_channel_task(task, smpl_data, sm24_data)
        elif task["type"] == "combined_stereo":
            return self._process_combined_stereo_task(task, smpl_data, sm24_data)

    def _process_single_channel_task(self, task, smpl_data, sm24_data):
        """
        Processes a single channel sample task.
        """
        return self._write_single_channel_sample(task["idx"], task["header"], task["basename"], smpl_data, sm24_data, task["is_broken_pair"])

    @abstractmethod
    def _process_combined_stereo_task(self, task, smpl_data, sm24_data):
        """
        Processes a combined stereo sample task.
        """
        pass

    def _get_left_right_pair(self, task):
        """
        Returns the left and right headers and indices for a stereo pair task.

        Returns:
            tuple: (left_header, right_header, left_idx, right_idx)
        """
        header = task["header"]
        linked_header = task["linked_header"]
        idx = task["idx"]
        linked_idx = task["linked_idx"]

        if header["sample_type"] & 4:
            # Left channel is primary
            return header, linked_header, idx, linked_idx
        else:
            # Right channel is primary
            return linked_header, header, linked_idx, idx

    def _write_single_channel_sample(self, idx, header, basename, smpl_data, sm24_data, is_broken_pair=False):
        """
        Processes a mono sample, ROM sample, linked sample, or a single channel from a stereo pair.
        """
        is_rom = bool(header["sample_type"] & SF_SAMPLETYPE_ROM)
        base_type = header["sample_type"] & 0x000F
        output_name = basename
        sample_type = "mono"
        extra_metadata = {}

        if base_type == 4:
            sample_type = "stereo_left"
            if not is_broken_pair and not is_rom:
                output_name = f"{basename}_L"
        elif base_type == 2:
            sample_type = "stereo_right"
            if not is_broken_pair and not is_rom:
                output_name = f"{basename}_R"
        elif base_type == 8:
            sample_type = "linked"
            extra_metadata["sample_link"] = header["sample_link"]

        if is_broken_pair:
            extra_metadata["linked"] = False

        json_path = self._get_output_path("samples", output_name, ".json")

        if is_rom:
            # ROM samples do not store audio in smpl; preserve raw ROM offsets and rate in metadata
            extra_metadata["is_rom"] = True
            extra_metadata["start"] = header["start"]
            extra_metadata["end"] = header["end"]
            extra_metadata["sample_rate"] = header["sample_rate"]
            if base_type in (2, 4, 8):
                extra_metadata["sample_link"] = header["sample_link"]
            metadata = {
                "sample_name": basename,
                "sample_type": sample_type,
                "start_loop": header["start_loop"],
                "end_loop": header["end_loop"],
                "original_key": header["original_key"],
                "correction": header["correction"],
                **extra_metadata,
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            self._record_written_file(json_path)
            return {idx: basename}

        # Get appropriate extension for this format and sample type
        extension = self._get_audio_extension(header)

        # Get output path (may be existing file location)
        audio_path = self._get_output_path("samples", output_name, extension)

        # Write audio data
        self._write_single_channel_audio_data(audio_path, header, smpl_data, sm24_data)
        self._record_written_file(audio_path)

        # Save metadata to JSON (as relative positions)
        self._write_sample_metadata(json_path, basename, sample_type, header, extra_metadata=extra_metadata)
        self._record_written_file(json_path)

        return {idx: basename}

    @abstractmethod
    def _get_audio_extension(self, header=None):
        """
        Returns the audio file extension for this format.
        """
        pass

    @abstractmethod
    def _write_single_channel_audio_data(self, output_path, header, smpl_data, sm24_data):
        """
        Writes the audio data for a single channel to a specific path.
        """
        pass

    @abstractmethod
    def _write_sample_metadata(self, path, sample_name, sample_type, header, extra_metadata=None):
        """
        Writes sample metadata to a JSON file.
        """
        pass

    def _export_instruments(self):
        """
        Exports JSON files to the instruments directory.
        """
        instruments_dir = self.output_dir / "instruments"
        instruments_dir.mkdir(exist_ok=True)
        inst_headers = self.parser.get_instrument_headers()
        sample_headers = self.parser.get_sample_headers()
        used_filenames_lower = set()
        used_inst_names = set()

        for idx, inst in enumerate(inst_headers):
            raw_zones = self.parser.get_instrument_zones(idx)
            translated_zones = []
            for zone in raw_zones:
                translated_zone = {
                    "generators": self._translate_instrument_generators(zone["generators"], sample_headers)
                }
                if zone["modulators"]:
                    translated_zone["modulators"] = zone["modulators"]
                translated_zones.append(translated_zone)

            # Deduplicate instrument names so preset references remain unambiguous
            inst_name = inst["name"]
            if inst_name in used_inst_names:
                count = 1
                while f"{inst_name}_{count}" in used_inst_names:
                    count += 1
                renamed = f"{inst_name}_{count}"
                print(f"    WARNING: Duplicate instrument name \"{inst_name}\" -> renaming to \"{renamed}\"")
                inst_name = renamed
            used_inst_names.add(inst_name)
            self.inst_id_to_name[idx] = inst_name

            inst_data = {
                "name": inst_name,
                "zones": translated_zones
            }
            initial_filename = sanitize_filename(inst_name)
            filename, _ = self._allocate_unique_name(initial_filename, used_filenames_lower)
            output_path = self._get_output_path("instruments", filename, ".json")

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(inst_data, f, indent=2, ensure_ascii=False)
            self.written_files.add(output_path)

        print(f"  Created: {len(inst_headers)} instrument files in instruments/")

    def _export_presets(self):
        """
        Exports JSON files to the presets directory.
        """
        presets_dir = self.output_dir / "presets"
        presets_dir.mkdir(exist_ok=True)
        preset_headers = self.parser.get_preset_headers()
        inst_headers = self.parser.get_instrument_headers()
        used_filenames_lower = set()

        for idx, preset in enumerate(preset_headers):
            raw_zones = self.parser.get_preset_zones(idx)
            translated_zones = []
            for zone in raw_zones:
                translated_zone = {
                    "generators": self._translate_preset_generators(zone["generators"], inst_headers)
                }
                if zone["modulators"]:
                    translated_zone["modulators"] = zone["modulators"]
                translated_zones.append(translated_zone)

            preset_data = {
                "name": preset["name"],
                "bank": preset["bank"],
                "preset_number": preset["preset"],
                "library": preset["library"],
                "genre": preset["genre"],
                "morphology": preset["morphology"],
                "zones": translated_zones
            }
            sanitized_name = sanitize_filename(preset["name"], default="")
            initial_filename = f"{preset["bank"]:03d}-{preset["preset"]:03d}_{sanitized_name}"
            filename, dup_orig = self._allocate_unique_name(initial_filename, used_filenames_lower)
            if dup_orig:
                print(f"    WARNING: Duplicate preset filename \"{dup_orig}\" -> saving as \"{filename}\"")
            output_path = self._get_output_path("presets", filename, ".json")

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(preset_data, f, indent=2, ensure_ascii=False)
            self.written_files.add(output_path)

        print(f"  Created: {len(preset_headers)} preset files in presets/")

    def _translate_instrument_generators(self, gen_records, sample_headers):
        """
        Translate instrument generator records into a dict mapping generator names
        to meaningful values.

        Special handling:
        - sampleID (oper 53): maps sample index to the exported sample filename
          and records stereo channel info ("left"/"right") when applicable.
        - keyRange / velRange (oper 43 / 44): converts the 16-bit range value
          into a "lo-hi" string.
        - Unknown generator ops are returned using a "unknown_<oper>" name.
        """
        generators = {}
        for gen_idx, gen in enumerate(gen_records):
            oper = gen["oper"]
            gen_name = GENERATOR_NAMES.get(oper, f"unknown_{oper}")
            amount = gen["amount"]

            # keyRange must be first, velRange only preceded by keyRange
            if oper == 43 and gen_idx != 0:
                print("  Warning: Ignoring misplaced keyRange generator (must be first in zone).")
                continue
            if oper == 44 and not (gen_idx == 0 or (gen_idx == 1 and gen_records[0]["oper"] == 43)):
                print("  Warning: Ignoring misplaced velRange generator (must be first or preceded only by keyRange).")
                continue

            # Special handling
            if oper == 53:  # sampleID -> renamed to sample
                if 0 <= amount < len(sample_headers):
                    sample_h = sample_headers[amount]
                    # Get from sample ID -> name mapping (handles duplicates)
                    final_name = self.sample_id_to_name.get(amount, sanitize_filename(sample_h["name"]))
                    generators["sample"] = final_name
                    # Save channel info for stereo
                    if sample_h["sample_type"] & 6:  # Stereo
                        generators["sample_channel"] = "left" if sample_h["sample_type"] & 4 else "right"
                else:
                    generators["sample"] = amount
                # Ignore generators following sampleID
                if gen_idx + 1 < len(gen_records):
                    print("  Warning: Ignoring generator(s) appearing after sampleID in instrument zone.")
                break
            elif oper in [43, 44]:  # keyRange, velRange
                lo = amount & 0xFF
                hi = (amount >> 8) & 0xFF
                generators[gen_name] = f"{lo}-{hi}"
            else:
                generators[gen_name] = amount
        return generators

    def _translate_preset_generators(self, gen_records, inst_headers):
        """
        Translate preset generator records into a dict mapping generator names
        to meaningful values.

        Special handling:
        - instrument (oper 41): map instrument index to instrument name when available.
        - keyRange / velRange (oper 43 / 44): convert 16-bit range value into "lo-hi" string.
        - Unknown generator ops are returned using a "unknown_<oper>" key.
        """
        generators = {}
        for gen_idx, gen in enumerate(gen_records):
            oper = gen["oper"]
            gen_name = GENERATOR_NAMES.get(oper, f"unknown_{oper}")
            amount = gen["amount"]

            # keyRange must be first, velRange only preceded by keyRange
            if oper == 43 and gen_idx != 0:
                print("  Warning: Ignoring misplaced keyRange generator (must be first in zone).")
                continue
            if oper == 44 and not (gen_idx == 0 or (gen_idx == 1 and gen_records[0]["oper"] == 43)):
                print("  Warning: Ignoring misplaced velRange generator (must be first or preceded only by keyRange).")
                continue

            # Special handling
            if oper == 41:  # instrument
                # Use deduplicated instrument name if index is valid
                if 0 <= amount < len(inst_headers):
                    generators[gen_name] = self.inst_id_to_name.get(amount, inst_headers[amount]["name"])
                else:
                    generators[gen_name] = amount
                # Ignore generators following instrument
                if gen_idx + 1 < len(gen_records):
                    print("  Warning: Ignoring generator(s) appearing after instrument in preset zone.")
                break
            elif oper in [43, 44]:  # keyRange, velRange
                lo = amount & 0xFF
                hi = (amount >> 8) & 0xFF
                generators[gen_name] = f"{lo}-{hi}"
            else:
                generators[gen_name] = amount
        return generators

    def _extract_common_name(self, left_name, right_name):
        """
        Extracts a common name from left and right sample names, preserving both
        common prefix and common suffix.
        """
        # Find longest common prefix
        prefix_len = 0
        min_len = min(len(left_name), len(right_name))
        while prefix_len < min_len and left_name[prefix_len] == right_name[prefix_len]:
            prefix_len += 1

        # Find longest common suffix from remaining non-overlapping tail
        suffix_len = 0
        rem_left = left_name[prefix_len:]
        rem_right = right_name[prefix_len:]
        rem_min = min(len(rem_left), len(rem_right))
        while suffix_len < rem_min and rem_left[-(suffix_len + 1)] == rem_right[-(suffix_len + 1)]:
            suffix_len += 1

        prefix = left_name[:prefix_len].rstrip("_-( ")
        suffix = rem_left[-suffix_len:].lstrip("_- )") if suffix_len > 0 else ""

        if prefix and suffix:
            return f"{prefix}_{suffix}"
        return prefix or suffix or left_name


class _SF2Decompiler(SoundFontDecompiler):
    """
    Decompiler for SF2 files (PCM audio).
    """

    def _get_audio_extension(self, header=None):
        """
        Returns the audio file extension for SF2 format.
        """
        return ".flac"

    def _will_split_stereo(self, left_h, right_h):
        return self.split_stereo or not self._can_combine_stereo_pair(left_h, right_h)

    @staticmethod
    def _normalize_relative_loops(header):
        """
        Computes normalized relative loop points, resetting invalid values to 0.
        """
        sample_length = header["end"] - header["start"]
        rel_start = header["start_loop"] - header["start"]
        rel_end = header["end_loop"] - header["start"]
        if rel_start < 0 or rel_start > sample_length:
            rel_start = 0
        if rel_end < 0 or rel_end > sample_length:
            rel_end = 0
        if rel_start > rel_end:
            rel_start = 0
            rel_end = 0
        return (rel_start, rel_end)

    @classmethod
    def _can_combine_stereo_pair(cls, left_h, right_h):
        """
        Checks whether left and right stereo headers share identical length and metadata
        so they can be losslessly combined into a single stereo file.
        """
        left_len = left_h["end"] - left_h["start"]
        right_len = right_h["end"] - right_h["start"]
        return (
            left_len == right_len
            and left_h["sample_rate"] == right_h["sample_rate"]
            and cls._normalize_relative_loops(left_h) == cls._normalize_relative_loops(right_h)
            and left_h["original_key"] == right_h["original_key"]
            and left_h["correction"] == right_h["correction"]
        )

    def _process_combined_stereo_task(self, task, smpl_data, sm24_data):
        """
        Processes a combined stereo sample task.
        """
        basename = task["basename"]

        left_h, right_h, left_idx, right_idx = self._get_left_right_pair(task)

        should_split = self.split_stereo
        if not should_split and not self._can_combine_stereo_pair(left_h, right_h):
            print(
                f"  Warning: Stereo pair \"{basename}\" has differing L/R metadata or length; "
                "falling back to split L/R files to preserve data."
            )
            should_split = True

        if should_split:
            # Split stereo into separate files
            left_result = self._write_single_channel_sample(left_idx, left_h, basename, smpl_data, sm24_data)
            right_result = self._write_single_channel_sample(right_idx, right_h, basename, smpl_data, sm24_data)
            # Combine results
            combined_result = {}
            combined_result.update(left_result)
            combined_result.update(right_result)
            return combined_result
        else:
            # Combined stereo file
            return self._write_combined_stereo_sample(left_idx, left_h, right_idx, right_h, basename, smpl_data, sm24_data)

    def _write_single_channel_audio_data(self, output_path, header, smpl_data, sm24_data):
        """
        Writes the audio data for a single channel to a FLAC file.
        """
        audio_data = smpl_data[header["start"] * 2:header["end"] * 2]
        audio_data_24_lsb = sm24_data[header["start"]:header["end"]] if sm24_data else b""
        is_24bit = any(audio_data_24_lsb)

        audio_pcm = np.frombuffer(audio_data, dtype=np.int16)

        # Handle 24-bit LSB data if available
        if is_24bit:
            audio_pcm_24_lsb = np.frombuffer(audio_data_24_lsb, dtype=np.uint8)
            audio_pcm = (audio_pcm.astype(np.int32) << 16) + (audio_pcm_24_lsb.astype(np.int32) << 8)

        # Write mono FLAC file
        sf.write(output_path, audio_pcm, header["sample_rate"], subtype="PCM_24" if is_24bit else "PCM_16")

    def _write_combined_stereo_sample(self, left_idx, left_h, right_idx, right_h, basename, smpl_data, sm24_data):
        """
        Writes a combined stereo sample to a FLAC file.
        """
        # Get output paths
        audio_path = self._get_output_path("samples", basename, ".flac")
        json_path = self._get_output_path("samples", basename, ".json")

        # Write audio data
        self._write_combined_stereo_audio_data(audio_path, left_h, right_h, smpl_data, sm24_data)
        self._record_written_file(audio_path)

        # Save metadata to JSON (as relative positions)
        self._write_sample_metadata(json_path, basename, "stereo", left_h)
        self._record_written_file(json_path)

        return {
            left_idx: basename,
            right_idx: basename
        }

    def _write_combined_stereo_audio_data(self, output_path, left_header, right_header, smpl_data, sm24_data):
        # Extract left channel data
        left_audio_data = smpl_data[left_header["start"] * 2:left_header["end"] * 2]
        left_audio_data_24_lsb = sm24_data[left_header["start"]:left_header["end"]] if sm24_data else b""
        left_audio_pcm = np.frombuffer(left_audio_data, dtype=np.int16)

        # Extract right channel data
        right_audio_data = smpl_data[right_header["start"] * 2:right_header["end"] * 2]
        right_audio_data_24_lsb = sm24_data[right_header["start"]:right_header["end"]] if sm24_data else b""
        right_audio_pcm = np.frombuffer(right_audio_data, dtype=np.int16)

        # Handle 24-bit LSB data if available
        is_24bit = any(left_audio_data_24_lsb) or any(right_audio_data_24_lsb)
        if is_24bit:
            left_audio_pcm_24_lsb = np.frombuffer(left_audio_data_24_lsb, dtype=np.uint8)
            left_audio_pcm = (left_audio_pcm.astype(np.int32) << 16) + (left_audio_pcm_24_lsb.astype(np.int32) << 8)
            right_audio_pcm_24_lsb = np.frombuffer(right_audio_data_24_lsb, dtype=np.uint8)
            right_audio_pcm = (right_audio_pcm.astype(np.int32) << 16) + (right_audio_pcm_24_lsb.astype(np.int32) << 8)

        # Ensure both channels have the same length
        min_length = min(len(left_audio_pcm), len(right_audio_pcm))
        left_audio_pcm = left_audio_pcm[:min_length]
        right_audio_pcm = right_audio_pcm[:min_length]

        # Combine into stereo array
        stereo_pcm = np.column_stack((left_audio_pcm, right_audio_pcm))

        # Write stereo FLAC file
        sf.write(output_path, stereo_pcm, left_header["sample_rate"], subtype="PCM_24" if is_24bit else "PCM_16")

    def _write_sample_metadata(self, path, sample_name, sample_type, header, extra_metadata=None):
        """
        Writes sample metadata to a JSON file.
        Note: start/end are omitted as they will be calculated during compilation.
        """
        # Calculate relative loop positions
        sample_length = header["end"] - header["start"]
        rel_start_loop = header["start_loop"] - header["start"]
        rel_end_loop = header["end_loop"] - header["start"]

        # Validate loop points: they must be within [0, sample_length] and start_loop <= end_loop
        # If invalid (negative, too large, or reversed), reset to 0
        if rel_start_loop < 0 or rel_start_loop > sample_length:
            print(f"  Warning: Invalid loop points in sample '{sample_name}' (start_loop={rel_start_loop}, sample_length={sample_length}). Resetting to 0.")
            rel_start_loop = 0
        if rel_end_loop < 0 or rel_end_loop > sample_length:
            print(f"  Warning: Invalid loop points in sample '{sample_name}' (end_loop={rel_end_loop}, sample_length={sample_length}). Resetting to 0.")
            rel_end_loop = 0
        if rel_start_loop > rel_end_loop:
            print(f"  Warning: Invalid loop points in sample '{sample_name}' (start_loop > end_loop). Resetting to 0.")
            rel_start_loop = 0
            rel_end_loop = 0

        metadata = {
            "sample_name": sample_name,
            "sample_type": sample_type,
            "start_loop": rel_start_loop,
            "end_loop": rel_end_loop,
            "original_key": header["original_key"],
            "correction": header["correction"]
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)


class _SF3Decompiler(SoundFontDecompiler):
    """
    Decompiler for SF3 files.
    """

    def _get_audio_extension(self, header=None):
        """
        Returns ".ogg" for Vorbis-compressed samples and ".flac" for uncompressed PCM samples.
        """
        if header is not None and not (header["sample_type"] & SF_SAMPLETYPE_VORBIS):
            return ".flac"
        return ".ogg"

    def _process_combined_stereo_task(self, task, smpl_data, sm24_data):
        """
        Processes a combined stereo sample task.
        Always splits stereo into separate files for SF3.
        """
        basename = task["basename"]

        left_h, right_h, left_idx, right_idx = self._get_left_right_pair(task)

        # Always split stereo into separate files
        left_result = self._write_single_channel_sample(left_idx, left_h, basename, smpl_data, sm24_data)
        right_result = self._write_single_channel_sample(right_idx, right_h, basename, smpl_data, sm24_data)
        # Combine results
        combined_result = {}
        combined_result.update(left_result)
        combined_result.update(right_result)
        return combined_result

    def _write_single_channel_audio_data(self, output_path, header, smpl_data, sm24_data):
        """
        Writes a single channel sample to Ogg Vorbis or 16-bit FLAC.
        """
        if header["sample_type"] & SF_SAMPLETYPE_VORBIS:
            ogg_data = smpl_data[header["start"]:header["end"]]
            # Write raw Ogg Vorbis bytes without re-encoding
            with open(output_path, "wb") as f:
                f.write(ogg_data)
        else:
            # Uncompressed 16-bit PCM sample embedded in an SF3 file
            audio_data = smpl_data[header["start"] * 2:header["end"] * 2]
            audio_pcm = np.frombuffer(audio_data, dtype=np.int16)
            sf.write(output_path, audio_pcm, header["sample_rate"], subtype="PCM_16")

    def _write_sample_metadata(self, path, sample_name, sample_type, header, extra_metadata=None):
        """
        Writes sample metadata to a JSON file.
        For Vorbis-compressed SF3 samples, loop positions are already relative;
        for uncompressed PCM samples in SF3, convert from absolute offsets.
        """
        if header["sample_type"] & SF_SAMPLETYPE_VORBIS:
            start_loop = header["start_loop"]
            end_loop = header["end_loop"]
        else:
            start_loop, end_loop = _SF2Decompiler._normalize_relative_loops(header)

        metadata = {
            "sample_name": sample_name,
            "sample_type": sample_type,
            "start_loop": start_loop,
            "end_loop": end_loop,
            "original_key": header["original_key"],
            "correction": header["correction"]
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
