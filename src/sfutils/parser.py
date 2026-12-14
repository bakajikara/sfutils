# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
SoundFont Parser - Parses SoundFont files to extract metadata and structure.

This tool reads a SoundFont file and extracts its INFO, sdta, and pdta chunks,
providing access to preset and instrument definitions, sample data, and metadata.
"""

import logging
import struct

from .constants import RANGE_GENERATOR_IDS, UNSIGNED_GENERATOR_IDS
from .riff import read_chunk_header

logger = logging.getLogger(__name__)


def _truncate_at_null(s):
    """
    Truncates a string at the first null character.

    Args:
        s: The string to truncate.

    Returns:
        The truncated string, or the original if no null character is found.
    """
    if "\0" in s:
        return s[:s.index("\0")]
    return s


def _decode_sf_bytes(raw: bytes) -> str:
    """
    Truncates raw bytes at the first null byte and decodes as UTF-8,
    falling back to cp1252 for legacy non-UTF-8 SoundFont strings.
    """
    raw = raw.split(b"\x00", 1)[0]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


class SoundFontParser:
    """
    A parser for SoundFont files.
    """

    def __init__(self, filepath):
        """
        Initializes the parser.

        Args:
            filepath: The path to the SoundFont file.
        """
        self.filepath = filepath
        self.file = None
        self.info_data = {}
        self.smpl_data = b""
        self.sm24_data = b""
        self.pdta = {}

        # Caching for parsed data
        self._preset_headers = None
        self._instrument_headers = None
        self._sample_headers = None
        self._preset_bags = None
        self._instrument_bags = None
        self._preset_generators = None
        self._instrument_generators = None
        self._preset_modulators = None
        self._instrument_modulators = None
        self._preset_terminal_bag_ndx = None
        self._instrument_terminal_bag_ndx = None

    def get_version(self):
        """
        Gets the SoundFont version from the INFO chunk.
        Returns "2.01" if not found.
        """

        # If info_data is not parsed yet, parse it
        if not self.info_data:
            self._parse(info_only=True)

        # Return the cached version
        if "version" not in self.info_data:
            logger.warning("Mandatory \"ifil\" sub-chunk is missing; assuming version 2.01.")
            return "2.01"
        return self.info_data["version"]

    def parse(self):
        """
        Parses the entire SF2 file.
        """
        if self._preset_headers is not None:
            return
        self._parse()

    def _parse(self, info_only=False):
        """
        Internal parsing logic. Can stop early if info_only is True.
        """
        with open(self.filepath, "rb") as f:
            self.file = f
            try:
                # RIFF header
                riff_id = f.read(4)
                if riff_id != b"RIFF":
                    raise ValueError("Not a RIFF file")

                file_size_bytes = f.read(4)
                if len(file_size_bytes) < 4:
                    raise ValueError("Truncated RIFF header")
                file_size = struct.unpack("<I", file_size_bytes)[0]

                form_type = f.read(4)
                if form_type != b"sfbk":
                    raise ValueError("Not a SoundFont file")

                # Validate RIFF size against actual file length
                f.seek(0, 2)
                actual_size = f.tell()
                riff_end = 8 + file_size
                if riff_end > actual_size:
                    logger.warning(
                        "RIFF header declares %d bytes, but file has %d bytes; clamping.",
                        riff_end,
                        actual_size,
                    )
                    riff_end = actual_size
                f.seek(12)

                # Parse the main chunks
                self._parse_chunks(riff_end, info_only=info_only)
            finally:
                self.file = None

    def _read_chunk_header(self, chunk_end, chunk_name):
        """
        Reads the next RIFF chunk header within chunk_end, or returns None if trailing bytes remain.
        """
        remaining = chunk_end - self.file.tell()
        if remaining < 8:
            logger.warning("Ignoring %d trailing byte(s) in %s chunk.", remaining, chunk_name)
            return None
        return read_chunk_header(self.file)

    def _clamp_subchunk_size(self, sub_id, sub_size, chunk_end, parent_name):
        """
        Clamps a sub-chunk size to its parent chunk boundary with a warning.
        """
        max_size = max(0, chunk_end - self.file.tell())
        if sub_size > max_size:
            cid = sub_id.decode("ascii", errors="ignore")
            logger.warning(
                "%s sub-chunk \"%s\" exceeds boundary (%d > %d bytes); clamping.",
                parent_name,
                cid,
                sub_size,
                max_size,
            )
            return max_size
        return sub_size

    def _skip_pad_byte(self, limit, chunk_label):
        """
        Skips a RIFF alignment pad byte if present within limit.
        Recovers leniently when the pad byte is missing.
        """
        if self.file.tell() >= limit:
            return
        pos = self.file.tell()
        pad = self.file.read(1)
        if pad != b"\x00":
            logger.warning("Missing RIFF pad byte after odd-sized chunk \"%s\"; continuing leniently.", chunk_label)
            self.file.seek(pos)

    def _parse_chunks(self, riff_end, info_only=False):
        """
        Parses INFO, sdta, and pdta chunks.
        """
        while self.file.tell() < riff_end:
            try:
                header = self._read_chunk_header(riff_end, "RIFF")
                if header is None:
                    break
                chunk_id, chunk_size = header
                chunk_start = self.file.tell()
                chunk_end = chunk_start + chunk_size
                if chunk_end > riff_end:
                    cid = chunk_id.decode("ascii", errors="ignore")
                    logger.warning("Chunk \"%s\" exceeds RIFF boundary; clamping.", cid)
                    chunk_end = riff_end
                    chunk_size = chunk_end - chunk_start

                if chunk_id == b"LIST":
                    if chunk_size < 4:
                        logger.warning("Skipping LIST chunk with invalid size (%d bytes).", chunk_size)
                    else:
                        list_type = self.file.read(4)
                        if list_type == b"INFO":
                            self._parse_info_list(chunk_size - 4)
                            if info_only:
                                return
                        elif list_type == b"sdta":
                            self._parse_sdta_list(chunk_size - 4)
                        elif list_type == b"pdta":
                            self._parse_pdta_list(chunk_size - 4)

                # Advance to the exact end of the chunk
                self.file.seek(chunk_end)

                # Align to next word
                if chunk_size % 2:
                    self._skip_pad_byte(riff_end, chunk_id.decode("ascii", errors="ignore"))

            except EOFError:
                break

    def _parse_info_list(self, size):
        """
        Parses the INFO-list chunk.
        """
        chunk_end = self.file.tell() + size
        while self.file.tell() < chunk_end:
            header = self._read_chunk_header(chunk_end, "INFO")
            if header is None:
                break
            sub_id, sub_size = header
            sub_size = self._clamp_subchunk_size(sub_id, sub_size, chunk_end, "INFO")
            data = self.file.read(sub_size)

            # Handle padding
            if sub_size % 2:
                self._skip_pad_byte(chunk_end, sub_id.decode("ascii", errors="ignore"))

            self._store_info_data(sub_id, data)

    def _store_info_data(self, sub_id, data):
        """
        Stores INFO data.
        """
        if sub_id == b"ifil":
            # Version info
            if len(data) != 4:
                logger.warning("Ignoring invalid \"ifil\" chunk size (%d bytes; expected 4).", len(data))
                return
            major, minor = struct.unpack("<HH", data)
            self.info_data["version"] = f"{major}.{minor:02d}"
        elif sub_id == b"iver":
            # ROM version info
            if len(data) != 4:
                logger.warning("Ignoring invalid \"iver\" chunk size (%d bytes; expected 4).", len(data))
                return
            major, minor = struct.unpack("<HH", data)
            self.info_data["rom_version"] = f"{major}.{minor:02d}"
        else:
            key = _truncate_at_null(sub_id.decode("ascii", errors="ignore"))
            value = _decode_sf_bytes(data)
            if key == "isng":
                self.info_data["sound_engine"] = value
            elif key == "INAM":
                self.info_data["bank_name"] = value
            elif key == "irom":
                self.info_data["rom_name"] = value
            elif key == "ICOP":
                self.info_data["copyright"] = value
            elif key == "ICMT":
                self.info_data["comment"] = value
            elif key == "ISFT":
                self.info_data["software"] = value
            elif key == "ICRD":
                self.info_data["creation_date"] = value
            elif key == "IENG":
                self.info_data["engineer"] = value
            elif key == "IPRD":
                self.info_data["product"] = value
            else:
                # Other INFO chunks
                self.info_data[key] = value

    def _parse_sdta_list(self, size):
        """
        Parses the sdta-list chunk.
        """
        chunk_end = self.file.tell() + size
        while self.file.tell() < chunk_end:
            header = self._read_chunk_header(chunk_end, "sdta")
            if header is None:
                break
            sub_id, sub_size = header
            sub_size = self._clamp_subchunk_size(sub_id, sub_size, chunk_end, "sdta")
            if sub_id == b"smpl":
                # 16-bit sample data
                self.smpl_data = self.file.read(sub_size)
            elif sub_id == b"sm24":
                # 24-bit LSB sample data
                self.sm24_data = self.file.read(sub_size)
            else:
                # Skip unknown chunks
                self.file.seek(sub_size, 1)

            # Handle padding
            if sub_size % 2:
                self._skip_pad_byte(chunk_end, sub_id.decode("ascii", errors="ignore"))

    def _parse_pdta_list(self, size):
        """
        Parses the pdta-list (Hydra) chunk.
        """
        chunk_end = self.file.tell() + size
        # Read the 9 sub-chunks in order
        hydra_chunks = {"phdr", "pbag", "pmod", "pgen", "inst", "ibag", "imod", "igen", "shdr"}
        while self.file.tell() < chunk_end:
            header = self._read_chunk_header(chunk_end, "pdta")
            if header is None:
                break
            sub_id, sub_size = header
            sub_size = self._clamp_subchunk_size(sub_id, sub_size, chunk_end, "pdta")
            sub_id_str = sub_id.decode("ascii", errors="ignore")
            if sub_id_str in hydra_chunks:
                # Store data
                self.pdta[sub_id_str] = self.file.read(sub_size)
            else:
                # Skip unknown chunks
                self.file.seek(sub_size, 1)

            # Handle padding
            if sub_size % 2:
                self._skip_pad_byte(chunk_end, sub_id_str)

    def _get_aligned_chunk_length(self, chunk_name, data, record_size):
        """
        Returns the chunk byte length aligned to record_size, warning on trailing bytes.
        """
        remainder = len(data) % record_size
        if remainder != 0:
            logger.warning(
                "\"%s\" chunk size (%d) is not a multiple of %d; ignoring %d trailing byte(s).",
                chunk_name,
                len(data),
                record_size,
                remainder,
            )
        return len(data) - remainder

    def _get_pdta_records(self, chunk_name, record_size):
        """
        Gets data records and the terminal record from a pdta sub-chunk.
        """
        data = self.pdta.get(chunk_name, b"")
        usable_len = self._get_aligned_chunk_length(chunk_name, data, record_size)
        num_records = usable_len // record_size
        if num_records == 0:
            return [], None

        # The final record in phdr/inst/shdr is always the terminal record
        records = [
            data[i * record_size:(i + 1) * record_size]
            for i in range(num_records - 1)
        ]
        terminal = data[(num_records - 1) * record_size:num_records * record_size]
        return records, terminal

    def get_preset_headers(self):
        """
        Gets preset headers.
        """
        if self._preset_headers is not None:
            return self._preset_headers

        # sfPresetHeader = 38 bytes
        records, terminal = self._get_pdta_records("phdr", 38)
        headers = []
        for r in records:
            name = _decode_sf_bytes(r[0:20])
            values = struct.unpack("<HHHIII", r[20:38])
            headers.append({
                "name": name,
                "preset": values[0],
                "bank": values[1],
                "bag_ndx": values[2],
                "library": values[3],
                "genre": values[4],
                "morphology": values[5]
            })
        if terminal is not None:
            self._preset_terminal_bag_ndx = struct.unpack("<H", terminal[24:26])[0]
        self._preset_headers = headers
        return self._preset_headers

    def get_instrument_headers(self):
        """
        Gets instrument headers.
        """
        if self._instrument_headers is not None:
            return self._instrument_headers

        # sfInst = 22 bytes
        records, terminal = self._get_pdta_records("inst", 22)
        headers = []
        for r in records:
            name = _decode_sf_bytes(r[0:20])
            bag_ndx = struct.unpack("<H", r[20:22])[0]
            headers.append({"name": name, "bag_ndx": bag_ndx})
        if terminal is not None:
            self._instrument_terminal_bag_ndx = struct.unpack("<H", terminal[20:22])[0]
        self._instrument_headers = headers
        return self._instrument_headers

    def get_sample_headers(self):
        """
        Gets sample headers.
        """
        if self._sample_headers is not None:
            return self._sample_headers

        # sfSample = 46 bytes
        records, _ = self._get_pdta_records("shdr", 46)
        headers = []
        for r in records:
            name = _decode_sf_bytes(r[0:20])
            values = struct.unpack("<IIIIIBbHH", r[20:46])
            headers.append({
                "name": name,
                "start": values[0],
                "end": values[1],
                "start_loop": values[2],
                "end_loop": values[3],
                "sample_rate": values[4],
                "original_key": values[5],
                "correction": values[6],
                "sample_link": values[7],
                "sample_type": values[8]
            })
        self._sample_headers = headers
        return self._sample_headers

    def get_preset_bags(self):
        if self._preset_bags is not None:
            return self._preset_bags
        self._preset_bags = self._get_bags("pbag")
        return self._preset_bags

    def get_instrument_bags(self):
        if self._instrument_bags is not None:
            return self._instrument_bags
        self._instrument_bags = self._get_bags("ibag")
        return self._instrument_bags

    def _get_bags(self, chunk_name):
        """
        Gets bags (zones).
        """
        data = self.pdta.get(chunk_name, b"")
        usable_len = self._get_aligned_chunk_length(chunk_name, data, 4)
        bags = []
        # sfPresetBag / sfInstBag = 4 bytes
        for i in range(0, usable_len, 4):
            gen_ndx, mod_ndx = struct.unpack("<HH", data[i:i + 4])
            bags.append({"gen_ndx": gen_ndx, "mod_ndx": mod_ndx})
        return bags

    def get_preset_generators(self):
        if self._preset_generators is not None:
            return self._preset_generators
        self._preset_generators = self._get_generators("pgen")
        return self._preset_generators

    def get_instrument_generators(self):
        if self._instrument_generators is not None:
            return self._instrument_generators
        self._instrument_generators = self._get_generators("igen")
        return self._instrument_generators

    def _get_generators(self, chunk_name):
        """
        Gets generators.
        """
        data = self.pdta.get(chunk_name, b"")
        usable_len = self._get_aligned_chunk_length(chunk_name, data, 4)
        generators = []
        # sfGenList = 4 bytes
        for i in range(0, usable_len, 4):
            oper = struct.unpack_from("<H", data, i)[0]
            if oper in UNSIGNED_GENERATOR_IDS or oper in RANGE_GENERATOR_IDS:
                amount = struct.unpack_from("<H", data, i + 2)[0]
            else:
                amount = struct.unpack_from("<h", data, i + 2)[0]
            generators.append({"oper": oper, "amount": amount})
        return generators

    def get_preset_modulators(self):
        if self._preset_modulators is not None:
            return self._preset_modulators
        self._preset_modulators = self._get_modulators("pmod")
        return self._preset_modulators

    def get_instrument_modulators(self):
        if self._instrument_modulators is not None:
            return self._instrument_modulators
        self._instrument_modulators = self._get_modulators("imod")
        return self._instrument_modulators

    def _get_modulators(self, chunk_name):
        """
        Gets modulators.
        """
        data = self.pdta.get(chunk_name, b"")
        usable_len = self._get_aligned_chunk_length(chunk_name, data, 10)
        modulators = []
        # sfModList = 10 bytes
        for i in range(0, usable_len, 10):
            values = struct.unpack("<HHhHH", data[i:i + 10])
            modulators.append({
                "src_oper": values[0],
                "dest_oper": values[1],
                "amount": values[2],
                "amt_src_oper": values[3],
                "trans_oper": values[4]
            })
        return modulators

    def get_preset_zones(self, preset_idx):
        """
        Gets all zones for a given preset index, with raw generator/modulator data.
        """
        headers = self.get_preset_headers()
        return self._get_zones(
            header_idx=preset_idx,
            headers=headers,
            bags=self.get_preset_bags(),
            mods=self.get_preset_modulators(),
            gens=self.get_preset_generators(),
            terminal_bag_ndx=self._preset_terminal_bag_ndx
        )

    def get_instrument_zones(self, inst_idx):
        """
        Gets all zones for a given instrument index, with raw generator/modulator data.
        """
        headers = self.get_instrument_headers()
        return self._get_zones(
            header_idx=inst_idx,
            headers=headers,
            bags=self.get_instrument_bags(),
            mods=self.get_instrument_modulators(),
            gens=self.get_instrument_generators(),
            terminal_bag_ndx=self._instrument_terminal_bag_ndx
        )

    def _get_zones(self, header_idx, headers, bags, gens, mods, terminal_bag_ndx=None):
        """
        Gets zones for an instrument or preset, returning raw generator and modulator records.
        """
        # Determine the bag range for the given header index
        bag_start = headers[header_idx]["bag_ndx"]
        is_last_header = (header_idx + 1) >= len(headers)
        max_bag_end = max(0, len(bags) - 1)
        if is_last_header:
            bag_end = terminal_bag_ndx if terminal_bag_ndx is not None else max_bag_end
        else:
            bag_end = headers[header_idx + 1]["bag_ndx"]

        # Clamp out-of-range or non-monotonic bag indices
        if bag_start > max_bag_end:
            logger.warning("bag_start (%d) exceeds available bags (%d); clamping.", bag_start, max_bag_end)
            bag_start = max_bag_end
        if bag_end > max_bag_end:
            logger.warning("bag_end (%d) exceeds available bags (%d); clamping.", bag_end, max_bag_end)
            bag_end = max_bag_end
        if bag_end < bag_start:
            logger.warning("Non-monotonic bag index (start=%d, end=%d); skipping zones.", bag_start, bag_end)
            bag_end = bag_start

        max_gen_end = max(0, len(gens) - 1)
        max_mod_end = max(0, len(mods) - 1)

        zones = []
        for bag_idx in range(bag_start, bag_end):
            bag = bags[bag_idx]

            # Determine the generator and modulator ranges
            gen_start, mod_start = bag["gen_ndx"], bag["mod_ndx"]
            is_last_bag = (bag_idx + 1) >= len(bags)
            gen_end = max_gen_end if is_last_bag else bags[bag_idx + 1]["gen_ndx"]
            mod_end = max_mod_end if is_last_bag else bags[bag_idx + 1]["mod_ndx"]

            # Clamp generator and modulator indices to valid data bounds
            if gen_end > max_gen_end:
                logger.warning("gen_end (%d) at bag %d exceeds available generators (%d); clamping.", gen_end, bag_idx, max_gen_end)
                gen_end = max_gen_end
            if gen_end < gen_start:
                logger.warning("Non-monotonic gen index at bag %d (start=%d, end=%d); clamping.", bag_idx, gen_start, gen_end)
                gen_end = gen_start
            if mod_end > max_mod_end:
                logger.warning("mod_end (%d) at bag %d exceeds available modulators (%d); clamping.", mod_end, bag_idx, max_mod_end)
                mod_end = max_mod_end
            if mod_end < mod_start:
                logger.warning("Non-monotonic mod index at bag %d (start=%d, end=%d); clamping.", bag_idx, mod_start, mod_end)
                mod_end = mod_start

            # Extract raw generator and modulator records
            generators = gens[gen_start:gen_end]
            modulators = mods[mod_start:mod_end]

            zone = {"generators": generators, "modulators": modulators}
            zones.append(zone)
        return zones
