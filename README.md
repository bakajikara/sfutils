# sfutils
A tool to decompile SoundFont (SF2/SF3) files into directory structures and recompile them.

## Overview
This tool decompiles SF2/SF3 files into a human-readable structure:

```
MySoundFont/
│
├── info.json                   # Metadata (name, copyright, version, etc.)
│
├── samples/                    # Waveform data (FLAC/OGG files + metadata JSON)
│   ├── Piano FF A0.flac
│   ├── Piano FF A0.json        # Loop points, sample type, etc.
│   ├── Piano MF A0.flac
│   ├── Piano MF A0.json
│   └── ...
│
├── instruments/                # Instrument definitions (JSON)
│   ├── Accordion.json
│   ├── Acoustic Bass.json
│   └── ...
│
└── presets/                    # Preset definitions (JSON)
    ├── 000-000_Grand Piano.json
    ├── 000-001_Bright Grand Piano.json
    └── ...
```

You can edit the decompiled files and recompile them back into an SF2 or SF3 file.

## Directory Structure
### Main Tools (src/sfutils/)
- `decompiler.py` - Decompile SF2/SF3 files into directories
- `compiler.py` - Compile directories into SF2/SF3 files
- `parser.py` - Parse SoundFont file structures
- `constants.py` - Common constant definitions (Generator IDs, sample types, etc.)

## Usage
### 0. Installation
Install via pip:
```bash
pip install git+https://github.com/bakajikara/sfutils.git
```

Also, make sure to install FFmpeg and add it to your system's PATH if you plan to compile SF3 files from non-OGG formats.

### 1. Decompile (SF2/SF3 → Directory)
```bash
sfutils decompile <input_file> [output_directory] [options]
```

**Options:**
- `-f, --force`: Force overwrite without confirmation
- `-s, --split-stereo`: Output stereo samples as separate left and right channel files for SF2. SF3 always splits them.

If the output directory is not specified, it defaults to the input filename without extension.\
If the output directory already exists and `--force` is not specified, you will be prompted to confirm overwrite.

**Overwrite Behavior:**
When decompiling to an existing directory, the decompiler intelligently preserves user-organized folder structures:
- If subdirectories exist within `samples/`, `instruments/`, or `presets/`, files with matching names are overwritten in their current locations
- New files are created in the default (root) location of each subdirectory
- After decompilation, unwritten files with recognized extensions (`.json`, `.flac`, `.wav`, `.ogg`, `.oga`, `.mp3`) are automatically removed
- Files outside these subdirectories or with unrecognized extensions (e.g., `README.md`, `license.txt`) are preserved
- **Important**: Duplicate filenames within the same main subdirectory (e.g., `samples/piano/c.json` and `samples/strings/c.json`) will cause a decompilation error to prevent data loss

### 2. Compile (Directory → SF2/SF3)
```bash
sfutils compile <input_directory> [output_file] [options]
```

**Options:**
- `-f, --force`: Force overwrite without confirmation
- `-q, --quality QUALITY`: Ogg Vorbis quality for SF3 (0.0-1.0, default: 0.8)
  - Higher values = better quality but larger file size
  - Only affects SF3 files; ignored for SF2
- `-g, --gain DB`: Gain in dB to apply to samples for SF3 (default: 0.0)
  - Use negative values to reduce volume (e.g., `-g -1` for 1 dB reduction)
  - Useful to prevent peak clipping during Ogg Vorbis encoding
  - Only affects SF3 files; ignored for SF2

If the output file is not specified, the output filename is automatically determined from the input directory name. The file extension (`.sf2` or `.sf3`) is determined by the `version` field in `info.json`:
- Version 2.x → `.sf2`
- Version 3.x → `.sf3`

If the output file already exists and `--force` is not specified, you will be prompted to confirm overwrite.

**Subdirectory Support:**
The compiler supports organizing files within subdirectories:
- Files within `samples/`, `instruments/`, and `presets/` can be organized in any subdirectory hierarchy
- JSON and audio files can be placed in separate subdirectory structures

## Version Control with Git
This tool makes SoundFont development trackable with version control systems like Git.

### Typical Workflow
1. **Edit your SoundFont with a dedicated SF2 editor** (e.g., Polyphone, Viena)
2. **Decompile to update your repository:**
   ```bash
   sfutils decompile my_soundfont.sf2 my_soundfont --force
   cd my_soundfont
   git diff  # Review what changed
   git add .
   git commit -m "Adjust piano attack envelope"
   ```
3. **Repeat:** Continue editing with your preferred SF2 editor and decompile to track changes

### Benefits
- **Human-readable diffs:** `git diff` shows exactly what parameters changed (e.g., "attackVolEnv: -8000 → -7200")
- **Track changes:** See the full history of every parameter adjustment, sample addition, or preset modification
- **File organization:** Organize decompiled samples/instruments into subdirectories by category — the structure is preserved on subsequent decompiles
- **Collaboration:** Share your work via Git; team members can compile to SF2/SF3 and use their preferred editors
- **Backup & recovery:** Revert to any previous version if an edit doesn't work out

## Decompiled File Details
### info.json
Contains metadata for the entire SoundFont.

- `version`: SoundFont version (e.g., "2.04" for SF2, "3.01" for SF3)
- `sound_engine`: Sound engine name
- `bank_name`: SoundFont name
- `creation_date`: Creation date
- `engineer`: Engineer/author name
- `product`: Product information
- `copyright`: Copyright information
- `comment`: Additional comments
- Other metadata fields as available

### samples/ Directory
Each sample is saved in FLAC format (for SF2) or OGG Vorbis format (for SF3).

For SF2 files, stereo-linked samples with matching metadata are automatically detected and combined into a single stereo FLAC file with two channels (pairs with differing L/R length, sample rate, loop points, or pitch settings are automatically saved as separate mono files to preserve metadata).\
For SF3 files, stereo samples are saved as separate mono OGG files (e.g., `sample_L.ogg` and `sample_R.ogg`).

Each audio file has a corresponding .json file with the following information:

- `sample_name`: Sample name
- `sample_type`: `"mono"`, `"stereo_left"`, `"stereo_right"`, `"stereo"`, or `"linked"`
- `start_loop`: Loop start position (relative to sample start)
- `end_loop`: Loop end position (relative to sample start)
- `original_key`: Original pitch (MIDI note number, 0-127)
- `correction`: Pitch correction value (cents, -99 to 99)
- Optional metadata preserved when applicable: `linked` (`false` for unpaired stereo halves), `is_rom` (`true` for ROM samples without an audio file), `sample_link` (for `"linked"` samples)

**Audio Format:**
- **SF2 decompilation**: Samples are saved as 16-bit or 24-bit FLAC files (losslessly compressed PCM)
  - 24-bit support is available via the sm24 chunk
- **SF3 decompilation**: Vorbis-compressed samples are saved as OGG Vorbis files (preserving original compression); uncompressed PCM samples mixed in an SF3 file are saved as FLAC files
  - Stereo samples are saved as separate mono files

### instruments/ Directory
Each instrument is saved as a separate JSON file.

**Zones**: Instruments consist of multiple zones.
- **Global Zone**: Common settings applied to all local zones (optional; first zone without a sample)
- **Local Zones**: Sample and settings for specific key/velocity ranges

**Generators**: Sound parameters
- `keyRange`: MIDI note range for this zone (e.g., "36-72")
- `velRange`: Velocity range (e.g., "0-127")
- `sample`: Sample name to use
- `initialFilterFc`: Filter frequency
- `attackVolEnv`: Envelope attack time
- Many other parameters (see SF2 specification)

### presets/ Directory
Each preset (MIDI program) is saved as a separate JSON file.
Filename format: `{bank:03d}-{preset:03d}_{name}.json`

**Preset**: Sounds selected by MIDI program change.
- `bank`: Bank number (0-127 for melodic instruments, 128 for percussion)
- `preset_number`: Preset number (0-127)
- `zones`: Combine multiple instruments to create one preset

## File Format Support
### SF2 (SoundFont 2)
- **Sample Format**: 16-bit or 24-bit PCM
- **Decompilation**: Samples are saved as FLAC files (lossless compression)
  - 16-bit and 24-bit samples are both supported
- **Compilation**: Audio files supported by `soundfile` (FLAC, WAV, etc.) are converted to PCM
  - The compiler automatically detects bit depth and handles 16-bit/24-bit appropriately
- **Stereo Handling**:
  - Decompilation: Stereo-linked samples are combined into a single stereo FLAC file
  - Compilation: Stereo FLAC files are automatically split into left/right channels
- **Version**: Defaults to 2.04

### SF3 (SoundFont 3)
- **Sample Format**: Ogg Vorbis (lossy compression)
- **Decompilation**: Vorbis samples are saved as OGG files (preserving original encoding); uncompressed PCM samples are saved as FLAC files
- **Compilation**:
  - Mono OGG/OGA files are used directly when `--gain` is `0.0` (no re-encoding required)
  - Specifying a non-zero `--gain` re-encodes existing OGG/OGA files (with a warning) so the gain is applied
  - Other audio formats supported by `soundfile` can be used and will be encoded to Ogg Vorbis
  - Encoding to Ogg Vorbis requires `ffmpeg-python` and FFmpeg
  - Quality can be controlled with `--quality` option (0.0-1.0, default: 0.8)
    - 0.0 = lowest quality (smallest file)
    - 1.0 = highest quality (largest file)
  - Sample gain can be controlled with `--gain` option (in dB, default: 0.0)
    - Use negative values to prevent peak clipping during Ogg Vorbis encoding
    - Example: `--gain -1` reduces volume by 1 dB
- **Stereo Handling**:
  - Decompilation: Stereo samples are saved as separate mono OGG files (`_L.ogg` and `_R.ogg`)
  - Compilation: Mono samples are used as-is; 2-channel stereo audio files (including stereo OGG/OGA) with `"sample_type": "stereo"` are split into separate mono Vorbis streams
- **Version**: Defaults to 3.01

The format is automatically detected during decompilation and determined by the output file extension during compilation.

## Limitations
- SF3 stereo samples are decompiled as separate mono files (not combined into stereo)
- SF3 compilation from non-OGG formats requires `ffmpeg-python` library and FFmpeg to be installed
- Only OGG files can be used for SF3 compilation without FFmpeg
- **Order preservation**: The original order of presets, instruments, and samples in the source SoundFont file is not preserved during decompilation and recompilation. Files are processed in alphabetical/sorted order.
- **Stereo sample naming**: When decompiling stereo samples, the tool may rename stereo pairs to create a common base name. The original individual left/right channel names may be modified during the decompilation process.

## Requirements
- Python 3.12 or higher
- Dependencies:
  - `soundfile`: For audio file I/O (required for all operations)
  - `numpy`: For numerical operations (required for all operations)
  - `ffmpeg-python`: For encoding non-OGG files to Ogg Vorbis (only required for SF3 compilation from non-OGG sources)

**Note:** FFmpeg must be installed on your system to use `ffmpeg-python` for Ogg Vorbis encoding.

See `pyproject.toml` for the complete dependency list.
