# Copyright (c) 2025 bakajikara
#
# This file is licensed under the MIT License (MIT).
# See the LICENSE file in the project root for the full license text.

"""
SoundFont Constants - Common constant definitions used in SoundFont files

Defines constants used by both the compiler and the decompiler.
"""

# Mapping from generator name to ID
# SF2 2.04 spec section 8.1.2 - Generator Enumerators
GENERATOR_IDS = {
    "startAddrsOffset": 0,
    "endAddrsOffset": 1,
    "startloopAddrsOffset": 2,
    "endloopAddrsOffset": 3,
    "startAddrsCoarseOffset": 4,
    "modLfoToPitch": 5,
    "vibLfoToPitch": 6,
    "modEnvToPitch": 7,
    "initialFilterFc": 8,
    "initialFilterQ": 9,
    "modLfoToFilterFc": 10,
    "modEnvToFilterFc": 11,
    "endAddrsCoarseOffset": 12,
    "modLfoToVolume": 13,
    "unused1": 14,
    "chorusEffectsSend": 15,
    "reverbEffectsSend": 16,
    "pan": 17,
    "unused2": 18,
    "unused3": 19,
    "unused4": 20,
    "delayModLFO": 21,
    "freqModLFO": 22,
    "delayVibLFO": 23,
    "freqVibLFO": 24,
    "delayModEnv": 25,
    "attackModEnv": 26,
    "holdModEnv": 27,
    "decayModEnv": 28,
    "sustainModEnv": 29,
    "releaseModEnv": 30,
    "keynumToModEnvHold": 31,
    "keynumToModEnvDecay": 32,
    "delayVolEnv": 33,
    "attackVolEnv": 34,
    "holdVolEnv": 35,
    "decayVolEnv": 36,
    "sustainVolEnv": 37,
    "releaseVolEnv": 38,
    "keynumToVolEnvHold": 39,
    "keynumToVolEnvDecay": 40,
    "instrument": 41,
    "reserved1": 42,
    "keyRange": 43,
    "velRange": 44,
    "startloopAddrsCoarseOffset": 45,
    "keynum": 46,
    "velocity": 47,
    "initialAttenuation": 48,
    "reserved2": 49,
    "endloopAddrsCoarseOffset": 50,
    "coarseTune": 51,
    "fineTune": 52,
    "sampleID": 53,
    "sampleModes": 54,
    "reserved3": 55,
    "scaleTuning": 56,
    "exclusiveClass": 57,
    "overridingRootKey": 58,
    "unused5": 59,
    "endOper": 60
}

# Reverse mapping from generator ID to name
GENERATOR_NAMES = {id_: name for name, id_ in GENERATOR_IDS.items()}

# Generator value type classifications
RANGE_GENERATOR_IDS = {43, 44}  # keyRange, velRange
UNSIGNED_GENERATOR_IDS = {41, 53, 54}  # instrument, sampleID, sampleModes

# Generators disallowed at preset or instrument level
PRESET_ILLEGAL_GENERATOR_IDS = {0, 1, 2, 3, 4, 12, 45, 46, 47, 50, 53, 54, 57, 58}
INSTRUMENT_ILLEGAL_GENERATOR_IDS = {41}

# SF2 / SF3 sample_type flags
SF_SAMPLETYPE_VORBIS = 0x0010  # Ogg Vorbis compression
SF_SAMPLETYPE_ROM = 0x8000     # ROM sample

# File format constants
# Supported audio and metadata file extensions
AUDIO_EXTENSIONS = (".flac", ".wav", ".ogg", ".oga", ".mp3")
RECOGNIZED_EXTENSIONS = frozenset({".json", *AUDIO_EXTENSIONS})
