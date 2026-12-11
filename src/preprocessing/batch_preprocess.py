
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.preprocessing.pipeline import PreprocessingPipeline


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = PROJECT_ROOT / "datasets" / "metadata"

# Actual downloaded WAV directory.
AUDIO_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "libritts"
)

# New cache directory.
# Original datasets/cache is NOT modified.
CACHE_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "cache_speechbrain"
)

SPLITS = {
    "train": "train_manifest.json",
    "dev": "dev_manifest.json",
    "test": "test_manifest.json",
}


# ============================================================
# LOGGING
# ============================================================

LOG_DIR = PROJECT_ROOT / "outputs" / "preprocessing"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "batch_preprocessing.log"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# PATH HANDLING
# ============================================================

def resolve_audio_path(wav_path: str) -> Path:
    """
    Convert manifest path into local audio path.

    Manifest example:
        datasets\\libritts\\train-clean-100\\2911\\15045\\file.wav

    Local path:
        datasets/raw/libritts/train-clean-100/2911/15045/file.wav
    """

    normalized_path = wav_path.replace("\\", "/")

    parts = Path(normalized_path).parts

    if not parts:
        raise ValueError(
            f"Invalid wav_path in manifest: {wav_path}"
        )

    # Remove 'datasets/' prefix.
    if parts[0] == "datasets":
        parts = parts[1:]

    # Remove 'libritts/' prefix because AUDIO_ROOT already ends there.
    if parts and parts[0] == "libritts":
        parts = parts[1:]

    if not parts:
        raise ValueError(
            f"Invalid relative audio path: {wav_path}"
        )

    return AUDIO_ROOT.joinpath(*parts)


# ============================================================
# CACHE PATH
# ============================================================

def get_cache_path(
    split: str,
    speaker_id: str,
    chapter_id: str,
    utt_id: str,
) -> Path:
    """
    Cache hierarchy:

        cache_new/
            train/
                speaker_id/
                    chapter_id/
                        utt_id.npz
            dev/
            test/
    """

    return (
        CACHE_ROOT
        / split
        / str(speaker_id)
        / str(chapter_id)
        / f"{utt_id}.npz"
    )


# ============================================================
# MANIFEST
# ============================================================

def load_manifest(filename: str) -> list:
    manifest_path = MANIFEST_DIR / filename

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            f"Manifest must contain a list: {manifest_path}"
        )

    required_fields = {
        "utt_id",
        "speaker_id",
        "chapter_id",
        "wav_path",
    }

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Record {index} is not a dictionary."
            )

        missing = required_fields - set(record.keys())

        if missing:
            raise ValueError(
                f"Record {index} missing fields: {sorted(missing)}"
            )

    return records


# ============================================================
# VALIDATE EXISTING CACHE
# ============================================================

def is_valid_cache(
    cache_path: Path,
    utt_id: str,
    speaker_id: str,
) -> bool:
    """
    Check whether an existing cache is safe to skip.

    Checks:
        - Required NPZ keys
        - Expected dimensions
        - Matching utterance and speaker IDs
        - Finite numerical values
        - Consistent frame counts
    """

    if not cache_path.is_file():
        return False

    try:
        with np.load(
            cache_path,
            allow_pickle=False,
        ) as data:

            required_keys = {
                "mel",
                "content",
                "f0",
                "speaker",
                "utt_id",
                "speaker_id",
            }

            if not required_keys.issubset(data.files):
                return False

            mel = data["mel"]
            content = data["content"]
            f0 = data["f0"]
            speaker = data["speaker"]

            saved_utt_id = str(data["utt_id"].item())
            saved_speaker_id = str(data["speaker_id"].item())

            if saved_utt_id != str(utt_id):
                return False

            if saved_speaker_id != str(speaker_id):
                return False

            if mel.ndim != 2 or mel.shape[0] != 80:
                return False

            if content.ndim != 2 or content.shape[1] != 768:
                return False

            if f0.ndim != 2 or f0.shape[1] != 2:
                return False

            if speaker.shape != (512,):
                return False

            target_frames = mel.shape[1]

            if content.shape[0] != target_frames:
                return False

            if f0.shape[0] != target_frames:
                return False

            for array in (mel, content, f0, speaker):
                if not np.isfinite(array).all():
                    return False

        return True

    except Exception:
        return False


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(
    pipeline: PreprocessingPipeline,
    split: str,
    manifest_filename: str,
) -> tuple[int, int, int]:

    records = load_manifest(manifest_filename)

    print("\n" + "=" * 65)
    print(f"PROCESSING SPLIT: {split.upper()}")
    print("=" * 65)
    print(f"Total records: {len(records)}")

    success = 0
    skipped = 0
    failed = 0

    progress = tqdm(
        records,
        desc=f"Preprocessing {split}",
        unit="audio",
    )

    for record in progress:

        utt_id = str(record["utt_id"])
        speaker_id = str(record["speaker_id"])
        chapter_id = str(record["chapter_id"])

        try:
            audio_path = resolve_audio_path(
                record["wav_path"]
            )

            output_path = get_cache_path(
                split=split,
                speaker_id=speaker_id,
                chapter_id=chapter_id,
                utt_id=utt_id,
            )

            # ------------------------------------------------
            # Skip only if the existing cache is valid.
            # ------------------------------------------------

            if is_valid_cache(
                cache_path=output_path,
                utt_id=utt_id,
                speaker_id=speaker_id,
            ):
                skipped += 1
                progress.set_postfix(
                    success=success,
                    skipped=skipped,
                    failed=failed,
                )
                continue

            # ------------------------------------------------
            # Check original audio.
            # ------------------------------------------------

            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio not found: {audio_path}"
                )

            # ------------------------------------------------
            # Extract all features.
            # ------------------------------------------------

            features = pipeline.process(
                audio_path=audio_path,
                utt_id=utt_id,
                speaker_id=speaker_id,
                verbose=False,
            )

            # ------------------------------------------------
            # Save new cache.
            # ------------------------------------------------

            pipeline.save_cache(
                features=features,
                output_path=output_path,
                verbose=False,
            )

            success += 1

        except Exception as error:

            failed += 1

            error_message = (
                f"FAILED | utt_id={utt_id} | "
                f"audio={record.get('wav_path')} | "
                f"error={repr(error)}"
            )

            logger.exception(error_message)

            tqdm.write(error_message)

        progress.set_postfix(
            success=success,
            skipped=skipped,
            failed=failed,
        )

    print("\nSplit summary:")
    print(f"Successful : {success}")
    print(f"Skipped    : {skipped}")
    print(f"Failed     : {failed}")

    logger.info(
        "SPLIT=%s SUCCESS=%d SKIPPED=%d FAILED=%d",
        split,
        success,
        skipped,
        failed,
    )

    return success, skipped, failed


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BATCH PREPROCESSING")
    print("=" * 65)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Audio root   : {AUDIO_ROOT}")
    print(f"Cache output : {CACHE_ROOT}")
    print(f"Log file     : {LOG_FILE}")

    # --------------------------------------------------------
    # Check required directories and manifests.
    # --------------------------------------------------------

    if not AUDIO_ROOT.is_dir():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_ROOT}"
        )

    for filename in SPLITS.values():
        manifest_path = MANIFEST_DIR / filename

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

    CACHE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Initialize models once.
    # --------------------------------------------------------

    print("\nInitializing preprocessing pipeline...")

    pipeline = PreprocessingPipeline()

    total_success = 0
    total_skipped = 0
    total_failed = 0

    # --------------------------------------------------------
    # Process train, dev, and test.
    # --------------------------------------------------------

    for split, manifest_filename in SPLITS.items():

        success, skipped, failed = process_split(
            pipeline=pipeline,
            split=split,
            manifest_filename=manifest_filename,
        )

        total_success += success
        total_skipped += skipped
        total_failed += failed

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BATCH PREPROCESSING COMPLETED")
    print("=" * 65)

    print(f"Total successful : {total_success}")
    print(f"Total skipped    : {total_skipped}")
    print(f"Total failed     : {total_failed}")

    print(f"\nCache directory: {CACHE_ROOT}")
    print(f"Log file: {LOG_FILE}")

    logger.info(
        "ALL SPLITS COMPLETED | SUCCESS=%d SKIPPED=%d FAILED=%d",
        total_success,
        total_skipped,
        total_failed,
    )


if __name__ == "__main__":
    main()
