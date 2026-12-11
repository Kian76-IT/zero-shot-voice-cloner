
from pathlib import Path
import json
import numpy as np


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "cache"
    / "hubert-L9"
    / "train-clean-100"
)

METADATA_DIR = PROJECT_ROOT / "datasets" / "metadata"

MANIFEST_FILES = [
    METADATA_DIR / "train_manifest.json",
    METADATA_DIR / "dev_manifest.json",
    METADATA_DIR / "test_manifest.json",
]

REPORT_PATH = METADATA_DIR / "cache_audit_report.json"


# ============================================================
# EXPECTED FEATURE DIMENSIONS
# ============================================================

EXPECTED_CONTENT_DIM = 768
EXPECTED_MEL_BINS = 80
EXPECTED_F0_DIM = 2
EXPECTED_SPEAKER_DIM = 512

REQUIRED_KEYS = {
    "content",
    "mel",
    "f0",
    "speaker",
    "utt_id",
    "speaker_id",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_manifests():
    """Load train, dev, and test manifests."""

    records = []

    for manifest_path in MANIFEST_FILES:

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest tidak ditemukan: {manifest_path}"
            )

        with open(manifest_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        records.extend(data)

        print(
            f"Loaded {manifest_path.name}: "
            f"{len(data)} records"
        )

    return records


def get_scalar_string(array):
    """Convert a scalar NumPy value into a Python string."""

    value = np.asarray(array).item()

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    return str(value)


def get_cache_path(record):
    """Build cache path from manifest metadata."""

    speaker_id = str(record["speaker_id"])
    chapter_id = str(record["chapter_id"])
    utt_id = str(record["utt_id"])

    return CACHE_ROOT / speaker_id / chapter_id / f"{utt_id}.npz"


# ============================================================
# CACHE VALIDATION
# ============================================================

def validate_cache(cache_path, record):
    """
    Validate one NPZ cache.

    Returns:
        (True, None) if valid.
        (False, reason) if invalid.
    """

    try:

        with np.load(cache_path, allow_pickle=False) as data:

            # ------------------------------------------------
            # 1. Required keys
            # ------------------------------------------------

            available_keys = set(data.files)

            missing_keys = REQUIRED_KEYS - available_keys

            if missing_keys:
                return False, (
                    f"Missing keys: {sorted(missing_keys)}"
                )

            content = data["content"]
            mel = data["mel"]
            f0 = data["f0"]
            speaker = data["speaker"]

            cache_utt_id = get_scalar_string(data["utt_id"])
            cache_speaker_id = get_scalar_string(
                data["speaker_id"]
            )

            # ------------------------------------------------
            # 2. Expected dimensions
            # ------------------------------------------------

            if content.ndim != 2:
                return False, (
                    f"Invalid content shape: {content.shape}"
                )

            if content.shape[1] != EXPECTED_CONTENT_DIM:
                return False, (
                    f"Expected content dimension "
                    f"{EXPECTED_CONTENT_DIM}, got {content.shape}"
                )

            if mel.ndim != 2:
                return False, (
                    f"Invalid mel shape: {mel.shape}"
                )

            if mel.shape[0] != EXPECTED_MEL_BINS:
                return False, (
                    f"Expected mel bins {EXPECTED_MEL_BINS}, "
                    f"got {mel.shape}"
                )

            if f0.ndim != 2:
                return False, (
                    f"Invalid F0 shape: {f0.shape}"
                )

            if f0.shape[1] != EXPECTED_F0_DIM:
                return False, (
                    f"Expected F0 dimension {EXPECTED_F0_DIM}, "
                    f"got {f0.shape}"
                )

            if speaker.shape != (EXPECTED_SPEAKER_DIM,):
                return False, (
                    f"Invalid speaker shape: {speaker.shape}"
                )

            # ------------------------------------------------
            # 3. Temporal alignment
            # ------------------------------------------------

            content_frames = content.shape[0]
            mel_frames = mel.shape[1]
            f0_frames = f0.shape[0]

            if not (
                content_frames == mel_frames == f0_frames
            ):
                return False, (
                    "Frame mismatch: "
                    f"content={content_frames}, "
                    f"mel={mel_frames}, "
                    f"f0={f0_frames}"
                )

            # ------------------------------------------------
            # 4. Numeric and finite values
            # ------------------------------------------------

            arrays = {
                "content": content,
                "mel": mel,
                "f0": f0,
                "speaker": speaker,
            }

            for name, array in arrays.items():

                if not np.issubdtype(array.dtype, np.number):
                    return False, (
                        f"{name} is not numeric: {array.dtype}"
                    )

                if not np.isfinite(array).all():
                    return False, (
                        f"{name} contains NaN or Inf"
                    )

            # ------------------------------------------------
            # 5. Metadata consistency
            # ------------------------------------------------

            expected_utt_id = str(record["utt_id"])
            expected_speaker_id = str(record["speaker_id"])

            if cache_utt_id != expected_utt_id:
                return False, (
                    f"utt_id mismatch: "
                    f"{cache_utt_id} != {expected_utt_id}"
                )

            if cache_speaker_id != expected_speaker_id:
                return False, (
                    f"speaker_id mismatch: "
                    f"{cache_speaker_id} != "
                    f"{expected_speaker_id}"
                )

        return True, None

    except Exception as error:

        return False, (
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("=" * 60)
    print("ZERO-SHOT VOICE CONVERSION - CACHE AUDIT")
    print("=" * 60)

    records = load_manifests()

    valid = []
    missing = []
    invalid = []

    expected_paths = set()

    for index, record in enumerate(records, start=1):

        cache_path = get_cache_path(record)

        relative_path = str(
            cache_path.relative_to(CACHE_ROOT)
        )

        if relative_path in expected_paths:
            invalid.append({
                "path": relative_path,
                "reason": "Duplicate manifest entry",
            })
            continue

        expected_paths.add(relative_path)

        if not cache_path.exists():

            missing.append(relative_path)

            continue

        is_valid, reason = validate_cache(
            cache_path,
            record
        )

        if is_valid:

            valid.append(relative_path)

        else:

            invalid.append({
                "path": relative_path,
                "reason": reason,
            })

        if index % 500 == 0:

            print(
                f"Progress: {index}/{len(records)}"
            )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total = len(records)

    summary = {
        "total_manifest_records": total,
        "unique_expected_cache_paths": len(expected_paths),
        "valid_cache": len(valid),
        "missing_cache": len(missing),
        "invalid_cache": len(invalid),
        "valid_percentage": round(
            len(valid) / len(expected_paths) * 100, 2
        ) if expected_paths else 0,
        "missing_files": missing,
        "invalid_files": invalid,
    }

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # PRINT RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CACHE AUDIT SUMMARY")
    print("=" * 60)

    print(f"Total manifest records : {total}")
    print(f"Unique expected paths  : {len(expected_paths)}")
    print(f"Valid cache            : {len(valid)}")
    print(f"Missing cache          : {len(missing)}")
    print(f"Invalid cache          : {len(invalid)}")

    print(
        f"Valid percentage       : "
        f"{summary['valid_percentage']}%"
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if invalid:

        print("\nFirst 10 invalid caches:")

        for item in invalid[:10]:

            print(f"- {item['path']}")
            print(f"  Reason: {item['reason']}")

    print("\nCache audit selesai.")


if __name__ == "__main__":
    main()
