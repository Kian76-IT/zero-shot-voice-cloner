from pathlib import Path

import numpy as np

from src.preprocessing.pipeline import PreprocessingPipeline


def main():
    audio_path = Path(
        "datasets/raw/libritts/train-clean-100/"
        "2911/15045/2911_15045_000006_000000.wav"
    )

    pipeline = PreprocessingPipeline()

    features = pipeline.process(
        audio_path=audio_path,
        utt_id="2911_15045_000006_000000",
        speaker_id="2911",
    )

    print("\n" + "=" * 60)
    print("PIPELINE VALIDATION")
    print("=" * 60)

    for name in ["content", "mel", "f0", "speaker"]:
        value = features[name]

        print(
            f"{name:10s} | "
            f"shape={str(value.shape):15s} | "
            f"dtype={value.dtype} | "
            f"finite={np.isfinite(value).all()}"
        )

    # Pastikan jumlah frame sama.
    assert features["content"].shape[0] == features["mel"].shape[1]
    assert features["f0"].shape[0] == features["mel"].shape[1]

    # Simpan cache percobaan, bukan cache dataset utama.
    output_path = Path(
        "outputs/preprocessing/pipeline_sample.npz"
    )

    pipeline.save_cache(
        features=features,
        output_path=output_path,
    )

    # Periksa hasil penyimpanan.
    with np.load(output_path, allow_pickle=False) as data:
        print("\nSaved NPZ contents:")

        for key in data.files:
            print(
                f"{key:10s} | "
                f"shape={data[key].shape} | "
                f"dtype={data[key].dtype}"
            )

    print("\nPipeline test completed successfully.")


if __name__ == "__main__":
    main()