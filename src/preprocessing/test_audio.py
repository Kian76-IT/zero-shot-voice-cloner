
from pathlib import Path

from src.preprocessing.audio import (
    load_audio,
    get_audio_info,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_AUDIO = (
    PROJECT_ROOT
    / "datasets/raw/libritts/train-clean-100"
    / "2911/15045/2911_15045_000006_000000.wav"
)


def main():
    print("=" * 60)
    print("AUDIO PREPROCESSING TEST")
    print("=" * 60)

    waveform, sample_rate = load_audio(
        audio_path=TEST_AUDIO,
        target_sample_rate=22050,
        expected_input_sample_rate=24000,
    )

    info = get_audio_info(
        waveform,
        sample_rate,
    )

    print(f"Audio path   : {TEST_AUDIO}")
    print(f"Sample rate  : {info['sample_rate']}")
    print(f"Num samples  : {info['num_samples']}")
    print(f"Duration     : {info['duration']:.4f} seconds")
    print(f"Peak         : {info['peak']:.6f}")
    print(f"RMS          : {info['rms']:.6f}")
    print(f"Shape        : {waveform.shape}")
    print(f"Dtype        : {waveform.dtype}")

    print("\nAudio preprocessing berhasil.")


if __name__ == "__main__":
    main()
