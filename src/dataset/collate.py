
import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    """
    Menggabungkan beberapa sample menjadi satu batch.

    Input setiap sample:
        content : (T, 768)
        mel     : (80, T)
        f0      : (T, 2)
        speaker : (512,)

    Output:
        content : (B, Tmax, 768)
        mel     : (B, 80, Tmax)
        f0      : (B, Tmax, 2)
        speaker : (B, 512)
        lengths : (B,)
        mask    : (B, Tmax)
    """

    if not batch:
        raise ValueError("Received an empty batch.")

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    contents = [sample["content"] for sample in batch]
    mels = [sample["mel"].transpose(0, 1) for sample in batch]
    f0s = [sample["f0"] for sample in batch]
    speakers = [sample["speaker"] for sample in batch]

    # --------------------------------------------------------
    # Validate dimensions and temporal lengths
    # --------------------------------------------------------

    for index, sample in enumerate(batch):

        content = sample["content"]
        mel = sample["mel"]
        f0 = sample["f0"]
        speaker = sample["speaker"]

        if content.ndim != 2 or content.shape[1] != 768:
            raise ValueError(
                f"Invalid content shape at sample {index}: "
                f"{tuple(content.shape)}"
            )

        if mel.ndim != 2 or mel.shape[0] != 80:
            raise ValueError(
                f"Invalid mel shape at sample {index}: "
                f"{tuple(mel.shape)}"
            )

        if f0.ndim != 2 or f0.shape[1] != 2:
            raise ValueError(
                f"Invalid F0 shape at sample {index}: "
                f"{tuple(f0.shape)}"
            )

        if speaker.shape != (512,):
            raise ValueError(
                f"Invalid speaker shape at sample {index}: "
                f"{tuple(speaker.shape)}"
            )

        frames = mel.shape[1]

        if content.shape[0] != frames or f0.shape[0] != frames:
            raise ValueError(
                f"Temporal length mismatch at sample {index}."
            )

    # --------------------------------------------------------
    # Get original sequence lengths
    # --------------------------------------------------------

    lengths = torch.tensor(
        [sample["mel"].shape[1] for sample in batch],
        dtype=torch.long,
    )

    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

    # Content: (B, Tmax, 768)
    content_batch = pad_sequence(
        contents,
        batch_first=True,
        padding_value=0.0,
    )

    # Mel before padding: (T, 80)
    # Mel after padding and transpose: (B, 80, Tmax)
    mel_batch = pad_sequence(
        mels,
        batch_first=True,
        padding_value=0.0,
    ).transpose(1, 2).contiguous()

    # F0: (B, Tmax, 2)
    f0_batch = pad_sequence(
        f0s,
        batch_first=True,
        padding_value=0.0,
    )

    # Speaker: (B, 512)
    speaker_batch = torch.stack(
        speakers,
        dim=0,
    )

    # --------------------------------------------------------
    # Create valid-frame mask
    # --------------------------------------------------------

    max_frames = int(lengths.max().item())

    mask = (
        torch.arange(max_frames).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    # --------------------------------------------------------
    # Return batch
    # --------------------------------------------------------

    return {
        "content": content_batch,
        "mel": mel_batch,
        "f0": f0_batch,
        "speaker": speaker_batch,
        "lengths": lengths,
        "mask": mask,
        "utt_id": [sample["utt_id"] for sample in batch],
        "speaker_id": [sample["speaker_id"] for sample in batch],
    }
