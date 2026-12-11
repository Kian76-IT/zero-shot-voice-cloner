import random
from collections import defaultdict

import numpy as np
import torch


class TargetSpeakerSampler:
    """
    Mengambil target speaker embedding dari speaker yang berbeda
    dengan source speaker.

    Embedding diambil dari cache preprocessing yang sudah ada.
    """

    def __init__(self, dataset, seed=42):
        self.dataset = dataset
        self.rng = random.Random(seed)

        self.records_by_speaker = defaultdict(list)

        for record in dataset.records:
            speaker_id = str(record["speaker_id"])
            self.records_by_speaker[speaker_id].append(record)

        self.speaker_ids = sorted(self.records_by_speaker.keys())

        if len(self.speaker_ids) < 2:
            raise ValueError(
                "TargetSpeakerSampler requires at least 2 speakers."
            )

        # Cache embedding per utterance di RAM.
        # Ukuran dataset train sekitar 14 MB untuk embedding 512-dim.
        self.embeddings_by_speaker = {}

        for speaker_id, records in self.records_by_speaker.items():
            embeddings = []

            for record in records:
                cache_path = dataset.get_cache_path(record)

                with np.load(cache_path, allow_pickle=False) as data:
                    embedding = np.asarray(
                        data["speaker"], dtype=np.float32
                    )

                if embedding.shape != (512,):
                    raise ValueError(
                        f"Invalid speaker embedding: "
                        f"{speaker_id}, {embedding.shape}"
                    )

                if not np.isfinite(embedding).all():
                    raise ValueError(
                        f"Non-finite speaker embedding: {speaker_id}"
                    )

                embeddings.append(embedding)

            self.embeddings_by_speaker[speaker_id] = np.stack(
                embeddings, axis=0
            )

        print("=" * 60)
        print("TARGET SPEAKER SAMPLER INITIALIZED")
        print("=" * 60)
        print(f"Split          : {dataset.split}")
        print(f"Unique speakers: {len(self.speaker_ids)}")
        print(
            f"Total embeddings: "
            f"{sum(len(v) for v in self.embeddings_by_speaker.values())}"
        )
        print("=" * 60)

    def sample(self, source_speaker_ids):
        """
        Args:
            source_speaker_ids: list[str], panjang B.

        Returns:
            target_embeddings: Tensor [B, 512]
            target_speaker_ids: list[str]
        """

        target_embeddings = []
        target_speaker_ids = []

        for source_id in source_speaker_ids:
            source_id = str(source_id)

            candidates = [
                speaker_id
                for speaker_id in self.speaker_ids
                if speaker_id != source_id
            ]

            if not candidates:
                raise RuntimeError(
                    f"No target speaker available for source {source_id}"
                )

            target_id = self.rng.choice(candidates)

            utterance_embeddings = self.embeddings_by_speaker[target_id]

            index = self.rng.randrange(len(utterance_embeddings))
            embedding = utterance_embeddings[index]

            target_embeddings.append(embedding)
            target_speaker_ids.append(target_id)

        result = torch.from_numpy(
            np.stack(target_embeddings, axis=0)
        ).float()

        return result, target_speaker_ids
