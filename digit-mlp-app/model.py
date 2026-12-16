from torch import nn


def buat_model():
    """MLP 64 -> 64 -> 32 -> 10, sama dengan arsitektur pada Tugas Part 3."""
    return nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 10),  # softmax dipakai saat prediksi
    )
