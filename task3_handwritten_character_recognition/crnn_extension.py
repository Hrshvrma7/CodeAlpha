from typing import List

import torch
import torch.nn as nn


class CRNN(nn.Module):

    def __init__(self, num_classes: int, rnn_hidden: int = 256):
        super().__init__()
        # num_classes should be: len(alphabet) + 1 (extra slot for the CTC "blank" token)

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 32x W -> 16 x W/2
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # -> 8 x W/4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # -> 4 x W/4 (pool height only, preserve width resolution)
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # -> 2 x W/4
            nn.Conv2d(512, 512, 2), nn.ReLU(inplace=True),  # -> 1 x W/4 - 1
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
        )

        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 32, W)
        features = self.cnn(x)                      # (batch, C, 1, T)
        features = features.squeeze(2)               # (batch, C, T)
        features = features.permute(2, 0, 1)          # (T, batch, C)  -- time-major for RNN/CTC

        rnn_out, _ = self.rnn(features)               # (T, batch, 2*hidden)
        logits = self.classifier(rnn_out)              # (T, batch, num_classes)
        return logits


def greedy_ctc_decode(logits: torch.Tensor, alphabet: List[str], blank_idx: int = 0) -> List[str]:
    preds = logits.argmax(dim=2)          # (T, batch)
    preds = preds.permute(1, 0).tolist()  # (batch, T)

    results = []
    for seq in preds:
        decoded_chars = []
        prev = None
        for idx in seq:
            if idx != blank_idx and idx != prev:
                # shift index to account for blank occupying slot `blank_idx`
                char_idx = idx if idx < blank_idx else idx - 1
                decoded_chars.append(alphabet[char_idx])
            prev = idx
        results.append("".join(decoded_chars))
    return results


if __name__ == "__main__":
    # Sanity check: forward pass with dummy data
    alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789 ")
    model = CRNN(num_classes=len(alphabet) + 1)
    dummy = torch.randn(4, 1, 32, 128)  # batch=4, 32px tall, 128px wide word images
    out = model(dummy)
    print("CRNN output shape (T, batch, num_classes):", out.shape)
    decoded = greedy_ctc_decode(out, alphabet)
    print("Greedy-decoded (untrained, gibberish expected):", decoded)
