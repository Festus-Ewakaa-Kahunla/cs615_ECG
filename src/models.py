"""The three architectures under comparison, matched to a common parameter budget.

All take a 12 x 1000 ECG (12 leads, 10 s at 100 Hz) and emit 5 logits, one per
diagnostic superclass. Logits (not probabilities) are returned so training can use
BCEWithLogitsLoss, which is numerically stable and accepts per-class pos_weight for
the class imbalance.

Fairness: each model exposes a width knob so all three can be tuned to ~the same
parameter count. Only the architecture differs; the head and the loss are identical.
"""
import math

import torch
from torch import nn

NUM_LEADS = 12
NUM_CLASSES = 5


class CnnModel(nn.Module):
    """1-D CNN over time: local waveform morphology (QRS shape, ST elevation).

    Stacked conv blocks with stride-2 pooling, so the receptive field grows
    geometrically; global average pooling makes the head length-agnostic.
    """

    def __init__(self, width=64, numBlocks=5, maxChannels=256, dropout=0.3, numLeads=NUM_LEADS):
        super().__init__()
        blocks = []
        inChannels = numLeads
        channels = width
        for _ in range(numBlocks):
            blocks += [
                nn.Conv1d(inChannels, channels, kernel_size=7, padding=3),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=7, padding=3),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            inChannels = channels
            channels = min(channels * 2, maxChannels)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(inChannels, NUM_CLASSES))

    def forward(self, x):                      
        h = self.features(x)
        h = self.pool(h).squeeze(-1)
        return self.head(h)


class RnnModel(nn.Module):
    """Bidirectional LSTM over time: rhythm and long-range dependencies.

    A short strided conv stem downsamples 1000 -> 125 steps first. Without it the
    LSTM must backprop through 1000 steps, which is slow and unstable (the
    vanishing-gradient problem); this is standard practice for raw ECG and is
    applied to the RNN and Transformer alike so neither is disadvantaged.
    """

    def __init__(self, hiddenSize=128, numLayers=2, stemWidth=64, dropout=0.3, numLeads=NUM_LEADS):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(numLeads, stemWidth, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(stemWidth), nn.ReLU(),
            nn.Conv1d(stemWidth, stemWidth, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(stemWidth), nn.ReLU(),
            nn.Conv1d(stemWidth, stemWidth, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(stemWidth), nn.ReLU(),
        )
        self.rnn = nn.LSTM(stemWidth, hiddenSize, num_layers=numLayers,
                           batch_first=True, bidirectional=True,
                           dropout=dropout if numLayers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hiddenSize, NUM_CLASSES))

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)      
        out, _ = self.rnn(h)
        return self.head(out.mean(dim=1))     


class PositionalEncoding(nn.Module):
    """Sinusoidal position codes: self-attention is order-agnostic without them."""

    def __init__(self, dModel, maxLen=512):
        super().__init__()
        pe = torch.zeros(maxLen, dModel)
        position = torch.arange(maxLen, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(torch.arange(0, dModel, 2).float() * (-math.log(10000.0) / dModel))
        pe[:, 0::2] = torch.sin(position * divisor)
        pe[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerModel(nn.Module):
    """Small Transformer encoder over time patches: every step attends to every other.

    Uses the same conv stem as the RNN (1000 -> 125 tokens), keeping the tokenization
    identical so the comparison isolates recurrence vs self-attention.
    """

    def __init__(self, dModel=128, numHeads=4, numLayers=3, feedForward=256, dropout=0.3, numLeads=NUM_LEADS):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(numLeads, dModel, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(dModel), nn.ReLU(),
            nn.Conv1d(dModel, dModel, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(dModel), nn.ReLU(),
            nn.Conv1d(dModel, dModel, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(dModel), nn.ReLU(),
        )
        self.positional = PositionalEncoding(dModel)
        layer = nn.TransformerEncoderLayer(
            d_model=dModel, nhead=numHeads, dim_feedforward=feedForward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=numLayers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dModel, NUM_CLASSES))

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        h = self.positional(h)
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


def countParameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Configurations tuned to a common ~1.0M parameter budget so the comparison measures
# architecture, not capacity. Widths were swept until all three landed within ~3%:
#   cnn 1,001,349 | rnn 971,141 | transformer 993,765
PARAM_BUDGET = 1_000_000

def buildModel(name, numLeads=NUM_LEADS, dropout=0.3):
    if name == "cnn":
        return CnnModel(width=56, numBlocks=5, maxChannels=144, dropout=dropout, numLeads=numLeads)
    if name == "rnn":
        return RnnModel(hiddenSize=160, numLayers=2, stemWidth=64, dropout=dropout, numLeads=numLeads)
    if name == "transformer":
        return TransformerModel(dModel=160, numHeads=4, numLayers=3, feedForward=320,
                                dropout=dropout, numLeads=numLeads)
    raise ValueError(f"unknown model: {name}")


MODEL_NAMES = ["cnn", "rnn", "transformer"]


if __name__ == "__main__":
    x = torch.randn(4, NUM_LEADS, 1000)
    print(f"{'model':<13} {'params':>10}  output shape")
    for name in MODEL_NAMES:
        model = buildModel(name)
        model.eval()
        with torch.no_grad():
            y = model(x)
        print(f"{name:<13} {countParameters(model):>10,}  {tuple(y.shape)}")
