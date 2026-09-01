import torch.nn as nn


class PirEmbed(nn.Module):
    """Lightweight k-mer embedding + 1D-CNN model for piRNA prediction."""

    def __init__(self, vocab_size, max_len, embed_dim=8, conv_channels=32,
                 kernel_size=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, conv_channels, kernel_size=kernel_size,
                               padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        pooled_len = max_len // 2
        self.fc1 = nn.Linear(conv_channels * pooled_len, 32)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(32, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = self.pool(self.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        h = self.dropout(self.relu(self.fc1(x)))
        return self.fc_out(h).squeeze(-1)


def build_model(vocab_size, max_len, embed_dim=8, conv_channels=32, kernel_size=5, dropout=0.3):
    return PirEmbed(vocab_size, max_len, embed_dim=embed_dim,
                     conv_channels=conv_channels, kernel_size=kernel_size, dropout=dropout)
