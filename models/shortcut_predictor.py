"""
ShortcutPredictor — LSTM-based model for predicting the top-K next pages.

Architecture
------------
  Input per time-step (6 features):
    page_id (int), event_type (int), action_id (int),
    day_of_week (int), day_of_month (int), hour_of_day (int)

  Embedding layer  → projects each feature into a dense vector
  LSTM             → captures sequential patterns
  Day-context MLP  → encodes current day-of-week + day-of-month as a bias
  Projection       → linear layer to page vocabulary size
  Softmax          → top-K prediction

The "day-aware" aspect is achieved by concatenating a learned day-of-week and
day-of-month embedding to the LSTM's final hidden state before the output
projection. This lets the model weight shortcuts differently on payday vs
mid-month, for example.

Usage (manual POC run)
----------------------
  See run_shortcut_predictor.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShortcutPredictor(nn.Module):
    """
    LSTM model that predicts the next banking page a user will visit.

    Parameters
    ----------
    page_vocab_size      : number of unique page IDs (including PAD/UNK)
    event_type_vocab_size: number of unique event types
    action_vocab_size    : number of unique action IDs
    embed_dim            : dimension for each categorical embedding
    lstm_hidden          : LSTM hidden state size
    lstm_layers          : number of stacked LSTM layers
    dropout              : dropout probability
    """

    def __init__(
        self,
        page_vocab_size: int,
        event_type_vocab_size: int,
        action_vocab_size: int,
        embed_dim: int = 32,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.page_embed       = nn.Embedding(page_vocab_size,       embed_dim, padding_idx=0)
        self.event_type_embed = nn.Embedding(event_type_vocab_size, embed_dim, padding_idx=0)
        self.action_embed     = nn.Embedding(action_vocab_size,     embed_dim, padding_idx=0)

        # Numeric temporal features: day_of_week (7), day_of_month (31), hour (24)
        # We embed them as scalars normalised to [0,1] — no embedding table needed.
        # Combined input dim = 3 * embed_dim (page + event_type + action) + 3 scalars
        temporal_dim = 3  # day_of_week, day_of_month, hour_of_day normalised
        lstm_input_dim = 3 * embed_dim + temporal_dim

        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Day context: separate MLP that takes the *current* day features
        # (last time-step's day_of_week + day_of_month) and produces a bias.
        self.day_context = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, lstm_hidden),
        )

        self.dropout = nn.Dropout(dropout)

        self.output_proj = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, page_vocab_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : LongTensor of shape (batch, seq_len, 6)
            Feature order: [page_id, event_type, action_id, day_of_week, day_of_month, hour]

        Returns
        -------
        logits : FloatTensor of shape (batch, page_vocab_size)
        """
        page_ids    = x[:, :, 0].long()
        event_types = x[:, :, 1].long()
        action_ids  = x[:, :, 2].long()
        # Normalise temporal features to [0, 1]
        dow   = x[:, :, 3].float() / 7.0          # day of week
        dom   = x[:, :, 4].float() / 31.0          # day of month
        hour  = x[:, :, 5].float() / 23.0          # hour of day

        page_emb  = self.page_embed(page_ids)       # (B, T, E)
        event_emb = self.event_type_embed(event_types)
        action_emb = self.action_embed(action_ids)

        # Concatenate embeddings + temporal scalars along feature axis
        temporal = torch.stack([dow, dom, hour], dim=-1)    # (B, T, 3)
        lstm_in = torch.cat([page_emb, event_emb, action_emb, temporal], dim=-1)  # (B, T, E*3+3)

        out, (h_n, _) = self.lstm(lstm_in)
        # Use last-layer final hidden state
        h_last = h_n[-1]                            # (B, lstm_hidden)
        h_last = self.dropout(h_last)

        # Day context from the last time-step
        last_dow = x[:, -1, 3].float() / 7.0       # (B,)
        last_dom = x[:, -1, 4].float() / 31.0
        day_feat = torch.stack([last_dow, last_dom], dim=-1)  # (B, 2)
        day_bias = self.day_context(day_feat)       # (B, lstm_hidden)

        combined = torch.cat([h_last, day_bias], dim=-1)  # (B, 2*lstm_hidden)
        logits = self.output_proj(combined)         # (B, page_vocab_size)
        return logits

    def predict_top_k(
        self,
        x: torch.Tensor,
        page_vocab,
        k: int = 5,
    ) -> list[list[tuple[str, float]]]:
        """
        Convenience method: run forward pass and return top-K page names with probabilities.

        Parameters
        ----------
        x          : (batch, seq_len, 6) input tensor
        page_vocab : Vocab instance from BehaviorPreprocessor
        k          : number of top shortcuts to return

        Returns
        -------
        List (one per batch item) of lists of (page_name, probability) tuples.
        """
        self.eval()
        with torch.no_grad():
            logits = self(x)
            probs = F.softmax(logits, dim=-1)
            top_probs, top_idx = probs.topk(k, dim=-1)

        results = []
        for i in range(x.size(0)):
            shortcuts = [
                (page_vocab.decode(top_idx[i, j].item()), round(top_probs[i, j].item(), 4))
                for j in range(k)
            ]
            results.append(shortcuts)
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Training helper
# ──────────────────────────────────────────────────────────────────────────────

def train_shortcut_predictor(
    model: ShortcutPredictor,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    """
    Simple training loop for the ShortcutPredictor.

    Returns a history dict with 'train_loss' and (optional) 'val_loss' lists.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD pages

    dataset = torch.utils.data.TensorDataset(X_train.to(device), y_train.to(device))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * X_batch.size(0)

        avg_train = total_loss / len(dataset)
        history["train_loss"].append(avg_train)

        if X_val is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val.to(device))
                val_loss = criterion(val_logits, y_val.to(device)).item()
            history["val_loss"].append(val_loss)
            scheduler.step(val_loss)
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={avg_train:.4f} | val_loss={val_loss:.4f}")
        else:
            scheduler.step(avg_train)
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={avg_train:.4f}")

    return history
