"""
PersonaClassifier — MLP that assigns a banking persona to a user.

Personas
--------
  0  SOLE_PROPRIETOR       — small biz, frequent payments
  1  BUSINESS_PROFESSIONAL — reports, analytics, complex transactions
  2  STARTER_CORPORATE     — onboarding flows, basic operations
  3  ACCOUNTANT            — ledger, batch, reporting

Input
-----
  A fixed-size feature vector per user produced by
  BehaviorPreprocessor.build_user_vectors():
    • normalised page visit frequency (|page_vocab| dims)
    • normalised action frequency    (|action_vocab| dims)
    • hour-of-day distribution       (24 dims)
    • day-of-week distribution       (7 dims)

Architecture
------------
  Linear → BatchNorm → ReLU → Dropout
  Linear → BatchNorm → ReLU → Dropout
  Linear → (NUM_PERSONAS logits)

Persona-seeded training
-----------------------
  When real labelled data is scarce (or absent, as in the POC), the
  `build_seeded_dataset()` helper generates synthetic feature vectors
  from the persona matrices defined in personas/persona_matrices.py.
  These seed examples are mixed with any real labelled data.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from personas.persona_matrices import PERSONAS, PERSONA_NAMES, ALL_PAGES, ALL_ACTION_IDS


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

class PersonaClassifier(nn.Module):
    """
    MLP classifier: user feature vector → persona probabilities.

    Parameters
    ----------
    input_dim   : size of the user feature vector
    hidden_dim  : width of hidden layers
    num_personas: number of persona classes
    dropout     : dropout probability
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_personas: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim // 2, num_personas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : FloatTensor (batch, input_dim)

        Returns
        -------
        logits : FloatTensor (batch, num_personas)
        """
        return self.net(x)

    def predict_persona(
        self,
        x: torch.Tensor,
    ) -> list[dict]:
        """
        Run inference and return persona assignments with confidence scores.

        Returns
        -------
        List of dicts: {'persona': str, 'confidence': float, 'probabilities': dict}
        """
        self.eval()
        with torch.no_grad():
            logits = self(x)
            probs = F.softmax(logits, dim=-1)

        results = []
        for i in range(x.size(0)):
            probs_i = probs[i].cpu().tolist()
            best_idx = int(probs[i].argmax())
            results.append({
                "persona": PERSONA_NAMES[best_idx],
                "confidence": round(probs_i[best_idx], 4),
                "probabilities": {
                    name: round(probs_i[j], 4)
                    for j, name in enumerate(PERSONA_NAMES)
                },
            })
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Seeded synthetic dataset builder
# ──────────────────────────────────────────────────────────────────────────────

def build_seeded_dataset(
    page_vocab,
    action_vocab,
    samples_per_persona: int = 200,
    noise_std: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic labelled dataset from persona matrices.

    For each persona, creates `samples_per_persona` feature vectors by:
      1. Starting from the persona's defined page/action weights.
      2. Adding Gaussian noise (std=noise_std) to simulate variation.
      3. Re-normalising so each block (pages, actions, hours, days) sums to 1.

    Parameters
    ----------
    page_vocab           : fitted Vocab from BehaviorPreprocessor
    action_vocab         : fitted Vocab from BehaviorPreprocessor
    samples_per_persona  : number of synthetic users per persona
    noise_std            : noise level (higher = more inter-user variation)

    Returns
    -------
    X : np.ndarray (total_samples, feature_dim)
    y : np.ndarray (total_samples,)  integer class labels
    """
    rng = np.random.default_rng(seed)
    page_size = len(page_vocab)
    action_size = len(action_vocab)
    feature_dim = page_size + action_size + 24 + 7

    X_list, y_list = [], []

    for persona in PERSONAS.values():
        for _ in range(samples_per_persona):
            # ── Page frequencies ──
            page_vec = np.zeros(page_size, dtype=np.float32)
            for page_name, weight in persona.page_weights.items():
                idx = page_vocab.encode(page_name)
                if idx > 0:  # skip PAD/UNK
                    page_vec[idx] = weight

            # ── Action frequencies ──
            action_vec = np.zeros(action_size, dtype=np.float32)
            for action_name, weight in persona.action_weights.items():
                idx = action_vocab.encode(action_name)
                if idx > 0:
                    action_vec[idx] = weight

            # ── Hour distribution (Gaussian around preferred hours) ──
            hour_vec = np.zeros(24, dtype=np.float32)
            for h in persona.preferred_hours:
                hour_vec[h % 24] += 1.0
            hour_vec += rng.normal(0, 0.1, 24).clip(0)

            # ── Day-of-week (uniform slight bias toward weekdays) ──
            dow_vec = np.ones(7, dtype=np.float32)
            dow_vec[:5] *= 1.5  # Mon–Fri heavier

            # Add noise to all blocks
            page_vec   = (page_vec + rng.normal(0, noise_std, page_size).clip(0)).clip(0)
            action_vec = (action_vec + rng.normal(0, noise_std, action_size).clip(0)).clip(0)

            # Normalise each block
            def _norm(arr):
                s = arr.sum()
                return arr / s if s > 0 else arr

            vec = np.concatenate([
                _norm(page_vec),
                _norm(action_vec),
                _norm(hour_vec),
                _norm(dow_vec),
            ]).astype(np.float32)

            X_list.append(vec)
            y_list.append(persona.label)

    return np.array(X_list), np.array(y_list, dtype=np.int64)


# ──────────────────────────────────────────────────────────────────────────────
# Training helper
# ──────────────────────────────────────────────────────────────────────────────

def train_persona_classifier(
    model: PersonaClassifier,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    """Training loop for PersonaClassifier. Returns loss history."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    dataset = torch.utils.data.TensorDataset(X_train.to(device), y_train.to(device))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X_batch.size(0)

        avg_train = total_loss / len(dataset)
        history["train_loss"].append(avg_train)
        scheduler.step()

        if X_val is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val.to(device))
                val_loss = criterion(val_logits, y_val.to(device)).item()
                val_pred = val_logits.argmax(dim=-1)
                val_acc = (val_pred == y_val.to(device)).float().mean().item()
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            print(f"Epoch {epoch:3d}/{epochs} | train={avg_train:.4f} | val={val_loss:.4f} | val_acc={val_acc:.2%}")
        else:
            print(f"Epoch {epoch:3d}/{epochs} | train={avg_train:.4f}")

    return history
