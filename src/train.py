import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (BATCH_SIZE, LEARNING_RATE, MAX_EPOCHS, MODEL_DIR,
                     PATIENCE, RANDOM_SEED, WEIGHT_DECAY)
from .models import make_model


def seed_everything(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tensor_dataset(X, y):
    return TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                         torch.as_tensor(y, dtype=torch.long))


def train_one(activation, data, seed=RANDOM_SEED, device=None,
              max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Train one model with validation early stopping; return model and history."""
    seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_model(activation, input_dim=data.X_fit.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(_tensor_dataset(data.X_fit, data.y_fit),
                        batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    X_val = torch.as_tensor(data.X_val, dtype=torch.float32, device=device)
    y_val = torch.as_tensor(data.y_val, dtype=torch.long, device=device)

    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sum, count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(yb)
            count += len(yb)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        history["train_loss"].append(train_sum / max(count, 1))
        history["val_loss"].append(val_loss)
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {**history, "best_epoch": best_epoch,
                   "best_val_loss": best_loss, "epochs_run": len(history["train_loss"]),
                   "seed": seed, "activation": activation}


def train_all(data, activations=("relu", "swish", "tanh"), seed=RANDOM_SEED,
              output_dir=MODEL_DIR):
    models, histories = {}, {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for activation in activations:
        model, history = train_one(activation, data, seed=seed)
        models[activation] = model
        histories[activation] = history
        torch.save({"state_dict": model.state_dict(),
                    "activation": activation, "seed": seed,
                    "best_epoch": history["best_epoch"]},
                   output_dir / f"mlp_{activation}.pt")
    return models, histories
