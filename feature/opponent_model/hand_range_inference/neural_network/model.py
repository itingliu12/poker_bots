# model.py
"""P(action | candidate holding, pre-action state): a small MLP over features.py."""

import torch
from torch import nn

from feature.opponent_model.hand_range_inference.common.features import INPUT_DIM, feature_spec

HIDDEN = 32
MASK_FILL = -1e9  # logit of an illegal action, used in training and inference alike


class ActionModel(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=HIDDEN, n_actions=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x, mask=None):
        """Logits [n, 4]. mask [n, 4] is True where the action is legal."""
        logits = self.net(x)
        return logits if mask is None else logits.masked_fill(~mask, MASK_FILL)


def save_checkpoint(path, model, **meta):
    """Weights plus the feature spec and anything in meta (counts, split, ...)."""
    torch.save(
        {"state_dict": model.state_dict(), "hidden": HIDDEN, "features": feature_spec(), "meta": meta},
        path,
    )


def load_checkpoint(path):
    """(model in eval mode, checkpoint dict). Refuses a checkpoint whose feature
    spec differs from the current code, since inference would silently differ."""
    ckpt = torch.load(path, weights_only=True)
    if ckpt["features"] != feature_spec():
        raise ValueError(f"{path} was trained with a different feature spec; retrain it")
    model = ActionModel(ckpt["features"]["input_dim"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
