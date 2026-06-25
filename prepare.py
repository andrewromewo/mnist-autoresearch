# prepare.py — data preparation + the official evaluation metric.
#
# ███ FROZEN FILE — agents must NOT modify this. ███
# It defines the dataset, the train/val split, the sealed test set, and the
# scoring function. Editing it would invalidate the experiment (you'd be
# changing the ruler instead of the thing being measured).
#
# Regime: FEW-LABELS MNIST. Only N_LABELED training examples are exposed, so
# data efficiency (augmentation, regularization, smart inits) actually matters.

import torch
import torchvision
from torchvision import transforms

SEED = 0
DATA_DIR = "./data"
N_LABELED = 1000      # how many labeled training examples the agent gets
N_VAL = 5000          # validation set used by the loop
# Test set is the full 10k MNIST test split — sealed, only score.py touches it.


def _raw():
    tf = transforms.ToTensor()
    train = torchvision.datasets.MNIST(DATA_DIR, train=True,  download=True, transform=tf)
    test  = torchvision.datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    return train, test


def get_splits():
    """Deterministic splits.

    Returns (train_labeled, val, test):
      - train_labeled: N_LABELED examples  (the agent trains on these)
      - val:           N_VAL examples      (the agent optimizes this error)
      - test:          full 10k test split (SEALED — do not use in train.py)
    """
    g = torch.Generator().manual_seed(SEED)
    full_train, test = _raw()

    # Carve val off first, then take the labeled subset from what remains.
    n_rest = len(full_train) - N_VAL
    rest, val = torch.utils.data.random_split(full_train, [n_rest, N_VAL], generator=g)

    g2 = torch.Generator().manual_seed(SEED + 1)
    perm = torch.randperm(len(rest), generator=g2)[:N_LABELED]
    train_labeled = torch.utils.data.Subset(rest, perm.tolist())

    return train_labeled, val, test


@torch.no_grad()
def evaluate(model, dataset, device, batch=1000):
    """The official metric. Returns error rate in [0, 1] (lower is better)."""
    was_training = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch)
    wrong = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        wrong += (pred != y).sum().item()
        total += y.numel()
    if was_training:
        model.train()
    return wrong / total


if __name__ == "__main__":
    tr, va, te = get_splits()
    print(f"Prepared MNIST (few-labels regime):")
    print(f"  train_labeled = {len(tr)}  val = {len(va)}  test(sealed) = {len(te)}")
