# train.py — CNN architecture + optimizer + training loop.
#
# ███ THIS IS THE FILE YOU EDIT. ███
# Change the model, the optimizer, the LR schedule, batch size, augmentation,
# regularization — anything inside this file. Then run `uv run train.py`, read
# the RESULT line / metrics.json, and keep or revert the change.
#
# Hard rules (see program.md):
#   - Do not edit prepare.py or score.py.
#   - Never load or look at the test set. Optimize val_err only.
#   - Keep TIME_BUDGET_S fixed so runs stay comparable.

import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from prepare import get_splits, evaluate

# ---- fixed experiment budget (do not change — keeps iterations comparable) ----
TIME_BUDGET_S = 30        # wall-clock seconds for training, excluding data load
SEED = 0

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)


# ============================ EDITABLE: model ============================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.c2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.c3 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.fc = nn.Linear(256 * 3 * 3, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.c1(x))), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.bn2(self.c2(x))), 2)   # 14 -> 7
        x = F.max_pool2d(F.relu(self.bn3(self.c3(x))), 2)   # 7 -> 3
        return self.fc(x.flatten(1))
# ========================================================================


def main():
    train_labeled, val, _ = get_splits()          # note: test is intentionally ignored
    # add random rotation augmentation to training data only
    train_labeled.dataset.transform = transforms.Compose([
        transforms.RandomAffine(degrees=15),
        transforms.ToTensor(),
    ])
    loader = torch.utils.data.DataLoader(train_labeled, batch_size=128, shuffle=True)

    model = CNN().to(device)

    # ========================= EDITABLE: optimizer =========================
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # =======================================================================

    start = time.time()
    steps = 0
    model.train()
    while time.time() - start < TIME_BUDGET_S:
        for x, y in loader:
            if time.time() - start >= TIME_BUDGET_S:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            loss.backward()
            opt.step()

            steps += 1

    val_err = evaluate(model, val, device)
    result = {
        "val_err": round(val_err, 4),
        "val_acc": round(1 - val_err, 4),
        "steps": steps,
        "time_budget_s": TIME_BUDGET_S,
    }
    with open("metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(model.state_dict(), "model.pt")

    # The contract the agent reads each iteration:
    print(f"RESULT val_err={val_err:.4f} val_acc={1 - val_err:.4f} steps={steps}")


if __name__ == "__main__":
    main()
