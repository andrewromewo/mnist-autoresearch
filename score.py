# score.py — FINAL evaluation on the sealed test set.
#
# ███ FROZEN FILE — agents must NOT modify or run this during the loop. ███
# Run it ONCE, by a human, after the research loop is finished, to report the
# honest generalization number. It loads the architecture the agent settled on
# (CNN in train.py) plus the saved weights (model.pt) and scores the test set.
#
#   uv run score.py

import torch

from prepare import get_splits, evaluate
from train import CNN  # uses whatever architecture the agent ended on

device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    _, _, test = get_splits()
    model = CNN().to(device)
    model.load_state_dict(torch.load("model.pt", map_location=device))
    test_err = evaluate(model, test, device)
    print(f"FINAL test_err={test_err:.4f} test_acc={1 - test_err:.4f}")


if __name__ == "__main__":
    main()
