"""Build the frozen canonical test-subject list shared by every experiment.

The legacy per-model test selection was ``train_subjects[split::4]`` (split=3),
truncated to the first ``data_len`` slices. We freeze that exact selection here as
an explicit, inspectable list of subject IDs so all models/experiments evaluate on
the identical set regardless of dataset class, glob order, or config drift.

Run once (from repo root):
    python -m experiments.common.build_subjects
Writes experiments/common/subjects_100.npy (list of subject-ID strings, e.g. '9000099_03').
"""
import os
import numpy as np

SPLIT = 3          # matches the historical default `split` used in the test branch
STRIDE = 4         # train_subjects[SPLIT::STRIDE]
N_SUBJECTS = 100   # canonical experiment size

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "subjects_100.npy")


def build():
    train = np.load(os.path.join(REPO, "labels", "split0", "train_subjects.npy"),
                    allow_pickle=True)
    selected = list(train[SPLIT::STRIDE][:N_SUBJECTS])
    assert len(selected) == N_SUBJECTS, \
        f"only {len(selected)} subjects available from train[{SPLIT}::{STRIDE}]"
    np.save(OUT, np.array(selected, dtype=object))
    return selected


if __name__ == "__main__":
    sel = build()
    print(f"wrote {OUT}")
    print(f"  {len(sel)} subjects, e.g. {sel[:3]} ... {sel[-2:]}")
