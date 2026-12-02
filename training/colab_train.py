#!/usr/bin/env python3
"""One-shot Colab/CPU pipeline: download cats, build fields, train, export.

Upload this repository (or at least `training/`, `data/` and `public/`) to the
VM, then run from the repository root:

    python training/colab_train.py

On a T4 it uses CUDA automatically; on CPU it is still only a couple of
minutes because the GAN lives in PCA coefficient space.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

data_path = ROOT / "data" / "cats64.npz"
if not data_path.exists():
    print("building data/cats64.npz …")
    subprocess.run(
        [sys.executable, "training/prepare_data.py", "--out", str(data_path)],
        check=True,
    )

print("training the coefficient GAN …")
subprocess.run(
    [
        sys.executable,
        "training/train_pca_gan.py",
        "--activation",
        "relu",
        "--rank-sdf",
        "24",
        "--rank-colour",
        "10",
        "--warmup",
        "1200",
        "--steps",
        "2500",
        "--out",
        "public/models",
    ],
    check=True,
)

print("done. Download public/models/catgan.json and public/models/catgan.bin")
