#!/usr/bin/env python3
"""Train the Python version of the MATLAB gait-authentication model.

Example:
    python train_gait_model.py --matlab-folder /path/to/GaitAuthentication_v3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gait_model import train_from_directory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matlab-folder", required=True, type=Path,
                        help="Unzipped GaitAuthentication_v3 folder")
    parser.add_argument("--output", type=Path, default=Path("model/gait_model.joblib"))
    args = parser.parse_args()

    model = train_from_directory(args.matlab_folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved Python gait model to {args.output.resolve()}")
    print("Enrolled users:", ", ".join(model.users))


if __name__ == "__main__":
    main()
