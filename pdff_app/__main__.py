import argparse
import sys
from pathlib import Path


def main():
    root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="本機超音波 PDFF 研究介面")
    parser.add_argument("--models-dir", type=Path, default=root / "models")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    from .ui import run

    return run(args.models_dir.resolve(), args.device)


if __name__ == "__main__":
    raise SystemExit(main())
