"""Run one Stage 1 fit, or pass --all for a batch."""
import argparse
import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--all", action="store_true")
    mode, remaining = parser.parse_known_args()
    if mode.all:
        from stage1.run_all import main as run
    else:
        from stage1.fit import main as run
    run(remaining)


if __name__ == "__main__":
    main()
