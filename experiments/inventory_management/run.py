"""Check imports by default. Use --train for full reproduction."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from runner import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent.name)
