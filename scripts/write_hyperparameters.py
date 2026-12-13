"""Write hyperparameters-setting.yaml from the code (run after changing the design)."""
from pathlib import Path

import yaml

from regabl.hyperparameters import HEADER, describe

PATH = Path(__file__).resolve().parents[1] / "hyperparameters-setting.yaml"


def main():
    text = HEADER + yaml.safe_dump(describe(), sort_keys=False, allow_unicode=True, width=100)
    PATH.write_text(text, encoding="utf-8")
    print(f"written {PATH}")


if __name__ == "__main__":
    main()
