"""Run using each isolated interpreter without importing USD native extensions."""
from importlib.metadata import version
from pathlib import Path
import sys


def check(lock):
    for pin in Path(lock).read_text().splitlines():
        package,wanted=pin.split("==")
        got=version(package)
        if got!=wanted:
            raise RuntimeError(f"expected {pin}, found {got}")


if __name__=="__main__":
    check(sys.argv[1])
