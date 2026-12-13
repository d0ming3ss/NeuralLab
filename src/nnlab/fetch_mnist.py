"""Command-line entry point: download the four MNIST files and verify them.

    python -m nnlab.fetch_mnist [--dir DIR] [--quiet]

Downloads from MIRROR over HTTPS into DIR (default data/mnist/raw). Each file is
written to a temporary name, checked against its size and SHA-256
(`nnlab.data.mnist.MNIST_LAYOUT`) and only then renamed into place. A file that
is already present and verified is kept; a present file that does not verify is
reported and never overwritten.

Importing this module downloads nothing; only `main()` does, and only
`python -m nnlab.fetch_mnist` calls it.

Exit codes: 0 all files present and verified, 1 internal error, 2 usage,
3 a download or verification failed.
"""

import argparse
import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Final

MIRROR: Final = "https://ossci-datasets.s3.amazonaws.com/mnist/"
TIMEOUT_S: Final = 60
EXIT_OK: Final = 0
EXIT_INTERNAL: Final = 1
EXIT_USAGE: Final = 2
EXIT_FAILED: Final = 3

Opener = Callable[[str], BinaryIO]


def _open_https(url: str) -> BinaryIO:
    if not url.startswith("https://"):
        raise ValueError("only HTTPS downloads are allowed")
    return urllib.request.urlopen(url, timeout=TIMEOUT_S)  # noqa: S310 (fixed HTTPS URL)


def fetch(directory: Path, *, opener: Opener = _open_https, say=print) -> list[str]:
    """Download missing files into `directory`; returns the problems (empty when all verify)."""
    from nnlab.data.mnist import MNIST_LAYOUT, file_sha256

    directory.mkdir(parents=True, exist_ok=True)
    problems = []
    for spec in MNIST_LAYOUT.files:
        target = directory / spec.name
        if target.exists():
            if target.is_file() and target.stat().st_size == spec.size \
                    and file_sha256(target) == spec.sha256:
                say(f"ok        {spec.name} (already present, verified)")
            else:
                problems.append(f"{spec.name} exists but does not verify; move it away and retry")
            continue
        fd, temp_name = tempfile.mkstemp(prefix=f".{spec.name}.", dir=directory)
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as out, opener(MIRROR + spec.name) as response:
                received = 0
                while block := response.read(1 << 20):
                    received += len(block)
                    if received > spec.size:
                        break
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            if temp.stat().st_size != spec.size or file_sha256(temp) != spec.sha256:
                problems.append(f"{spec.name}: downloaded data does not match the expected "
                                "size and SHA-256; nothing was kept")
                continue
            os.replace(temp, target)
            say(f"fetched   {spec.name} ({spec.size} bytes, SHA-256 verified)")
        except OSError as error:
            problems.append(f"{spec.name}: download failed: {type(error).__name__}")
        finally:
            temp.unlink(missing_ok=True)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nnlab.fetch_mnist",
                                     description="Download and verify the MNIST files.")
    parser.add_argument("--dir", default=str(Path("data") / "mnist" / "raw"), metavar="DIR",
                        help="target directory (default: data/mnist/raw)")
    parser.add_argument("--quiet", action="store_true", help="print only problems")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return int(exit_.code or 0) and EXIT_USAGE
    say = (lambda text: None) if args.quiet else print
    try:
        problems = fetch(Path(args.dir), say=say)
    except Exception as error:
        print(f"error: internal error: {type(error).__name__}", file=sys.stderr)
        return EXIT_INTERNAL
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return EXIT_FAILED if problems else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
