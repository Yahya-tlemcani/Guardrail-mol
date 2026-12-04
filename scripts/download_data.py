"""Download and verify the original Chemical VAE CSV."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/the-matter-lab/chemical_vae/main/"
    "models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
)


def main() -> None:
    """Verify the corpus and save it locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--input", type=Path, help="Verify a previously downloaded copy")
    parser.add_argument("--output", type=Path, default=Path("data/zinc250k.csv"))
    args = parser.parse_args()
    if args.fast:
        print("Fast mode uses the built-in smoke corpus.")
        return
    if args.input is None:
        with urlopen(URL, timeout=120) as response:
            payload = response.read()
    else:
        payload = args.input.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if (
        len(payload) != 22_606_589
        or checksum != "35e3f1a52b1badc0697e373d73a18ad773f415936ff992f4c6baa2e067b3e6ae"
    ):
        raise ValueError("Unexpected ZINC size or CSV header")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".part")
    temporary.write_bytes(payload)
    temporary.replace(args.output)
    print(f"{args.output}: {len(payload)} bytes, SHA-256 {checksum}")


if __name__ == "__main__":
    main()
