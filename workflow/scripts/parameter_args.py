"""Print ``--parameters`` arguments (one token per line) in plotting order.

Order: ``cosmo.fNL``, the other cosmological parameters (in the order given on
the command line), then the bias parameters present in the stored matrix,
``b_g[i]`` before ``b_bbh[i]`` and each by bin index.
"""

import argparse
import re

import h5py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", help="HDF5 Fisher/covariance file with a `row` dataset."
    )
    parser.add_argument(
        "--cosmo", nargs="+", required=True, help="Cosmological parameters."
    )
    args = parser.parse_args()

    with h5py.File(args.file) as handle:
        stored = [
            name.decode() if isinstance(name, bytes) else name
            for name in handle["row"][()]
        ]

    cosmo = sorted(args.cosmo, key=lambda name: name != "cosmo.fNL")
    cosmo = [name for name in cosmo if name in stored]

    def bias_key(name: str) -> tuple[int, int]:
        prefix, index = re.fullmatch(r"b_(g|bbh)\[(\d+)\]", name).groups()
        return (prefix != "g", int(index))

    biases = sorted(
        (n for n in stored if re.fullmatch(r"b_(g|bbh)\[\d+\]", n)), key=bias_key
    )
    for name in [*cosmo, *biases]:
        print("--parameters")
        print(name)


if __name__ == "__main__":
    main()
