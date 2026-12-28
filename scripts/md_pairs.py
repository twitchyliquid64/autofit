"""Converts a file of molecular dynamics frames to a CSV table for autofit.

The input is an sGDML `.npz` file with the arrays `R` (positions, frames x
atoms x 3), `F` (forces, the same shape) and `z` (atomic numbers).

Each row of the table describes one ordered pair of atoms in one frame: the
self atom `i` and the other atom `j`. The output column `fproj` is the force
on atom `i` along the unit vector from atom `i` to atom `j`. A positive value
pulls atom `i` toward atom `j`. The value does not change when the frame
rotates.

The input columns are the elements of the two atoms, the distance between
them, and the element and two distances for each of `k` extra atoms. With
`--cos`, each extra atom also has the column `coskN`: the cosine of the angle
at atom `i` between the directions to atom `j` and to the extra atom. The
extra atoms are the `k` atoms nearest to atom `i`, atom `j` excluded. The
option `--order` selects the order of the extra atoms in the columns:

- `frame`: nearest first, by the distance in the frame of the row.
- `mean`: nearest first, by the mean distance over all frames. One pair of
  atoms has the same extra atoms in every frame.
- `random`: the `k` nearest atoms in the frame, in a random order.

Run with: uv run --no-project --with numpy python -I scripts/md_pairs.py ...
"""

import argparse
import csv
import sys

import numpy as np

SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}


def extra_atoms(i, j, order_dist, k, rng):
    """Returns the extra atoms of the pair `(i, j)`, in the order of the columns."""
    nearest = sorted(
        (n for n in range(len(order_dist)) if n not in (i, j)),
        key=lambda n: order_dist[i, n],
    )[:k]
    return nearest if rng is None else [nearest[n] for n in rng.permutation(len(nearest))]


def rows(positions, forces, symbols, frame, pairs, k, mean_dist, rng, cos):
    """Yields one row for each selected ordered pair of atoms in one frame.

    The order of the extra atoms uses `mean_dist` if it is given, and the
    distances in the frame if not. A generator `rng` puts them in a random
    order.
    """
    delta = positions[None, :, :] - positions[:, None, :]
    dist = np.linalg.norm(delta, axis=2)
    order_dist = dist if mean_dist is None else mean_dist
    for i, j in pairs:
        f_proj = forces[i] @ delta[i, j] / dist[i, j]
        neighbours = [
            value
            for n in extra_atoms(i, j, order_dist, k, rng)
            for value in [symbols[n], f"{dist[i, n]:.6f}", f"{dist[j, n]:.6f}"]
            + ([f"{delta[i, j] @ delta[i, n] / (dist[i, j] * dist[i, n]):.6f}"] if cos else [])
        ]
        yield [frame, i, j, symbols[i], symbols[j], f"{dist[i, j]:.6f}"] + neighbours + [
            f"{f_proj:.6f}"
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("npz")
    parser.add_argument("-k", type=int, default=3, help="the number of extra atoms")
    parser.add_argument("--frames", type=int, default=100, help="the number of frames")
    parser.add_argument("--order", choices=["frame", "mean", "random"], default="frame")
    parser.add_argument("--cos", action="store_true", help="add the cosine columns")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the random order")
    parser.add_argument("--pair", help="keep only this pair of elements, for example O,H")
    parser.add_argument("--atoms", help="keep only this pair of atom indices, for example 0,1")
    parser.add_argument(
        "--max-mean-rij",
        type=float,
        help="keep only the pairs with a mean distance below this value, for example 1.7",
    )
    args = parser.parse_args()

    data = np.load(args.npz, allow_pickle=False)
    symbols = [SYMBOLS[int(z)] for z in data["z"]]
    element_pair = tuple(args.pair.split(",")) if args.pair else None
    atom_pair = tuple(int(n) for n in args.atoms.split(",")) if args.atoms else None
    mean_dist = np.linalg.norm(
        data["R"][:, None, :, :] - data["R"][:, :, None, :], axis=3
    ).mean(axis=0)
    atoms = range(len(symbols))
    pairs = [
        (i, j)
        for i in atoms
        for j in atoms
        if i != j
        and (element_pair is None or (symbols[i], symbols[j]) == element_pair)
        and (atom_pair is None or (i, j) == atom_pair)
        and (args.max_mean_rij is None or mean_dist[i, j] < args.max_mean_rij)
    ]
    rng = np.random.default_rng(args.seed) if args.order == "random" else None
    # Take frames at a constant interval, so that the table covers the whole file.
    step = max(1, len(data["R"]) // args.frames)

    out = csv.writer(sys.stdout, lineterminator="\n")
    header = [
        name
        for n in range(1, args.k + 1)
        for name in [f"elk{n}", f"rik{n}", f"rjk{n}"] + ([f"cosk{n}"] if args.cos else [])
    ]
    out.writerow(["frame", "i", "j", "eli", "elj", "rij"] + header + ["fproj"])
    for frame in range(0, len(data["R"]), step)[: args.frames]:
        out.writerows(
            rows(
                data["R"][frame],
                data["F"][frame],
                symbols,
                frame,
                pairs,
                args.k,
                mean_dist if args.order == "mean" else None,
                rng,
                args.cos,
            )
        )


if __name__ == "__main__":
    main()
