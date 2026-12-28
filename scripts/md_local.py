"""Converts a file of molecular dynamics frames to a CSV table for autofit.

The input is an sGDML `.npz` file with the arrays `R` (positions, frames x
atoms x 3), `F` (forces, the same shape) and `z` (atomic numbers).

Each row of the table describes one atom in one frame: the self atom. The
row gives the force on the self atom in a local frame of three unit axes.
The neighbours of the self atom are the other atoms, nearest first, by the
distance in the frame of the row.

- Axis 1 points from the self atom to neighbour 1.
- Axis 2 is the direction to neighbour 2 with the part along axis 1 removed.
- Axis 3 is the cross product of axis 1 and axis 2.

The output columns `f1`, `f2` and `f3` are the components of the force along
the axes. They do not change when the frame rotates.

The input columns are the element of the self atom (`el0`) and, for each of
the `k` nearest neighbours `N`: the element (`elN`), the distance to the self
atom (`rN`) and the components of the unit vector from the self atom to the
neighbour along the axes (`uxN`, `uyN`, `uzN`). The table leaves out the
components that are constant: `ux1`, `uy1`, `uz1` and `uz2`. With
`--all-components` the table has them, so that each neighbour has the same
columns. `autofit fit --slots el,r,ux,uy,uz` needs this.

Run with: uv run --no-project --with numpy python -I scripts/md_local.py ...
"""

import argparse
import csv
import sys

import numpy as np

SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}

# The components of the unit vector that are constant, for each neighbour.
CONSTANT = {1: {"ux", "uy", "uz"}, 2: {"uz"}}


def components(n, all_components):
    """Returns the unit vector components that the table has for neighbour `n`."""
    constant = set() if all_components else CONSTANT.get(n, set())
    return [c for c in ("ux", "uy", "uz") if c not in constant]


def rows(positions, forces, symbols, frame, k, all_components):
    """Yields one row for each atom in one frame."""
    for i, symbol in enumerate(symbols):
        delta = np.delete(positions, i, axis=0) - positions[i]
        others = np.delete(np.arange(len(symbols)), i)
        dist = np.linalg.norm(delta, axis=1)
        order = np.argsort(dist)[:k]
        unit = delta[order] / dist[order, None]
        axis1 = unit[0]
        axis2 = unit[1] - (unit[1] @ axis1) * axis1
        axis2 /= np.linalg.norm(axis2)
        axes = np.stack([axis1, axis2, np.cross(axis1, axis2)])
        local = unit @ axes.T
        neighbours = [
            value
            for n, (atom, r, u) in enumerate(zip(others[order], dist[order], local), start=1)
            for value in [symbols[atom], f"{r:.6f}"]
            + [
                # Adding 0 to the rounded value changes a negative zero to zero.
                f"{round(x, 6) + 0.0:.6f}"
                for c, x in zip(("ux", "uy", "uz"), u)
                if c in components(n, all_components)
            ]
        ]
        yield [frame, i, symbol] + neighbours + [f"{f:.6f}" for f in axes @ forces[i]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("npz")
    parser.add_argument("-k", type=int, default=3, help="the number of neighbours (2 or more)")
    parser.add_argument("--frames", type=int, default=1000, help="the number of frames")
    parser.add_argument(
        "--all-components",
        action="store_true",
        help="write the constant components of the unit vectors too",
    )
    args = parser.parse_args()

    data = np.load(args.npz, allow_pickle=False)
    symbols = [SYMBOLS[int(z)] for z in data["z"]]
    # Take frames at a constant interval, so that the table covers the whole file.
    step = max(1, len(data["R"]) // args.frames)

    out = csv.writer(sys.stdout, lineterminator="\n")
    header = [
        name
        for n in range(1, args.k + 1)
        for name in [f"el{n}", f"r{n}"]
        + [f"{c}{n}" for c in components(n, args.all_components)]
    ]
    out.writerow(["frame", "i", "el0"] + header + ["f1", "f2", "f3"])
    for frame in range(0, len(data["R"]), step)[: args.frames]:
        out.writerows(
            rows(data["R"][frame], data["F"][frame], symbols, frame, args.k, args.all_components)
        )


if __name__ == "__main__":
    main()
