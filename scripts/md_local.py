"""Converts a file of molecular dynamics frames to a CSV table for autofit.

Each input is an sGDML `.npz` file with the arrays `R` (positions, frames x
atoms x 3), `F` (forces, the same shape) and `z` (atomic numbers). The sGDML
coupled cluster files, MD17 and MD22 have this format, with the forces in
kcal/mol/A.

With more than one file, give each input as `MOLECULE,SOURCE=PATH`. The table
then starts with the columns `mol` and `src`. The source names the method
that calculated the forces. Forces from two methods differ, so a search on
a table with more than one source must know the source of a row.

`--weight SOURCE=WEIGHT` adds the column `w` after `src`, with the weight of
the source in each row. A source with no `--weight` has the weight 1. Give a
smaller weight to a source with a less accurate method, and give the column
to `autofit fit --weight-column w`.

To write a table for the search and a table for a test with no frame in
common, write the test table with `--offset 0.5` and `--without ROWS`, where
`ROWS` is the `--rows` of the table for the search. Repeat `--without` for
each table for the search.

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


def parse_input(text):
    """Returns the molecule, the source and the path of one input.

    The text is `MOLECULE,SOURCE=PATH`.
    """
    labels, _, path = text.partition("=")
    molecule, _, source = labels.partition(",")
    if not (molecule and source and path):
        raise argparse.ArgumentTypeError(f"expected MOLECULE,SOURCE=PATH, found '{text}'")
    return molecule, source, path


def parse_weight(text):
    """Returns the source and the weight of one `SOURCE=WEIGHT`."""
    source, _, weight = text.partition("=")
    try:
        value = float(weight)
    except ValueError:
        value = 0.0
    if not source or not value > 0.0:
        raise argparse.ArgumentTypeError(
            f"expected SOURCE=WEIGHT with a weight above 0, found '{text}'"
        )
    return source, weight


def spaced(count, wanted, offset):
    """Returns `wanted` indices of `count` frames at a constant interval.

    The interval covers the whole file. The first index is the part `offset`
    of the interval.
    """
    step = max(1, count // wanted)
    start = min(int(offset * step), step - 1)
    return range(start, count, step)[:wanted]


def frames_of(count, atoms, args):
    """Returns the indices of the frames that the table takes from one file."""
    wanted = args.frames if args.rows is None else max(1, args.rows // atoms)
    frames = spaced(count, wanted, args.offset)
    other = {
        frame for rows in args.without for frame in spaced(count, max(1, rows // atoms), 0.0)
    }
    return [frame for frame in frames if frame not in other]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("npz", nargs="+", help="a path, or MOLECULE,SOURCE=PATH for each file")
    parser.add_argument("-k", type=int, default=3, help="the number of neighbours (2 or more)")
    parser.add_argument("--frames", type=int, default=1000, help="the number of frames of a file")
    parser.add_argument(
        "--rows",
        type=int,
        help="the number of rows of a file; replaces --frames, so that each file has the same weight",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="the first frame, as a part (0 to 1) of the interval between two frames",
    )
    parser.add_argument(
        "--without",
        type=int,
        action="append",
        default=[],
        metavar="ROWS",
        help="leave out the frames that a table with `--rows ROWS` and no offset takes "
        "(repeat for several tables)",
    )
    parser.add_argument(
        "--weight",
        type=parse_weight,
        action="append",
        default=[],
        metavar="SOURCE=WEIGHT",
        help="the weight of the rows of a source; adds the column `w` (repeat for several)",
    )
    parser.add_argument(
        "--all-components",
        action="store_true",
        help="write the constant components of the unit vectors too",
    )
    args = parser.parse_args()

    labelled = any("=" in text for text in args.npz)
    inputs = [parse_input(text) if labelled else (None, None, text) for text in args.npz]

    out = csv.writer(sys.stdout, lineterminator="\n")
    header = [
        name
        for n in range(1, args.k + 1)
        for name in [f"el{n}", f"r{n}"]
        + [f"{c}{n}" for c in components(n, args.all_components)]
    ]
    if args.weight and not labelled:
        parser.error("--weight needs each input as MOLECULE,SOURCE=PATH")
    weights = dict(args.weight)
    unknown = sorted(set(weights) - {source for _, source, _ in inputs})
    if unknown:
        parser.error(f"--weight names a source that no input has: {', '.join(unknown)}")
    labels = (["mol", "src"] if labelled else []) + (["w"] if weights else [])
    out.writerow(labels + ["frame", "i", "el0"] + header + ["f1", "f2", "f3"])
    for molecule, source, path in inputs:
        data = np.load(path, allow_pickle=False)
        symbols = [SYMBOLS[int(z)] for z in data["z"]]
        positions, forces = data["R"], data["F"]
        prefix = ([molecule, source] if labelled else []) + (
            [weights.get(source, "1")] if weights else []
        )
        for frame in frames_of(len(positions), len(symbols), args):
            out.writerows(
                prefix + row
                for row in rows(
                    positions[frame], forces[frame], symbols, frame, args.k, args.all_components
                )
            )


if __name__ == "__main__":
    main()
