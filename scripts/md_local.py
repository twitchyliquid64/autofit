"""Converts files of molecular structures with forces to a CSV table for autofit.

The script reads these formats. It finds the format from the content of the
file. The table has the forces in kcal/mol/A for each format.

- sGDML: a `.npz` file with the arrays `R` (positions, frames x atoms x 3),
  `F` (forces, the same shape) and `z` (atomic numbers). The sGDML coupled
  cluster files, MD17 and MD22 have this format, with the forces in
  kcal/mol/A. Each frame has the same atoms.
- PhysNet: a `.npz` file with the arrays `N`, `Z`, `R` and `F`, with the
  forces in eV/A. The solvated protein fragments have this format.
- QCell: an HDF5 file with one group `mol_...` for each structure, with the
  forces in eV/A (lipids, sugars, nucleic acids, ions in water).
- SO3LR: an HDF5 file with one group for each molecule and, in it, one group
  for each conformation, with the forces in eV/A (the SPICE dipeptides and
  DES15k at the PBE0+MBD level).
- GEMS: an SQLite `.db` file with one row for each structure, with the
  forces in eV/A (the protein fragments and crambin).

`scripts/md_fetch.py` downloads the files. A structure of a file is a frame.
The frames of a file other than sGDML can have different atoms.

With more than one file, give each input as `MOLECULE,SOURCE=PATH`. The table
then starts with the columns `mol` and `src`. The source names the method
that calculated the forces. Forces from two methods differ, so a search on
a table with more than one source must know the source of a row.

`--weight SOURCE=WEIGHT` adds the column `w` after `src`, with the weight of
the source in each row. A source with no `--weight` has the weight 1. Give a
smaller weight to a source with a less accurate method, and give the column
to `autofit fit --weight-column w`.

The table takes frames at a constant interval, so that it covers the whole
file. `--rows` gives the number of rows of a file. The number of frames is
then the number of rows divided by the mean number of atoms of a frame, so
the number of rows is approximate for a file with different structures.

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

Each row has `k` neighbours, because autofit needs the same columns in each
row. `--small` selects what the script does with a frame that has fewer than
`k + 1` atoms:

- `pad`: the row has the neighbours that the frame has. Each other neighbour
  has the element `X`, the distance 100 and the unit vector 0. A slot sum
  with a factor `ux`, `uy` or `uz` is then 0 for such a neighbour.
- `skip`: the table has no row of the frame.

With no `--small`, such a frame is an error. The table never has a row for a
frame with fewer than 3 atoms, or for a self atom on one line with its two
nearest neighbours: these have no local frame.

Run with: uv run --no-project --with numpy --with h5py python -I scripts/md_local.py ...
"""

import argparse
import csv
import sqlite3
import sys

import numpy as np

# The symbol of each element, at the index of its atomic number.
SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr "
    "Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"
).split()

# The components of the unit vector that are constant, for each neighbour.
CONSTANT = {1: {"ux", "uy", "uz"}, 2: {"uz"}}

# One eV in kcal/mol.
EV = 23.060548

# The element and the distance of a neighbour that the frame does not have.
PAD_ELEMENT = "X"
PAD_DISTANCE = 100.0

# The smallest length of axis 2 before it becomes a unit vector. Below it,
# the self atom and its two nearest neighbours are on one line.
MIN_AXIS = 1e-6

# The number of frames that give the mean number of atoms of a file.
MEAN_SAMPLE = 256


class Frames:
    """The frames of one file.

    `count` is the number of frames. `read(index)` returns the atomic
    numbers, the positions in A and the forces in kcal/mol/A of one frame.
    """

    def __init__(self, count, read):
        self.count = count
        self.read = read

    def mean_atoms(self):
        """Returns the mean number of atoms of a frame, from a sample of the frames."""
        step = max(1, self.count // MEAN_SAMPLE)
        return float(np.mean([len(self.read(n)[0]) for n in range(0, self.count, step)]))


def sgdml_frames(data):
    """Returns the frames of an sGDML file. Each frame has the same atoms."""
    z, positions, forces = data["z"], data["R"], data["F"]
    return Frames(len(positions), lambda n: (z, positions[n], forces[n]))


def physnet_frames(data):
    """Returns the frames of a PhysNet file. The arrays have zeros after the last atom."""
    atoms, z, positions, forces = data["N"], data["Z"], data["R"], data["F"]
    return Frames(
        len(atoms),
        lambda n: (z[n, : atoms[n]], positions[n, : atoms[n]], forces[n, : atoms[n]] * EV),
    )


def hdf5_frames(path):
    """Returns the frames of a QCell file or of an SO3LR file."""
    # Only the HDF5 formats need h5py.
    import h5py

    file = h5py.File(path, "r")
    if any(name.startswith("mol_") for name in file):
        groups = [file[name] for name in sorted(file) if name.startswith("mol_")]
        names = ("atomic_numbers", "positions", "total_forces")
    else:
        groups = [file[molecule][name] for molecule in file for name in file[molecule]]
        names = ("atNUM", "atXYZ", "totFOR")
    return Frames(
        len(groups),
        lambda n: (
            groups[n][names[0]][()],
            groups[n][names[1]][()],
            groups[n][names[2]][()] * EV,
        ),
    )


def gems_frames(path):
    """Returns the frames of a GEMS database. The identifiers of the rows start at 0."""
    cursor = sqlite3.connect(f"file:{path}?mode=ro", uri=True).cursor()
    (count,) = cursor.execute("SELECT count(*) FROM data").fetchone()

    def read(n):
        z, positions, forces = cursor.execute(
            "SELECT Z, R, F FROM data WHERE id = ?", (n,)
        ).fetchone()
        return (
            np.frombuffer(z, dtype="<i4"),
            np.frombuffer(positions, dtype="<f4").reshape(-1, 3),
            np.frombuffer(forces, dtype="<f4").reshape(-1, 3) * EV,
        )

    return Frames(count, read)


def frames_in(path):
    """Returns the frames of the file at `path`. The content gives the format."""
    with open(path, "rb") as file:
        start = file.read(16)
    if start.startswith(b"SQLite format 3"):
        return gems_frames(path)
    if start.startswith(b"\x89HDF"):
        return hdf5_frames(path)
    data = np.load(path, allow_pickle=False)
    return physnet_frames(data) if "N" in data else sgdml_frames(data)


def components(n, all_components):
    """Returns the unit vector components that the table has for neighbour `n`."""
    constant = set() if all_components else CONSTANT.get(n, set())
    return [c for c in ("ux", "uy", "uz") if c not in constant]


def decimals(values):
    """Returns the texts of an array of numbers, with 6 decimal places."""
    # Adding 0 to the rounded value changes a negative zero to zero.
    return np.char.mod("%.6f", np.round(values, 6) + 0.0)


def rows(positions, forces, symbols, frame, k, all_components):
    """Returns one row for each atom of one frame that has a local frame.

    A frame with fewer than `k + 1` atoms gets padded neighbours. The frame
    has 3 atoms or more.
    """
    atoms = len(symbols)
    found = min(k, atoms - 1)
    positions = np.asarray(positions, dtype=float)
    # `delta[i, j]` is the vector from atom `i` to atom `j`.
    delta = positions[None, :, :] - positions[:, None, :]
    dist = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1, kind="stable")[:, :found]
    r = np.take_along_axis(dist, order, axis=1)
    unit = np.take_along_axis(delta, order[:, :, None], axis=1) / r[:, :, None]
    axis1 = unit[:, 0]
    axis2 = unit[:, 1] - np.sum(unit[:, 1] * axis1, axis=1, keepdims=True) * axis1
    length = np.linalg.norm(axis2, axis=1, keepdims=True)
    # A length of 0 gives no row, so the division by 1 has no effect.
    axis2 = axis2 / np.where(length > MIN_AXIS, length, 1.0)
    axes = np.stack([axis1, axis2, np.cross(axis1, axis2)], axis=1)
    local = decimals(np.einsum("nkc,nac->nka", unit, axes))
    r = decimals(r)
    force = decimals(np.einsum("nac,nc->na", axes, np.asarray(forces, dtype=float)))
    kept = [c in components(n, all_components) for n in (1, 2) for c in ("ux", "uy", "uz")]
    pad = [
        value
        for n in range(found + 1, k + 1)
        for value in [PAD_ELEMENT, f"{PAD_DISTANCE:.6f}"]
        + ["0.000000"] * len(components(n, all_components))
    ]
    return [
        [frame, i, symbols[i]]
        + [
            value
            for n in range(found)
            for value in [symbols[order[i, n]], r[i, n]]
            + [u for c, u in enumerate(local[i, n]) if n >= 2 or kept[3 * n + c]]
        ]
        + pad
        + list(force[i])
        for i in range(atoms)
        if length[i, 0] > MIN_AXIS
    ]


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
    """Returns the indices of the frames that the table takes from one file.

    `atoms` is the mean number of atoms of a frame.
    """
    wanted = args.frames if args.rows is None else max(1, int(args.rows / atoms))
    frames = spaced(count, wanted, args.offset)
    other = {
        frame
        for rows in args.without
        for frame in spaced(count, max(1, int(rows / atoms)), 0.0)
    }
    return [frame for frame in frames if frame not in other]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="a path, or MOLECULE,SOURCE=PATH for each file")
    parser.add_argument("-k", type=int, default=3, help="the number of neighbours (2 or more)")
    parser.add_argument("--frames", type=int, default=1000, help="the number of frames of a file")
    parser.add_argument(
        "--rows",
        type=int,
        help="the approximate number of rows of a file; replaces --frames, so that each file "
        "has the same weight",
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
    parser.add_argument(
        "--small",
        choices=["pad", "skip"],
        help="what to do with a frame that has fewer than k + 1 atoms; an error if not given",
    )
    args = parser.parse_args()
    if args.k < 2:
        parser.error("-k must be 2 or more")

    labelled = any("=" in value for value in args.files)
    inputs = [parse_input(value) if labelled else (None, None, value) for value in args.files]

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
        frames = frames_in(path)
        prefix = ([molecule, source] if labelled else []) + (
            [weights.get(source, "1")] if weights else []
        )
        for frame in frames_of(frames.count, frames.mean_atoms(), args):
            z, positions, forces = frames.read(frame)
            if len(z) <= args.k and args.small is None:
                sys.exit(
                    f"{path}: frame {frame} has {len(z)} atoms, too few for {args.k} "
                    "neighbours; give --small pad or --small skip"
                )
            if len(z) < 3 or (len(z) <= args.k and args.small == "skip"):
                continue
            symbols = [SYMBOLS[int(n)] for n in z]
            out.writerows(
                prefix + row
                for row in rows(positions, forces, symbols, frame, args.k, args.all_components)
            )


if __name__ == "__main__":
    main()
