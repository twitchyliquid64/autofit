"""Downloads the files of molecular structures with forces for `md_local.py`.

Each file comes from a Zenodo record. The script writes the files to
`DIRECTORY/SET/FILE`, where the default directory is `data`, which git
ignores. A file that is complete stays. A file that is not complete
continues from its last byte.

The sets, with the method that calculated the forces:

- `qcell` (record 18385612, PBE0+MBD): lipids, sugars, nucleic acids, and
  ions in water. `qcell_dimers` is the same record with the dimers of
  DES370K (5.6 GB).
- `gems` (record 10720941, PBE0+MBD): general protein fragments, fragments
  of crambin, and structures of the peptides AcAla15NMe and AcAla15LysH+.
- `so3lr` (record 14779793, PBE0+MBD): the dipeptides of SPICE and the
  dimers of DES15k.
- `solvated_protein_fragments` (record 2605372, revPBE-D3(BJ)): protein
  fragments with water molecules.

With no set, the script downloads each set but `qcell_dimers`.

Run with: python3 -I scripts/md_fetch.py [--directory DIRECTORY] [SET ...]
"""

import argparse
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The Zenodo record, the directory and the files of each set.
SETS = {
    "qcell": (
        18385612,
        "qcell",
        [
            "qcell_lipids.h5",
            "qcell_sugars.h5",
            "qcell_nucleic_acids.h5",
            "qcell_ions_water.h5",
        ],
    ),
    "qcell_dimers": (18385612, "qcell", ["qcell_dimers.h5"]),
    "gems": (
        10720941,
        "gems",
        [
            "general_protein_fragments.db",
            "crambin.db",
            "minimahopping_acala15nme.db",
            "minimahopping_acala15lysh.db",
            "acala15nme_folding_clusters.db",
        ],
    ),
    "so3lr": (14779793, "so3lr", ["SPICE_dipeptides.hdf5", "DES15k.hdf5"]),
    "solvated_protein_fragments": (
        2605372,
        "solvated_protein_fragments",
        ["solvated_protein_fragments.npz"],
    ),
}

# The sets that the script downloads if the command line names no set.
DEFAULT_SETS = [name for name in SETS if name != "qcell_dimers"]

# The number of files that download at the same time.
STREAMS = 4

# The number of bytes of one read.
BLOCK = 1 << 20

# The number of times that the script continues a download after an error.
ATTEMPTS = 20


def continue_download(url, path, size):
    """Appends the bytes of `url` that the file at `path` does not have."""
    start = path.stat().st_size if path.exists() else 0
    if start > size:
        raise OSError(f"{path} has {start} bytes, but the file of the record has {size}")
    if start == size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
    with urllib.request.urlopen(request, timeout=60) as reply, open(path, "ab") as file:
        if start and reply.status != 206:
            raise OSError(f"{url}: the server does not continue a download")
        while block := reply.read(BLOCK):
            file.write(block)


def fetch(record, path):
    """Downloads one file of a Zenodo record to `path`. Returns a line for the user."""
    url = f"https://zenodo.org/records/{record}/files/{path.name}?download=1"
    try:
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as reply:
            size = int(reply.headers["Content-Length"])
    except (OSError, KeyError, ValueError) as error:
        return f"FAILED {path}: {error}"
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for _ in range(ATTEMPTS):
        try:
            continue_download(url, path, size)
        except urllib.error.HTTPError as http_error:
            return f"FAILED {path}: {http_error}"
        except OSError as os_error:
            # A connection that stops is usual for a large file. The next
            # attempt continues from the last byte.
            error = os_error
        if path.exists() and path.stat().st_size == size:
            return f"done {path} ({size} bytes)"
    return f"FAILED {path}: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="*", help=f"the sets to download: {', '.join(SETS)}")
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    unknown = sorted(set(args.sets) - set(SETS))
    if unknown:
        parser.error(f"no set has the name: {', '.join(unknown)}")

    files = [
        (record, args.directory / directory / name)
        for record, directory, names in (SETS[name] for name in args.sets or DEFAULT_SETS)
        for name in names
    ]
    with ThreadPoolExecutor(STREAMS) as pool:
        lines = list(pool.map(lambda file: fetch(*file), files))
    print("\n".join(lines))
    if any(line.startswith("FAILED") for line in lines):
        sys.exit(1)


if __name__ == "__main__":
    main()
