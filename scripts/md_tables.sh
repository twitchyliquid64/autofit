#!/bin/bash
# Writes the tables of molecular forces to `data/tables/`, from the files
# that `scripts/md_fetch.py` downloads and the sGDML files (coupled cluster,
# MD17 and MD22).
#
# Each table has `K` neighbours (default 16) with each unit vector column,
# for `autofit fit --slots el,r,ux,uy,uz`. A frame with fewer atoms has
# padded neighbours.
#
# - `md_all_kK.train.csv`: the table for the search.
# - `md_all_kK.small.train.csv`: a tenth of the rows, for a short search.
# - `md_all_kK.test.csv`: the test table. It has no frame of the other two
#   tables.
#
# The column `w` is the weight of a row. A less accurate method has a
# smaller weight: 1 for coupled cluster, 0.9 for PBE0+MBD, and 0.75 for the
# methods with no exact exchange (PBE+TS, PBE+MBD and revPBE-D3(BJ)). The
# value 0.75 comes from the measured difference between PBE+TS and coupled
# cluster (`EXPERIMENTS.md`). The value 0.9 is an estimate.
#
# The columns `mol`, `src`, `frame` and `i` name the row. They are not
# inputs of a model, so a search must ignore them:
#
#   autofit fit data/tables/md_all_k16.small.train.csv -o f1 -o f2 -o f3 \
#       --slots el,r,ux,uy,uz --weight-column w \
#       --ignore mol --ignore src --ignore frame --ignore i
#
# Run from the root of the repository: K=16 scripts/md_tables.sh

set -euo pipefail

K=${K:-16}
DATA=${DATA:-data}
OUT=$DATA/tables
NAME=md_all_k$K

# The rows of a small table are the rows of the table for the search
# divided by this number.
SMALL=10

local_frame() {
    uv run -q --no-project --with numpy --with h5py python -I scripts/md_local.py \
        -k "$K" --all-components --small pad "$@"
}

# The coupled cluster files. `$1` is `train` or `test`.
ccsd() {
    local part=$1
    shift
    local_frame --weight ccsd_t=1 --weight ccsd=1 "$@" \
        "ethanol,ccsd_t=$DATA/sgdml_ethanol_ccsd_t/ethanol_ccsd_t-$part.npz" \
        "malonaldehyde,ccsd_t=$DATA/sgdml_malonaldehyde_ccsd_t/malonaldehyde_ccsd_t-$part.npz" \
        "benzene,ccsd_t=$DATA/sgdml_benzene_ccsd_t/benzene_ccsd_t-$part.npz" \
        "toluene,ccsd_t=$DATA/sgdml_toluene_ccsd_t/toluene_ccsd_t-$part.npz" \
        "aspirin,ccsd=$DATA/sgdml_aspirin_ccsd/aspirin_ccsd-$part.npz"
}

# The MD17 and MD22 files.
pbe() {
    local_frame --weight pbe_ts=0.75 --weight pbe_mbd=0.75 "$@" \
        "ethanol,pbe_ts=$DATA/md17_ethanol/md17_ethanol.npz" \
        "malonaldehyde,pbe_ts=$DATA/md17_malonaldehyde/md17_malonaldehyde.npz" \
        "benzene,pbe_ts=$DATA/md17_benzene2017/md17_benzene2017.npz" \
        "toluene,pbe_ts=$DATA/md17_toluene/md17_toluene.npz" \
        "aspirin,pbe_ts=$DATA/md17_aspirin/md17_aspirin.npz" \
        "naphthalene,pbe_ts=$DATA/md17_naphthalene/md17_naphthalene.npz" \
        "salicylic_acid,pbe_ts=$DATA/md17_salicylic/md17_salicylic.npz" \
        "uracil,pbe_ts=$DATA/md17_uracil/md17_uracil.npz" \
        "paracetamol,pbe_ts=$DATA/md17_paracetamol/paracetamol_dft.npz" \
        "azobenzene,pbe_ts=$DATA/md17_azobenzene/azobenzene_dft.npz" \
        "ac_ala3_nhme,pbe_mbd=$DATA/md22_Ac-Ala3-NHMe/md22_Ac-Ala3-NHMe.npz" \
        "dha,pbe_mbd=$DATA/md22_DHA/md22_DHA.npz" \
        "stachyose,pbe_mbd=$DATA/md22_stachyose/md22_stachyose.npz" \
        "at_at,pbe_mbd=$DATA/md22_AT-AT/md22_AT-AT.npz" \
        "at_at_cg_cg,pbe_mbd=$DATA/md22_AT-AT-CG-CG/md22_AT-AT-CG-CG.npz"
}

# The files of `md_fetch.py`, in groups with the same number of rows.
pbe0() {
    local_frame --weight pbe0_mbd=0.9 "$@"
}
largest() {
    pbe0 "$@" \
        "lipids,pbe0_mbd=$DATA/qcell/qcell_lipids.h5" \
        "protein_fragments,pbe0_mbd=$DATA/gems/general_protein_fragments.db"
}
large() {
    pbe0 "$@" \
        "sugars,pbe0_mbd=$DATA/qcell/qcell_sugars.h5" \
        "nucleic_acids,pbe0_mbd=$DATA/qcell/qcell_nucleic_acids.h5" \
        "crambin,pbe0_mbd=$DATA/gems/crambin.db" \
        "dipeptides,pbe0_mbd=$DATA/so3lr/SPICE_dipeptides.hdf5"
}
medium() {
    pbe0 "$@" \
        "ions_water,pbe0_mbd=$DATA/qcell/qcell_ions_water.h5" \
        "dimers,pbe0_mbd=$DATA/so3lr/DES15k.hdf5"
}
peptides() {
    pbe0 "$@" \
        "acala15nme,pbe0_mbd=$DATA/gems/minimahopping_acala15nme.db" \
        "acala15nme_folding,pbe0_mbd=$DATA/gems/acala15nme_folding_clusters.db" \
        "acala15lysh,pbe0_mbd=$DATA/gems/minimahopping_acala15lysh.db"
}
solvated() {
    local_frame --weight revpbe_d3=0.75 "$@" \
        "solvated_fragments,revpbe_d3=$DATA/solvated_protein_fragments/solvated_protein_fragments.npz"
}

# The groups with frames that the tables share, and the rows of each file
# in the table for the search.
GROUPS_AND_ROWS="pbe=10000 largest=150000 large=100000 medium=50000 peptides=20000 solvated=100000"

# Writes the rows of each group. `$1` divides the number of rows. With
# `test` as `$2`, the frames are the test frames.
shared() {
    local divisor=$1 kind=${2:-search} entry group rows
    for entry in $GROUPS_AND_ROWS; do
        group=${entry%=*}
        rows=${entry#*=}
        if [ "$kind" = test ]; then
            "$group" --rows $((rows / divisor)) --offset 0.5 \
                --without "$rows" --without $((rows / SMALL))
        else
            "$group" --rows $((rows / divisor))
        fi | tail -n +2
    done
}

mkdir -p "$OUT"

# Each frame of the coupled cluster files for the search.
{ ccsd train --rows 100000; shared 1; } >"$OUT/$NAME.train.csv"
{ ccsd train --rows 1500; shared "$SMALL"; } >"$OUT/$NAME.small.train.csv"
# Each frame of the coupled cluster files for the test.
{ ccsd test --rows 1000000; shared 1 test; } >"$OUT/$NAME.test.csv"

wc -l "$OUT/$NAME".*.csv
