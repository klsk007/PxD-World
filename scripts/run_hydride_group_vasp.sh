#!/usr/bin/env bash
# Run one high-pressure hydride group (1 ref + 6 CHGCAR perturbations + 6 force-only rattles)
# on 16 MPI cores, locking NGXF/NGYF/NGZF across ref and all CHGCAR perturbations.

set -eo pipefail

SUITE_DIR="$1"
GROUP_NAME="$2"
NP="${NP:-16}"

GDIR="${SUITE_DIR}/groups/${GROUP_NAME}"
[[ ! -e "${GDIR}/GROUP_COMPLETE" ]] || exit 0

source /etc/profile.d/modules.sh
module load mkl mpi vasp.6.3.2_intel
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0

clean_and_gzip() {
    local d="$1"
    local expect_nx="${2:-}"
    local expect_ny="${3:-}"
    local expect_nz="${4:-}"
    rm -f "${d}/CHG" "${d}/WAVECAR" "${d}/EIGENVAL" "${d}/PCDAT" "${d}/XDATCAR" \
          "${d}/PROCAR" "${d}/REPORT" "${d}/vasprun.xml"
    if [[ -f "${d}/CHGCAR" ]]; then
        python3 - "${d}/CHGCAR" "${expect_nx}" "${expect_ny}" "${expect_nz}" <<'PY'
import gzip, shutil, sys
from pathlib import Path
p = Path(sys.argv[1])
with p.open("r", errors="ignore") as f:
    lines = [f.readline() for _ in range(160)]
idx = next(i for i, l in enumerate(lines) if i > 7 and l.strip() == "")
grid = tuple(map(int, lines[idx + 1].split()[:3]))
if sys.argv[2]:
    exp = tuple(map(int, sys.argv[2:5]))
    assert grid == exp, f"CHGCAR grid {grid} != expected {exp} in {p}"
gz = p.with_name("CHGCAR.gz")
with p.open("rb") as src, gzip.open(gz, "wb", compresslevel=3) as dst:
    shutil.copyfileobj(src, dst)
p.unlink()
PY
    fi
}

# 1. Equilibrium reference
cd "${GDIR}/ref"
if [[ ! -e COMPLETE ]]; then
    mpirun -np "${NP}" vasp_std > vasp.stdout 2> vasp.stderr
    grep -q 'aborting loop because EDIFF is reached' OUTCAR
    grep -q 'General timing and accounting' OUTCAR
    test -s CHGCAR
    clean_and_gzip "${GDIR}/ref"
    touch COMPLETE
fi

dims=$(grep -m 1 'dimension x,y,z NGXF=' "${GDIR}/ref/OUTCAR" | awk '{for(i=1;i<=NF;i++){if($i~/NGXF=/) nx=$(i+1); if($i~/NGYF=/) ny=$(i+1); if($i~/NGZF=/) nz=$(i+1)} print nx, ny, nz}')
read -r nx ny nz <<< "${dims}"
echo "[${GROUP_NAME}] Locked reference FFT grid: NGXF=${nx} NGYF=${ny} NGZF=${nz}"

# 2. Matched-grid CHGCAR + DOSCAR perturbations
for sub in mode_01 mode_02 mode_03 rattle_chg_01 rattle_chg_02 rattle_chg_03; do
    cd "${GDIR}/${sub}"
    if [[ ! -e COMPLETE ]]; then
        grep -vE '^NG[XYZ]F\s*=' INCAR > INCAR.tmp
        printf "NGXF = %s\nNGYF = %s\nNGZF = %s\n" "${nx}" "${ny}" "${nz}" >> INCAR.tmp
        mv INCAR.tmp INCAR
        mpirun -np "${NP}" vasp_std > vasp.stdout 2> vasp.stderr
        grep -q 'aborting loop because EDIFF is reached' OUTCAR
        grep -q 'General timing and accounting' OUTCAR
        test -s CHGCAR
        clean_and_gzip "${GDIR}/${sub}" "${nx}" "${ny}" "${nz}"
        touch COMPLETE
    fi
done

# 3. Force/stress-only SSCHA rattles (LCHARG=.FALSE.)
for sub in sscha_force_01 sscha_force_02 sscha_force_03 sscha_force_04 sscha_force_05 sscha_force_06; do
    cd "${GDIR}/${sub}"
    if [[ ! -e COMPLETE ]]; then
        mpirun -np "${NP}" vasp_std > vasp.stdout 2> vasp.stderr
        grep -q 'aborting loop because EDIFF is reached' OUTCAR
        grep -q 'General timing and accounting' OUTCAR
        clean_and_gzip "${GDIR}/${sub}"
        touch COMPLETE
    fi
done

touch "${GDIR}/GROUP_COMPLETE"
echo "[${GROUP_NAME}] ALL 13 VASP CALCULATIONS COMPLETE."
