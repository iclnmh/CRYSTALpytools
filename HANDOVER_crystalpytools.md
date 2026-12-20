# Hand-over: model Hessian estimate as the initial OPTGEOM Hessian

Session branch: `claude/hessian-estimates-crystal-f8b94w` (cmsg-icl/CRYSTALpytools).
The user's working branch is `hessian-estimate` on iclnmh/CRYSTALpytools, based on
crystal-code-tools/CRYSTALpytools `dev` (217a487). This branch is that branch
fast-forwarded (4f7ec60), plus one WIP commit and this note.

## Goal

CRYSTAL's OPTGEOM can start from an external Hessian (`HESSFREQ` reads
`HESSFREQ.DAT`). The aim is to estimate that Hessian cheaply with a model calculator
in ASE (GULP, or an ML potential such as MACE-OFF), write it in CRYSTAL's format and
cut the number of optimisation cycles. The Python side should be small and reuse the
existing phonon (HESSFREQ / Phonopy) code.

## Done

Commits on this branch after upstream dev 217a487:

- 01c05ad: "Added model Hessian estimate (ASE: GULP/MACE) as initial OPTGEOM Hessian" (user)
- 4f7ec60: "Fix condition of external Hessian (project out trans and eig floor)" (user)
- 6802421: WIP, the example below plus the smooth floor
- (next commit) this note

Code:

- `CRYSTALpytools/io/hessian.py` (new)
  - `read_HESSFREQ(file)`: reads a 3N×3N free-format file, column-major, in Ha/Bohr².
    It symmetrises from the lower triangle (CRYSTAL's own file is slightly
    asymmetric) and returns eV/Å².
  - `write_HESSFREQ(hess, file, eigen_floor=None)`: symmetrises the input in eV/Å².
    With `eigen_floor` set, it projects out the 3 rigid translations (eigenvalue 0)
    and conditions the internal eigenvalues. It then converts to Ha/Bohr² and writes
    4 values per line (`%21.12E`, order='F').
  - `get_ase_hessian(atoms, calc, delta, name)`: uses the calculator's analytic
    `get_hessian` if it has one (MACE); otherwise finite differences with
    `ase.vibrations.Vibrations`.
  - `write_model_hessian(atoms, calc, file, eigen_floor=0.1)`: wraps the two above.
- `CRYSTALpytools/io/__init__.py`: imports `hessian`.
- `CRYSTALpytools/base/crysd12.py`, `Optgeom`:
  - `HESSFREQ` and `HESSOPT` added to the exclusive `hess` group;
  - `ATOMONLY` added to `opttype`.
- `CRYSTALpytools/thermodynamics.py`: `Phonopy.write_force_constants` now uses
  `write_FC(read_HESSFREQ(...))`, which removes the duplicated reader.
- `examples/optgeom/hessian_estimate/`
  - `urea_hessian_test.py`: full driver with steps `all | inputs | hessian | compare`.
    It writes the jobs `<base>_geom`, `<base>_freq` and
    `<base>_atom_{hessmod2,hessiden,hessfreq_dft,hessfreq_mace,hessfreq_macerelax}`
    (OPTGEOM ATOMONLY, MAXCYCLE 200). It builds the MACE Hessian from the last
    geometry and cross-checks it against finite differences and the DFT FREQCALC
    Hessian. It copies the right file to `HESSFREQ.DAT`, runs `runP 8 <job>`
    (skipping jobs whose `.out` exists unless `--force`) and tabulates cycles and
    energies.
  - Templates:
    - `urea_dist.d12`: ATOMDISP 0.1 Å; breaks symmetry, 8 → 4 ops.
    - `urea_dist2.d12`: displacements ×1/4; still 4 ops, 11 coordinates.
    - `urea_dist3.d12`: N moved along (+1,+1,−1); keeps 8 ops, 8 coordinates.
      This is the valid test.
    - `fin_hessmod2.d12`, `fin_hessfreq_dft.d12`: EXTERNAL + FREQCALC checks of the
      final structures. Not run yet.

Tests (all run by the user on the Mac with CRYSTAL23 and MACE-OFF23 small):

- write → read round trip agrees to about 5e-13, and matches the original Phonopy
  reader exactly.
- MACE analytic Hessian vs finite differences: max deviation about 1e-2, against
  elements up to 85–150 eV/Å².
- MACE vs DFT frequencies agree above about 400 cm⁻¹. Units are confirmed: the
  largest eigenvalue is about 1.4–1.5 Ha/Bohr² in both.
- `Optgeom` produces `OPTGEOM ATOMONLY HESSFREQ ENDOPT`.

## State

- **Smooth floor (WIP commit 6802421)**: `eigv = np.sqrt(eigv**2 + eigen_floor**2)`
  replaces `np.maximum(np.abs(eigv), eigen_floor)`. It avoids exactly degenerate
  floor eigenvalues, which coincided with CRYSTAL `RDIAG Eigenvector problem` errors.
  Not yet run through CRYSTAL. Revert that one line if it is not wanted.
- **Not committed here**: the user's SciPy read-only fix in
  `CRYSTALpytools/geometry.py`, `CStructure.rot_cel`. It is needed by `cry_out2ase`
  with newer SciPy and lives on the user's branch `fix/scipy-readonly-rotation-apply`:
  ```python
  rot.apply(np.array(self.lattice.matrix))
  rot.apply(np.array(self.cart_coords))
  ```
- No unit tests have been added to the repository's test suite yet.

Results, urea_dist3 (8 ops, 8 coordinates), ATOMONLY:

| run | cycles | E final (eV) |
|---|---|---|
| hessiden | 8 | −12249.20924 |
| hessmod2 | 10 | −12249.20934 |
| hessfreq_mace | 18 | −12249.20928 |
| hessfreq_dft | 20 | −12249.20927 |
| hessfreq_macerelax | — | SCF abnormal end after step 1 |

- All completed runs reach the same structure.
- Step-1 Hessian eigenvalues for both hessfreq runs: 7 zeros and one value
  (0.3387 for DFT, 0.3349 for MACE). Most are still zero at the last step.
- First-step ΔE, predicted vs actual:
  - hessfreq: −0.0175 vs +0.0072 Ha
  - hessiden: −0.0109 vs −0.0079 Ha
  - hessmod2: −0.0069 vs −0.0080 Ha

Results, urea_dist2 (4 ops, 11 coordinates; invalid comparison because of the
symmetry change):

| run | cycles | E final (eV) |
|---|---|---|
| hessiden | 6 | −12249.20914 |
| hessfreq_dft | 19 | −12249.20935 |
| hessfreq_mace | 24 | −12249.20931 |
| hessfreq_macerelax | 25 | −12249.20924 |
| hessmod2 | 34 | −12249.21154 |

- Step 1 again has 7 zeros out of 11.
- hessmod2 found a minimum 2.2 meV lower that breaks symmetry (P2₁2₁2 at 0.05 Å).
  The other runs are P-42₁m at that tolerance.

Known bugs (CRYSTAL side, not CRYSTALpytools):

1. **ATOMONLY + HESSFREQ**: CRYSTAL zeros a fixed 7-dimensional subspace of the
   symmetry-adapted Hessian (11→4 and 8→1 non-zero eigenvalues). Candidates are a
   molecular-style projection of translations and rotations, or a wrong
   Cartesian → symmetry-coordinate transformation. This is why hessfreq is slower
   than hessmod2 and hessiden.
2. **Atom + cell (default OPTGEOM) + HESSFREQ**: the atomic block is converted
   correctly, but the cell block is left at exactly zero. The trust radius collapses
   and the run crawls (48 cycles).
3. The `RDIAG Eigenvector problem N` error appears with degenerate or indefinite
   input Hessians, for example the raw DFT `.hessfreq`, which is indefinite.
   Conditioning in Python avoids it; the smooth floor should remove the remaining
   exact degeneracies.
4. `hessfreq_macerelax` (MACE-relaxed geometry Hessian) crashed the SCF in dist3 and
   gave RDIAG in dist. Not investigated.

## Decisions

- File format is CRYSTAL's: Ha/Bohr², not mass-weighted, column-major, all atoms in
  CRYSTAL's order. All conversions use `CRYSTALpytools.units`; there are no new
  constants.
- `read_HESSFREQ` is shared with `Phonopy.write_force_constants`, so there is only
  one reader. The reader symmetrises from the lower triangle to work around CRYSTAL's
  slightly asymmetric print.
- Conditioning lives in `write_HESSFREQ(eigen_floor=...)`:
  - project out the 3 rigid translations and set them to exactly 0, as in CRYSTAL's
    own file;
  - make the internal eigenvalues positive. The default floor in
    `write_model_hessian` is 0.1 eV/Å².
  - The floor-only version gave degenerate eigenvalues (and RDIAG errors). |λ|+floor
    is in 4f7ec60; the smooth floor is in the WIP commit.
- The example inserts keywords before `END`/`ENDG`/`BASISSET`. BASISSET closes the
  geometry block, so no extra END is added (an earlier version wrongly added one).
- Tests use ATOMONLY until the cell-block issue is fixed in CRYSTAL.
- Test geometries must keep the symmetry of the reference: an N displacement off its
  mirror plane made CRYSTAL drop 4 of 8 operators (KEEPSYMM notwithstanding), hence
  `urea_dist3.d12`.
- `compare` matches only `INITIAL HESSIAN` / `HESSFREQ.DAT` lines. It ignores
  `.d12.out` (CRYSTAL writes `fred.out` for `fred.d12`).

## Next steps

1. **Fix CRYSTAL ATOMONLY + HESSFREQ** (the 7 zeroed directions).
   Done when step 1 of `urea_dist3_atom_hessfreq_{dft,mace}.out` shows 8 non-zero
   eigenvalues that match the eigenvalues of the conditioned HESSFREQ.DAT projected
   onto the symmetry coordinates.
2. **Rerun urea_dist3** with `--force`. Done when hessfreq_dft converges in fewer
   cycles than hessmod2 (10), with hessfreq_mace close to it, and the predicted
   first-step ΔE has the right sign and size.
3. **Validate the smooth floor**: no RDIAG errors, and macerelax runs.
   Keep it or revert to |λ|+floor.
4. **Fix the cell block in CRYSTAL** for atom+cell OPTGEOM with HESSFREQ, possibly
   with a model cell block from Python. Done when the default (atoms + cell) run
   converges no slower than hessmod2.
5. Optionally, run `fin_hessmod2.d12` / `fin_hessfreq_dft.d12` (FREQCALC) to confirm
   both final structures are minima.
6. Add a small pytest for the `write_HESSFREQ` / `read_HESSFREQ` round trip and
   conditioning (translations at 0, internals ≥ floor).
7. A harder test, such as paracetamol (many soft modes), then a PR from
   `iclnmh:hessian-estimate` to `crystal-code-tools/CRYSTALpytools:dev`. Leave out
   the example outputs and this note.

## Environment

- **User (Mac)**:
  - conda env `crystal`, Python 3.12;
  - CRYSTALpytools installed from the local `~/Code/CRYSTALpytools` checkout
    (editable), patched with the `geometry.py` SciPy fix above;
  - `ase`, `spglib`, `mace-torch` (MACE-OFF23 `small`, `default_dtype='float64'`);
  - CRYSTAL23 run as `runP 8 <job>`: it reads `HESSFREQ.DAT` from the working
    directory and writes `<job>.hessfreq` and `<job>.hessopt`.
- **This container**:
  - Python 3.13.18; numpy 2.5.3, scipy 1.18.1, ase 3.30.0, spglib 2.8.0
    (pip-installed), plus pyflakes;
  - pymatgen would not install (bibtexparser build failure), so anything that
    imports CRYSTALpytools was tested only on the Mac;
  - no CRYSTAL and no MACE.

## Commands

From `examples/optgeom/hessian_estimate/` in the `crystal` env:

```bash
# full test: geom + freq + 5 ATOMONLY optimisations, then table
python urea_hessian_test.py all --template urea_dist3.d12 [--force]
# individual steps
python urea_hessian_test.py inputs  --template urea_dist3.d12
python urea_hessian_test.py hessian --template urea_dist3.d12 --model small
python urea_hessian_test.py compare --template urea_dist3.d12

# initial Hessian eigenvalues CRYSTAL actually used
for f in urea_dist3_atom_*.out; do echo $f; grep -A3 -i "EIGENVALUES" $f | head -8; done
```

Quick check of the writer and the keyword block:

```python
import numpy as np
from CRYSTALpytools.io.hessian import write_HESSFREQ, read_HESSFREQ
from CRYSTALpytools.base.crysd12 import Optgeom
h = np.random.rand(9, 9); h = h + h.T
write_HESSFREQ(h, 'test.DAT', eigen_floor=0.1)
print(np.round(np.linalg.eigvalsh(read_HESSFREQ('test.DAT')), 3))  # 3 zeros, rest >= 0.1
o = Optgeom(); o.atomonly(); o.hessfreq(); print(o.data)           # OPTGEOM ATOMONLY HESSFREQ ENDOPT
```
