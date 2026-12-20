#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rapid test of an external model Hessian (MACE) as the initial Hessian of a
CRYSTAL geometry optimisation. System: urea, P-42_1m, 16 atoms. Its modes
span ~50 cm-1 (H-bond lattice modes) to ~3500 cm-1 (N-H stretches).

Usage (in this directory; <base> = template name, e.g. urea_dist):

    python urea_hessian_test.py all [--nproc 8] [--runner runP] [--force]

runs the whole test with "<runner> <nproc> <job>" (job.d12 -> job.out; the
initial Hessian is read from HESSFREQ.DAT, the final one written to
job.hessfreq):

    inputs   writes, from the template, differing only in keywords added at
             the end of the geometry block:
               <base>_geom.d12   TESTGEOM: final geometry, CRYSTAL atom order
               <base>_freq.d12   FREQCALC: reference DFT Hessian
               <base>_atom_{hessmod2,hessiden,hessfreq_dft,hessfreq_mace,
                            hessfreq_macerelax}.d12   ATOMONLY optimisations
    hessian  MACE-OFF Hessian at the starting geometry of <base>_geom.out
             -> <base>.HESSFREQ, frequencies compared with <base>_freq.hessfreq;
             and at the MACE minimum (fixed cell) -> <base>_relax.HESSFREQ.
             The DFT Hessian is conditioned the same way -> <base>_dft.HESSFREQ
    compare  table of optimisation cycles, status and final energy

Each step can also be run on its own. Jobs whose .out exists are not rerun
unless --force is given.

Template urea_dist.d12: PBE-D3/6-31G**, urea (P-42_1m) at its optimised cell
with ATOMDISP displacements. Any 3D CRYSTAL single-point input can be used.
Cell optimisation with HESSFREQ is not supported yet (cell block of the
initial Hessian is zero), hence ATOMONLY.

Requires: CRYSTALpytools (hessian-estimate branch), ase, mace-torch.
"""
import argparse
import glob
import os

import numpy as np

EIGEN_FLOOR = 0.1  # eV/A2, smallest curvature written to HESSFREQ.DAT

OPTTYPE = {'atom': 'ATOMONLY\n'}  # CRYSTAL23 default is atoms + cell
HESS = {'hessmod2': 'HESSMOD2\n', 'hessiden': 'HESSIDEN\n',
        'hessfreq_dft': 'HESSFREQ\n', 'hessfreq_mace': 'HESSFREQ\n',
        'hessfreq_macerelax': 'HESSFREQ\n'}


def add_geom_keywords(template, keywords):
    """Insert ``keywords`` at the end of the geometry block of a 3D CRYSTAL
    input (title, CRYSTAL, IFLAG IFHR IFSO, space group, cell, NATOM, atoms):
    before its END, or before BASISSET, which closes the geometry block."""
    lines = template.splitlines(keepends=True)
    if lines[1].strip().upper() != 'CRYSTAL':
        raise ValueError('Template must be a 3D CRYSTAL input.')
    first = 6 + int(lines[5].split()[0])          # first line after the atoms
    for j in range(first, len(lines)):
        if lines[j].strip().upper() in ('END', 'ENDG', 'BASISSET'):
            return ''.join(lines[:j]) + keywords + ''.join(lines[j:])
    raise ValueError('End of the geometry block not found.')


def write_inputs(template):
    with open(template) as f:
        tmpl = f.read()
    base = os.path.splitext(os.path.basename(template))[0]
    jobs = {base + '_geom': 'TESTGEOM\n',
            base + '_freq': 'FREQCALC\nEND\n'}  # reference DFT HESSFREQ.DAT
    for opt, optkw in OPTTYPE.items():
        for hess, hesskw in HESS.items():
            jobs['{}_{}_{}'.format(base, opt, hess)] = \
                'OPTGEOM\n' + optkw + hesskw + 'MAXCYCLE\n200\nENDOPT\n'
    for name, kw in jobs.items():
        with open(name + '.d12', 'w') as f:
            f.write(add_geom_keywords(tmpl, kw))
        print('written', name + '.d12')


def mass_weighted_freq(hess, masses):
    """Harmonic frequencies (cm-1, imaginary as negative) of a mass-unweighted
    Hessian in eV/A^2, masses in amu."""
    from ase import units

    m = np.repeat(masses, 3) ** -0.5
    eig = np.linalg.eigvalsh(hess * np.outer(m, m))
    s = units._hbar * 1e10 / np.sqrt(units._e * units._amu)  # sqrt(eV/A^2/amu) -> eV
    return np.sign(eig) * s * np.sqrt(np.abs(eig)) / units.invcm


def model_hessian(output, model, outfile, ref=None, relax=False):
    from ase.vibrations import Vibrations
    from mace.calculators import mace_off

    from CRYSTALpytools.convert import cry_out2ase
    from CRYSTALpytools.io.hessian import get_ase_hessian, write_HESSFREQ, read_HESSFREQ

    # Last geometry printed: includes ATOMDISP etc. CRYSTAL atom order and orientation
    atoms = cry_out2ase(output, initial=False)
    print('{} atoms read from {}: {}'.format(len(atoms), output, atoms.get_chemical_formula()))
    dist = atoms.get_all_distances(mic=True)
    for i, j in zip(*np.triu_indices(len(atoms), 1)):
        if dist[i, j] < 1.45 and atoms.numbers[i] + atoms.numbers[j] > 2:
            print('  bond {:>2s}{:<3d}-{:>2s}{:<3d} {:.3f} A'.format(
                atoms[i].symbol, i + 1, atoms[j].symbol, j + 1, dist[i, j]))

    calc = mace_off(model=model, default_dtype='float64')
    if relax:  # MACE minimum at fixed cell, space group kept; atom order unchanged
        from ase.constraints import FixSymmetry
        from ase.optimize import BFGS

        pos0 = atoms.get_positions()
        atoms.calc = calc
        atoms.set_constraint(FixSymmetry(atoms))
        BFGS(atoms, logfile=None).run(fmax=0.005, steps=500)
        atoms.set_constraint(); atoms.calc = None
        from ase.geometry import find_mic
        disp = find_mic(atoms.get_positions() - pos0, atoms.cell)[1]
        print('MACE relaxation (fixed cell): max atomic displacement {:.3f} A'.format(disp.max()))
        ref = None  # the DFT reference is at the starting geometry
    hess = get_ase_hessian(atoms, calc)

    # Cross-check the analytical Hessian against finite differences of forces
    at = atoms.copy(); at.calc = calc
    vib = Vibrations(at, delta=0.005, name='urea_fd'); vib.clean(); vib.run()
    hess_fd = vib.get_vibrations().get_hessian_2d(); vib.clean()
    err = np.abs(hess - hess_fd).max()
    print('max |H_analytic - H_fd| = {:.2e} eV/A2 (max |H| = {:.2f})'.format(err, np.abs(hess_fd).max()))
    if np.abs(hess + hess_fd).max() < err:
        print('WARNING: analytic Hessian has the opposite sign - using finite differences')
    if err > 0.05 * np.abs(hess_fd).max():
        hess = hess_fd

    freq = mass_weighted_freq(hess, atoms.get_masses())
    print('MACE-OFF Gamma frequencies (cm-1), 3 acoustic ~ 0:')
    print(np.array2string(np.round(freq, 1), max_line_width=80))
    write_HESSFREQ(hess, outfile, eigen_floor=EIGEN_FLOOR)
    e0 = np.linalg.eigvalsh((hess + hess.T) / 2)
    e1 = np.linalg.eigvalsh(read_HESSFREQ(outfile))
    print('Hessian eigenvalues (eV/A2): model {:.3f} .. {:.2f} ({} negative); '
          'written {:.3f} .. {:.2f} ({} negative)'.format(
              e0.min(), e0.max(), (e0 < 0).sum(), e1.min(), e1.max(), (e1 < 0).sum()))
    print('written', outfile)
    if ref is not None:
        fref = mass_weighted_freq(read_HESSFREQ(ref), atoms.get_masses())
        print('Gamma frequencies (cm-1), MACE vs DFT ({}):'.format(ref))
        for i in range(0, len(freq), 6):
            print('  MACE ' + ''.join('{:8.1f}'.format(v) for v in freq[i:i+6]))
            print('  DFT  ' + ''.join('{:8.1f}'.format(v) for v in fref[i:i+6]))


def compare(base):
    outs = sorted(glob.glob(base + '_atom_*.out'))
    if not outs:
        print('No {}_atom_*.out found: run the CRYSTAL optimisations first.'.format(base))
        return
    from CRYSTALpytools.crystal_io import Crystal_output

    print('{:<28s}{:>7s}{:>12s}{:>20s}  {}'.format(
        'job', 'cycles', 'status', 'E final (eV)', 'initial Hessian (from output)'))
    for out in outs:
        with open(out, errors='ignore') as f:
            text = f.readlines()
        init = [l.strip() for l in text if 'INITIAL HESSIAN' in l or 'HESSFREQ.DAT' in l]
        errs = [l.strip() for l in text if 'ERROR' in l]
        try:
            obj = Crystal_output(out).get_opt_convergence()
            print('{:<28s}{:>7d}{:>12s}{:>20.8f}  {}'.format(
                os.path.splitext(out)[0], obj.opt_cycles, obj.opt_status,
                obj.opt_energy[-1], init[0] if init else '?'))
        except Exception as e:
            print('{:<28s}  could not be read: {}  {}'.format(out, e, init[0] if init else ''))
            if errs:
                print('{:<28s}  last error line: {}'.format('', errs[-1]))


def run_job(job, runner, nproc, force=False, hessfile=None):
    """Run ``<runner> <nproc> <job>``; copy ``hessfile`` to HESSFREQ.DAT first."""
    import shutil, subprocess, time

    if os.path.exists(job + '.out') and not force:
        print('{:<28s} {}.out exists, skipped'.format(job, job))
        return
    if hessfile is not None:
        shutil.copyfile(hessfile, 'HESSFREQ.DAT')
    t0 = time.time()
    ret = subprocess.run([runner, str(nproc), job]).returncode
    print('{:<28s} finished in {:.0f} s, return code {}'.format(job, time.time() - t0, ret))


def run_all(template, runner, nproc, model, force):
    from CRYSTALpytools.io.hessian import read_HESSFREQ, write_HESSFREQ

    base = os.path.splitext(os.path.basename(template))[0]
    write_inputs(template)
    run_job(base + '_geom', runner, nproc, force)
    run_job(base + '_freq', runner, nproc, force)
    ref = base + '_freq.hessfreq'
    if not os.path.exists(ref):
        raise FileNotFoundError('{} not produced by {}_freq'.format(ref, base))
    # DFT Hessian conditioned exactly as the MACE one, for a like-for-like test
    write_HESSFREQ(read_HESSFREQ(ref), base + '_dft.HESSFREQ', eigen_floor=EIGEN_FLOOR)
    model_hessian(base + '_geom.out', model, base + '.HESSFREQ', ref)
    model_hessian(base + '_geom.out', model, base + '_relax.HESSFREQ', relax=True)
    run_job(base + '_atom_hessmod2', runner, nproc, force)
    run_job(base + '_atom_hessiden', runner, nproc, force)
    run_job(base + '_atom_hessfreq_dft', runner, nproc, force, hessfile=base + '_dft.HESSFREQ')
    run_job(base + '_atom_hessfreq_mace', runner, nproc, force, hessfile=base + '.HESSFREQ')
    run_job(base + '_atom_hessfreq_macerelax', runner, nproc, force, hessfile=base + '_relax.HESSFREQ')
    compare(base)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['all', 'inputs', 'hessian', 'compare'])
    p.add_argument('--template', default='urea_dist.d12', help='Single-point CRYSTAL input used as template')
    p.add_argument('--model', default='small', help='MACE-OFF model: small, medium, large')
    p.add_argument('--ref', default=None, help='Reference HESSFREQ file (default <base>_freq.hessfreq if present)')
    p.add_argument('--runner', default='runP', help='CRYSTAL run script, called as <runner> <nproc> <job>')
    p.add_argument('--nproc', default=8, type=int)
    p.add_argument('--force', action='store_true', help='Rerun jobs whose .out already exists')
    a = p.parse_args()
    base = os.path.splitext(os.path.basename(a.template))[0]
    if a.step == 'all':
        run_all(a.template, a.runner, a.nproc, a.model, a.force)
    elif a.step == 'inputs':
        write_inputs(a.template)
    elif a.step == 'hessian':
        ref = a.ref if a.ref else (base + '_freq.hessfreq' if os.path.exists(base + '_freq.hessfreq') else None)
        model_hessian(base + '_geom.out', a.model, base + '.HESSFREQ', ref)
        model_hessian(base + '_geom.out', a.model, base + '_relax.HESSFREQ', relax=True)
    else:
        compare(base)
