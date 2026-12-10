#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IO for CRYSTAL HESSFREQ.DAT
Compute H from external models with ASE for use in OPTGEOM/ HESSFREQ

NB: H is mass-unweighted, in eV,Ang  HESSFREQ.DAT is in Ha,Bohr
atoms ordered as in the CRYSTAL unit cell.

Usage:
    >>> from CRYSTALpytools.convert import cry_out2ase
    >>> from CRYSTALpytools.io.hessian import write_model_hessian
    >>> from mace.calculators import mace_mp
    >>> atoms = cry_out2ase('sp.out', initial=True) # CRYSTAL atom order/orientation
    >>> write_model_hessian(atoms, mace_mp(model='medium'), 'HESSFREQ.DAT')
"""
import numpy as np

from CRYSTALpytools.units import H_to_eV, eV_to_H, angstrom_to_au, au_to_angstrom


def read_HESSFREQ(file='HESSFREQ.DAT'):
    """Read CRYSTAL ``HESSFREQ.DAT`` 

    Args:
        file (str): HESSFREQ.DAT file.
    Returns:
        hess (array): 3N\\*3N mass-unweighted Hessian. Unit: eV/:math:`\\AA^{2}`.
    """
    with open(file, 'r') as f:
        hess = np.array(f.read().split(), dtype=float)
    nmode = int(round(len(hess)**0.5))
    hess = np.reshape(hess, [nmode, nmode], order='F')
    # Symmetrise 
    hess = np.tril(hess) + np.tril(hess, -1).T
    return angstrom_to_au(angstrom_to_au(H_to_eV(hess)))  # Ha/Bohr^2 -> eV/A^2


def write_HESSFREQ(hess, file='HESSFREQ.DAT', eigen_floor=None):
    """Write a Hessian into CRYSTAL ``HESSFREQ.DAT`` format.

    Args:
        hess (array): 3N\\*3N mass-unweighted Hessian. Unit: eV, Ang
        file (str): Output 
        eigen_floor (float|None): if set in eV, Ang lower softw modes are raised to the floor making a +ve def set. 
            trasnlations also lifter (CRYSTAL projects out).
    Returns:
        None
    """
    hess = np.array(hess, dtype=float, ndmin=2)
    hess = (hess + hess.T) / 2
    if eigen_floor is not None:
        eigv, eigt = np.linalg.eigh(hess)
        hess = eigt @ np.diag(np.maximum(eigv, eigen_floor)) @ eigt.T
    hess = eV_to_H(au_to_angstrom(au_to_angstrom(hess)))  # eV/A^2 -> Ha/Bohr^2
    data = hess.flatten(order='F')
    with open(file, 'w') as f:
        for i in range(0, len(data), 4):
            f.write(''.join(['%21.12E' % d for d in data[i:i+4]]) + '\n')
    return


def get_ase_hessian(atoms, calc=None, delta=0.01, name='hessian_fd'):
    """Mass-unweighted Hessian of an ASE ``Atoms`` object. The calculator's
    analytical ``get_hessian(atoms)`` is used if available (e.g. MACE),
    otherwise central finite differences of forces by ``ase.vibrations``
    (works with any calculator, e.g. GULP).

    NB:

        For periodic systems this is the G-point force constant
        matrix as in ``HESSFREQ.DAT``.

    Args:
        atoms (Atoms): ASE atoms. Its atom order must follow CRYSTAL's.
        calc (Calculator): ASE calculator. If None, use ``atoms.calc``.
        delta (float): Finite displacement, in Ang, 
        name (str): Cache directory of ``ase.vibrations``.
    Returns:
        hess (array): 3N\\*3N Hessian. Unit: eV, Ang
    """
    atoms = atoms.copy()
    atoms.calc = calc if calc is not None else atoms.calc
    nmode = 3 * len(atoms)
    if hasattr(atoms.calc, 'get_hessian'):
        return np.reshape(atoms.calc.get_hessian(atoms=atoms), [nmode, nmode])

    from ase.vibrations import Vibrations

    vib = Vibrations(atoms, delta=delta, name=name)
    vib.clean(); vib.run()
    hess = vib.get_vibrations().get_hessian_2d()
    vib.clean()
    return hess


def write_model_hessian(atoms, calc=None, file='HESSFREQ.DAT', eigen_floor=1e-2, **kwargs):
    """Compute model Hessian with ASE and write as HESSFREQ.DAT

    Args:
        atoms (Atoms): ASE atoms, in CRYSTAL atom order and orientation, e.g.
            from convert.cry_out2ase or convert.cry_gui2ase`.
        calc (Calculator): ASE calculator. If None, use ``atoms.calc``.
        file (str): Output name.
        eigen_floor (float|None): See write_HESSFREQ
        **kwargs: Passed to get_ase_hessian
    Returns:
        hess (array): 3N\\*3N Hessian before conditioning Unit: eV/Ang^2
    """
    hess = get_ase_hessian(atoms, calc, **kwargs)
    write_HESSFREQ(hess, file, eigen_floor)
    return hess
