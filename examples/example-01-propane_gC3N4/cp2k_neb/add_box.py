#!/usr/bin/env python
"""
Usage: python code.py input.xyz A B C E [output.xyz]

Adds an orthorhombic box (A x B x C) and a total energy E
to an xyz file, and writes it out as extended XYZ.
"""

import sys
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator

def main():
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(1)

    infile = sys.argv[1]
    A, B, C = map(float, sys.argv[2:5])
    E = float(sys.argv[5])
    outfile = sys.argv[6] if len(sys.argv) > 6 else infile  # overwrite by default

    atoms = read(infile)

    atoms.set_cell([A, B, C])   # orthorhombic box, ASE expands this to a 3x3 lattice
    atoms.set_pbc([True, True, True])

    atoms.calc = SinglePointCalculator(atoms, energy=E)

    write(outfile, atoms, format='extxyz')
    print(f"Wrote {outfile} with cell ({A}, {B}, {C}) and energy {E}")

if __name__ == '__main__':
    main()
