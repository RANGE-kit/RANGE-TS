# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 08:36:25 2025

@author: d2j
"""
import h5py
import numpy as np
import os

from ase import Atoms
from ase.io import write


# Paper: https://www.nature.com/articles/s41597-023-02043-z#Sec9
dataset_path='/global/cfs/cdirs/m3269/difan/transition_state/dataset_TS/RGD1/'
#dataset_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Download_dataset/RGD1/'

converted_path='./Converted_dataset/RGD1/'
#converted_path='./Converted_dataset/RGD1_OptEnd/'
os.makedirs(converted_path, exist_ok=True)

rxns= h5py.File( os.path.join(dataset_path, 'RGD1_CHNO.h5'), 'r')
RPs = h5py.File( os.path.join(dataset_path, 'RGD1_RPs.h5'), 'r')

# load in molecule dictionary
lines = open( os.path.join(dataset_path, 'RandP_smiles.txt'), 'r', encoding="utf-8").readlines()
RP_dict = dict()
for lc,line in enumerate(lines):
    if lc == 0: continue
    RP_dict[line.split()[0]] = line.split()[1]

# convert number to symbol
num2element = {1:'H', 6:'C', 7:'N', 8:'O', 9:'F'}
nnn=0
missing_mols,missing_rxns = [],[]
for Rind,Rxn in rxns.items():
    #R_E, P_E, TS_E = np.array(Rxn.get('R_E')), np.array(Rxn.get('P_E')), np.array(Rxn.get('TS_E'))
    
    # This Geometry is unoptimized based on https://github.com/zhaoqy1996/RGD1/blob/main/parse_data.py comment in line
    R_G, P_G, TS_G = np.array(Rxn.get('RG')) , np.array(Rxn.get('PG')) , np.array(Rxn.get('TSG'))
    
    elements = [num2element[Ei] for Ei in np.array(Rxn.get('elements'))]
    Rsmiles, Psmiles = Rxn.get('Rsmiles')[()].decode('utf-8'), Rxn.get('Psmiles')[()].decode('utf-8') 
    
    # load in seperated reactant/product molecules
    Rmols = [RP_dict[i] for i in Rsmiles.split('.')]
    Pmols = [RP_dict[i] for i in Psmiles.split('.')]
    
    reac = Atoms(elements, positions=R_G)
    prod = Atoms(elements, positions=P_G)
    ts   = Atoms(elements, positions=TS_G)
    
    output_traj = os.path.join(converted_path, f'{Rind}.xyz')
    if os.path.exists(output_traj):
        continue
    else:
        write(output_traj, [reac,ts,prod])
        continue
    
    fail = False
    reac2, prod2 = Atoms(), Atoms()
    for mol in Rmols:
        if mol in RPs:
            molecule = RPs[mol]
            DFT_G = np.array(molecule.get('DFTG'))
            DFT_A = [ num2element[Ei] for Ei in np.array(molecule.get('elements')) ]
            reac2 += Atoms(DFT_A, positions=DFT_G)
        else:
            fail=True
    for mol in Pmols:
        if mol in RPs:
            molecule = RPs[mol]
            DFT_G = np.array(molecule.get('DFTG'))
            DFT_A = [ num2element[Ei] for Ei in np.array(molecule.get('elements')) ]
            prod2 += Atoms(DFT_A, positions=DFT_G)
        else:
            fail=True
            
    if not fail:
        d1 = reac2.get_all_distances()
        d2 = prod2.get_all_distances()
        rows, cols = np.triu_indices(d1.shape[0], k=1)
        d1 = np.any( d1[rows, cols] <0.7 )
        rows, cols = np.triu_indices(d2.shape[0], k=1)
        d2 = np.any( d2[rows, cols] <0.7 )
        if np.any( [d1, d2] ):
            #print( Rind, Rmols, Pmols )
            pass
        elif np.all( reac2.symbols == ts.symbols ):
            print( Rind, Rmols, Pmols )
            #write( output_traj, [reac, ts, prod] )
    """
    if nnn>5:
        break
    else:
        nnn+=1
    """  
    
