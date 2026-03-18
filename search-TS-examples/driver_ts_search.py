# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNpredictor
from RANGE_ts.model_nn import mGNN, AttnGNN
from RANGE_ts.explorer import ts_searcher

#import matplotlib.pyplot as plt
import numpy as np
import argparse, json

#import torch

from mace.calculators import MACECalculator, mace_mp

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--model',   type=str, help='model path', default='next-master_model.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position during prediction', default='off') # off, on, both
parser.add_argument('--state1', type=str, help='state 1 trajectory path', default='state1.db')
parser.add_argument('--state2', type=str, help='state 2 trajectory path', default='state2.db')
#parser.add_argument('--equalAtoms', type=json.loads, help='A list of lists for equal atoms ID', default=[]) # e.g. [ [1,3], [7,8,9] ]

#args = parser.parse_args()
model= "C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/RANGE-TS/model-training/models-attnGNN/next-master_model.pt"
args = parser.parse_args( ['--model', model, '--state1', 'good-valid-03.xyz', '--state2', 'good-valid-04.xyz' ] )
print( args )

""" Workflow:
Use searcher to make R/P pairs
Use predictor to get TS for each R/P pair
Use searcher again to refine TS by calculations
"""

""" ---- Step 1: Make R/P pairs ---- """
ts_search = ts_searcher()

# Use cutoff_input to limit the range structures. Use cutoff_displacement to control the pairing limit
ts_search.make_rp_pairs( input1=args.state1, input2=args.state2, cutoff_input1=1.0, cutoff_input2=1.0, cutoff_displacement=2)

""" ---- Step 2: Predict TS ---- """
predictor = GNNpredictor(args)
predictor.load_model(AttnGNN)
predictor.load_data( ts_search.pairs , ts_search.pair_tag, mode='new')  
predictor.make_prediction( skip_output_write=False )
#predictor.save_log()
#exit()

""" ---- Step 3 if needed: Refine TS ---- """
# Load the structure back into the search module
ts_search.load_predicted_TS(predictor.data)
# Or, if we already have the R, TS, P info, we can load directly
#ts_search.load_predicted_TS(input_R='OUTPUT_good-valid-03-AND-good-valid-04_RP_all_data_R.xyz', 
#                            input_TS='OUTPUT_good-valid-03-AND-good-valid-04_RP_all_data_TS.xyz', 
#                            input_P='OUTPUT_good-valid-03-AND-good-valid-04_RP_all_data_P.xyz',
#                            )

model_path = '../mace-mpa-0-medium.model'
ase_calculator = mace_mp(model=model_path, dispersion=True, default_dtype="float64", device='cuda')

# If we want to fix certrain atoms, we need to provide a list of specific atom indice
# For optional pre-optimization, e.g., we freeze TS part and pre-optimize the other parts.
Pt_min = np.min([ at.index for at in ts_search.traj_TS[0] if at.symbol=='Pt' ])
FrozenAtoms = [ at.index for at in ts_search.traj_TS[0] if at.symbol in ['N','Pt'] or at.index>Pt_min ]
#ts_search.pre_optimization( ase_calculator, FixAtomID=FrozenAtoms, fmax=0.5, steps=50 )

# For TS opt using calculator, there are several refine_method:
# 0 = single point energy ; 1 = Sella module ; 2 = Dimer method via ASE ; 3 = NEB via ASE
FrozenAtoms = [ at.index for at in ts_search.traj_TS[0] if at.symbol in ['N','Pt'] or at.index<Pt_min ]
ts_search.refine_TS( ase_calculator, refine_method=0, FixAtomID=FrozenAtoms, fmax=0.05, steps=300, if_save_separated_trajectory=True )

# Save some results
ts_search.save_refined_TS()
ts_search.print_energies()

