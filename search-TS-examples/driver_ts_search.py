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
model= "/global/cfs/cdirs/m3269/difan/transition_state/RANGE-TS/model-training/next-master_model.pt"
args = parser.parse_args( ['--model', model, '--state1', 'group-valid-03.xyz', '--state2', 'group-valid-04.xyz' ] )
print( args )

""" Workflow:
Use searcher to make R/P pairs
Use predictor to get TS for each R/P pair
Use searcher again to refine TS by calculations
"""
# Make R/P pairs
ts_search = ts_searcher()

ts_search.make_rp_pairs( input1=args.state1, input2=args.state2, cutoff_input1=3.0, cutoff_input2=3.0, cutoff_displacement=2)

# Predict TS
predictor = GNNpredictor(args)
predictor.load_model(mGNN)
predictor.load_data( ts_search.pairs , ts_search.pair_tag, mode='new')  
predictor.make_prediction( skip_output_write=False )
#predictor.save_log()

# Refine TS
ts_search.load_predicted_TS(predictor.data)
exit()

ts_search.load_predicted_TS(input_R='OUTPUT_group-valid-01-AND-group-valid-02_RP_all_data_R.xyz', 
                            input_TS='OUTPUT_group-valid-01-AND-group-valid-02_RP_all_data_TS.xyz', 
                            input_P='OUTPUT_group-valid-01-AND-group-valid-02_RP_all_data_P.xyz',
                            )
model_path = '/global/cfs/cdirs/m4621/difan/mace_foundation_models/mace-mpa-0-medium.model'
ase_calculator = mace_mp(model=model_path, dispersion=True, default_dtype="float64", device='cuda')
# If we want to fix certrain atoms, we need to provide a list of specific atom indice
# For optional pre-optimization, customize setting
Pt_min = np.min([ at.index for at in ts_search.traj_TS[0] if at.symbol=='Pt' ])
FrozenAtoms = [ at.index for at in ts_search.traj_TS[0] if at.symbol in ['N','Pt'] or at.index>Pt_min ]
ts_search.pre_optimization( ase_calculator, FixAtomID=FrozenAtoms)
# For TS opt using calculator
FrozenAtoms = [ at.index for at in ts_search.traj_TS[0] if at.symbol in ['N','Pt'] or at.index<Pt_min ]
ts_search.refine_TS( ase_calculator, refine_method=2, FixAtomID=FrozenAtoms )

ts_search.save_refined_TS()
ts_search.print_energies()

