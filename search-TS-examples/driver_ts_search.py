# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNpredictor
from RANGE_ts.utility import read_trajectory, mix_rp, save_mix_rp, read_mix_rp
from RANGE_ts.model_nn import mGNN

import matplotlib.pyplot as plt
import numpy as np
import argparse, json

import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--model',   type=str, help='model path', default='next-master_model.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position during prediction', default='off') # off, on, both

parser.add_argument('--state1', type=str, help='state 1 trajectory path', default='state1.db')
parser.add_argument('--state2', type=str, help='state 2 trajectory path', default='state2.db')
#parser.add_argument('--equalAtoms', type=json.loads, help='A list of lists for equal atoms ID', default=[]) # e.g. [ [1,3], [7,8,9] ]

#args = parser.parse_args( )
model="C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/RANGE-TS/model-training/next-master_model.pt"
args = parser.parse_args( ['--model', model, '--state1', 'case-11-Propane_gC3N4/group-valid-01.xyz', '--state2', 'case-11-Propane_gC3N4/group-valid-02.xyz' ] )
print( args )

""" --- data loading from RANGE output (db or xyz) or any xyz trajectory. Select proper part of structures -------- """
reaction_tag = 'new'
traj_1, ener_1, name_1 = read_trajectory( args.state1 , num=3.0 )
traj_2, ener_2, name_2 = read_trajectory( args.state2 , num=3.0 )
input_data = mix_rp( traj_1, traj_2 , cutoff_disp=3 )
save_mix_rp( input_data, args.state1, args.state2 )  # Save mixed info

""" --- Or load from a previously generated data -------- """
#input_data = read_mix_rp('pair-valid-01-valid-02_r.xyz', 'pair-valid-01-valid-02_p.xyz')

""" --- Prediction  -------- """
predictor = GNNpredictor(args)
predictor.load_model(mGNN)
predictor.load_data( input_data , reaction_tag, mode='new')  
ts = predictor.make_prediction( skip_output_write=False )
#predictor.save_log()

#print( ts )

