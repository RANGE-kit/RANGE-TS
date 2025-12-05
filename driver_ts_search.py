# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNpredictor
from RANGE_ts.utility import read_atoms_from_db, read_atoms_from_xyz, mix_rp

import matplotlib.pyplot as plt
import numpy as np
import argparse

import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--feature', type=int, default=64, help='max feature size')
parser.add_argument('--cutoff_active', type=float, default=5.0,  help='cutoff for active atoms')
parser.add_argument('--cutoff_graph',  type=float, default=5.0,  help='cutoff for graph neighbor')
parser.add_argument('--model',   type=str, help='model path', default='next-master_model.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position during prediction', default='off') # off, on, both

parser.add_argument('--reactants', type=str, help='reactant db path', default='reactants.db')
parser.add_argument('--products', type=str, help='product db path', default='products.db')

args = parser.parse_args( )
print( args )

""" --- data loading from RANGE output db and select part of structures -------- """
reaction_tag = 'new'
reactants, ener_r, name_r = read_atoms_from_xyz( args.reactants , num=1.0 )
products , ener_p, name_p = read_atoms_from_xyz( args.products , num=1.0 )

input_data = mix_rp( reactants, products , cutoff_disp=3 )

""" --- Prediction  -------- """
predictor = GNNpredictor(args)
predictor.load_model()
predictor.load_data( input_data , reaction_tag, mode='new')  
ts = predictor.make_prediction( skip_output_write=False )
#predictor.save_log()

#print( ts )

