# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNpredictor
from RANGE_ts.model_nn import mGNN

#import matplotlib.pyplot as plt
#import numpy as np
import argparse
#import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--model',   type=str, help='model path', default='next-master_model.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position', default='off') # off, on, both

#args = parser.parse_args( )
args = parser.parse_args( ['--model', '../model-training/next-single-master_model.pt'] )

print( 'Input args: ', args )

""" --- data selection  -------- """

structure_path = '../../Converted_dataset/'
#structure_path = '/global/cfs/cdirs/m3269/difan/transition_state/RANGE-TS/Converted_dataset/'
data_path1 = 'transition1x_TS/'  # about 10k
data_path3 = 'oc20neb_TS_IndexCheckedForTS/' # about 600
input_structure_path1 = structure_path + data_path1
input_structure_path3 = structure_path + data_path3
input_xyz1 = sorted([ os.path.join(input_structure_path1,f) for f in os.listdir(input_structure_path1) if '.xyz' in f ])
input_xyz3 = sorted([ os.path.join(input_structure_path3,f) for f in os.listdir(input_structure_path3) if '.xyz' in f ])
# Colin
#data_path21 = 'Colin_b97d3/'
data_path21 = 'Colin_wb97xd3/'
input_structure_path21 = structure_path + data_path21
input_xyz21 = sorted([ os.path.join(input_structure_path21,f) for f in os.listdir(input_structure_path21) if '.xyz' in f ])

# Final input: pick one
#input_xyz , name_tag = input_xyz1 , 'trans1x'
input_xyz , name_tag = input_xyz3 , 'oc20neb'
#input_xyz , name_tag = [input_xyz1, input_xyz3] , 'bothset'
#input_xyz , name_tag = input_xyz21 , 'colinb97'

#input_xyz = input_xyz[:10000]

"""
# For TS guess
structure_path = '../../TSguess_dataset_T1X/'
input_xyz, name_tag = sorted([ os.path.join(structure_path,f) for f in os.listdir(structure_path) if '.xyz' in f ]) , 'guessT1X'
"""
""" --- Prediction  -------- """
predictor = GNNpredictor(args)
predictor.load_model(mGNN)
predictor.load_data( input_xyz , name_tag, mode='dataset')  # mode='dataset' or 'new'
predictor.make_prediction( skip_output_write=True )
#predictor.save_log()
