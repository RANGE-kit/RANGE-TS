# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNtrainer
from RANGE_ts.model_nn import mGNN

#import matplotlib.pyplot as plt
import numpy as np
import argparse
#import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Set the seed for reproducibility
np.random.seed(142)

""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--feature', type=int, default=64, help='max feature size')
parser.add_argument('--cutoff_active', type=float, default=5.0,  help='cutoff for active atoms')
parser.add_argument('--cutoff_graph',  type=float, default=5.0,  help='cutoff for graph neighbor')
parser.add_argument('--hidden',  type=int, default=24, help='hidden layer size')
parser.add_argument('--nlayer',  type=int, default=2,  help='Num of layers')
parser.add_argument('--force_model',  type=str, default='master_model.pt',  help='Force restart from a model')

args = parser.parse_args()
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

# Final input: pick one
input_xyz , name_tag = input_xyz1 , 'trans1x'
#input_xyz , name_tag = input_xyz3 , 'oc20neb'
#input_xyz , name_tag = [ np.random.choice( input_xyz1, size=400, replace=False).tolist(), input_xyz3] , 'bothset'
#input_xyz = input_xyz[:100]

"""
# For TS guess
structure_path = '../../TSguess_dataset_T1X/'
input_xyz, name_tag = sorted([ os.path.join(structure_path,f) for f in os.listdir(structure_path) if '.xyz' in f ]) , 'guessT1X'
"""
""" --- training  -------- """
trainer = GNNtrainer(args, input_xyz , name_tag)
trainer.batch_size = 128
trainer.prepare_data( if_rp_swap_included=True )
trainer.prepare_model( mGNN, force_lr=1e-3, force_weight_decay=1e-4 ) # 1e-3,1e-4 for training, 1e-4,1e-3 for tuning
trainer.train_model( patience_max=50 )
trainer.test_model()

