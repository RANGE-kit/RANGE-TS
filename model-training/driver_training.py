# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNtrainer, get_trajectory_from_path, merge_two_input
from RANGE_ts.model_nn import mGNN, AttnGNN

#import matplotlib.pyplot as plt
import numpy as np
import argparse
#import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


# Set the seed for reproducibility
#np.random.seed(142)

""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--feature', type=int, default=36, help='max feature size')
parser.add_argument('--cutoff_active', type=float, default=5.0,  help='cutoff for active atoms')
parser.add_argument('--cutoff_graph',  type=float, default=5.0,  help='cutoff for graph neighbor')
parser.add_argument('--hidden',  type=int, default=32, help='hidden layer size')
parser.add_argument('--nlayer',  type=int, default=3,  help='Num of layers')
parser.add_argument('--force_model',  type=str, default='master_model.pt',  help='Force restart from a model')

args = parser.parse_args()
print( 'Input args: ', args )

""" --- data selection  -------- """
root_path = '../Converted_dataset/'
data_info = {'trans1x': [os.path.join(root_path,'transition1x_TS/'),  
                         os.path.join(root_path,'split_index_transition1x_TS.json')
                         ],
             'oc20neb': [os.path.join(root_path,'oc20neb_TS_IndexCheckedForTS/'),
                         os.path.join(root_path,'split_index_oc20neb_TS_IndexCheckedForTS.json')
                         ],
             }

# Final input: pick one
name_tag1 = 'trans1x'
input_xyz1 = get_trajectory_from_path( data_dir=data_info[name_tag1][0], split_path=data_info[name_tag1][1] )

name_tag2 = 'oc20neb'
input_xyz2 = get_trajectory_from_path( data_dir=data_info[name_tag2][0], split_path=data_info[name_tag2][1] )

name_tag3 = 'bothset'
input_xyz3 = merge_two_input(input_xyz1, input_xyz2, 600, 1e9)

input_xyz , name_tag = input_xyz3 , name_tag3

""" --- training  -------- """
trainer = GNNtrainer(args) 
#trainer.natural_cutoff_scale = 1.5
trainer.prepare_data( input_xyz , name_tag, if_rp_swap_included=True) # , data_save_path=f'data_active_{name_tag}_traj' )
if name_tag == 'bothset':
    print('Tuning a model...')
    trainer.prepare_model( mGNN, lr_start=1e-4, weight_decay=1e-3 ) # 1e-3,1e-4(5e-5) for training, 1e-4,1e-3 for tuning
else:
    print('Training a model...')
    trainer.prepare_model( mGNN, lr_start=5e-3, weight_decay=5e-5 ) # 1e-3,1e-4(5e-5) for training, 1e-4,1e-3 for tuning
trainer.train_model( patience_max=20 )
#trainer.test_model()

