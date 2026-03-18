# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNtrainer, get_trajectory_from_path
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


""" --- data selection  -------- """
root_path = '../../Converted_dataset/'
data_info = {'trans1x': [os.path.join(root_path,'transition1x_TS/'),  
                         os.path.join(root_path,'split_index_transition1x_TS.json')
                         ],
             'oc20neb': [os.path.join(root_path,'oc20neb_TS_IndexCheckedForTS/'),
                         os.path.join(root_path,'split_index_oc20neb_TS_IndexCheckedForTS.json')
                         ],
             }

# Final input: pick one
name_tag = 'trans1x'
input_xyz = get_trajectory_from_path( data_dir=data_info[name_tag][0], split_path=data_info[name_tag][1] )
#name_tag = 'oc20neb'
#input_xyz = get_trajectory_from_path( data_dir=data_info[name_tag][0], split_path=data_info[name_tag][1] )


features = [25,36,49,64,100]
cutoffs = [3,4,5]
nat_cutoff_scaler = [1.0, 1.5, 2.0]

for f in features:
    #for c in cutoffs:
    for c in nat_cutoff_scaler:
        args.feature = f
        args.cutoff_active = c
        print( 'Input args: ', args )
        trainer = GNNtrainer(args) 
        trainer.natural_cutoff_scale = c
        trainer.prepare_data( input_xyz , name_tag, if_rp_swap_included=False) 

