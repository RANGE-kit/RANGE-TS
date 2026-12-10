# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import GNNpredictor, get_trajectory_from_path
from RANGE_ts.model_nn import mGNN, AttnGNN, AttnEdgeUpdateGNN, PairedEGNN

#import matplotlib.pyplot as plt
#import numpy as np
import argparse
#import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--model',   type=str, help='model path', default='model.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position', default='off') # off, on, both

args = parser.parse_args( )
#args = parser.parse_args( ['--model', '../model-training/master_model.pt'] )
#args = parser.parse_args( ['--model', '../model-training/next-master_model.pt'] )
print( 'Input args: ', args )

""" --- data selection  -------- """
root_path = '../Converted_dataset/'
data_info = {'trans1x': [os.path.join(root_path,'transition1x_TS/'),
                         os.path.join(root_path,'split_index_transition1x_TS.json')
                         ],
             'oc20neb': [os.path.join(root_path,'oc20neb_TS_IndexCheckedForTS/'),
                         os.path.join(root_path,'split_index_oc20neb_TS_IndexCheckedForTS.json')
                         ],
             'colinb97':[os.path.join(root_path,'Colin_wb97xd3/'),
                         os.path.join(root_path,'split_index_Colin_wb97xd3.json')
                         ],
             }

# Final input: pick one
#name_tag = 'trans1x'
#name_tag = 'oc20neb'
name_tag = 'colinb97'
input_xyz = get_trajectory_from_path( data_dir=data_info[name_tag][0], split_path=data_info[name_tag][1] )

#args.model = ["next-best_gnn-trans1x-seed11-f36-Ra5.0-noRPswapped-Rg5.0-nsize3-hsize32-gen000.pt",
#              "next-best_gnn-trans1x-seed22-f36-Ra5.0-noRPswapped-Rg5.0-nsize3-hsize32-gen000.pt",
#              "next-best_gnn-trans1x-seed33-f36-Ra5.0-noRPswapped-Rg5.0-nsize3-hsize32-gen000.pt"
#              ]

""" --- Prediction  -------- """
predictor = GNNpredictor(args)
#predictor.load_model( AttnGNN )
#predictor.load_model( AttnEdgeUpdateGNN )

#predictor.load_models( PairedEGNN )
predictor.load_model( PairedEGNN )
predictor.load_data( input_xyz , name_tag,  mode='dataset')  # mode='dataset' or 'new'
predictor.make_prediction( skip_output_write=True, simple_interpolation=True )
#predictor.save_log()

