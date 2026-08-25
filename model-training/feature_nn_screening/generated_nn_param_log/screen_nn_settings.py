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
#print( 'Input args: ', args )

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
name_tag1 = 'trans1x'
input_xyz1 = get_trajectory_from_path( data_dir=data_info[name_tag1][0], split_path=data_info[name_tag1][1] )
name_tag2 = 'oc20neb'
input_xyz2 = get_trajectory_from_path( data_dir=data_info[name_tag2][0], split_path=data_info[name_tag2][1] )
name_tag3 = 'bothset'
input_xyz3 = merge_two_input(input_xyz1, input_xyz2, 600, 1e9)

input_xyz , name_tag = input_xyz2 , name_tag2

print( '\n ================== Start of this item ================= \n', args )
trainer = GNNtrainer(args) 
trainer.prepare_data( input_xyz , name_tag, if_rp_swap_included=False) # , data_save_path=f'data_active_{name_tag}_traj' )
trainer.prepare_model( AttnGNN, lr_start=1e-3, weight_decay=5e-5 ) 
trainer.train_model( patience_max=20 , max_epochs=3000)
trainer.test_model()
print( '\n ================= End of this item ================= \n', )

exit()

""" --- training  -------- """
features = [64] #[36,49,64] #[25,36,49,64,100]
cutoffs = [3,4,5]

layer_width = [8,16,32,64,128]
layer_depth = [1,2,3]

for f in features:  # loop feature
    for Ra in cutoffs: # loop Ra
        for Rg in cutoffs: # loop Rg
            for width in layer_width:
                for depth in layer_depth:
                    args.feature = f
                    args.cutoff_active = Ra
                    args.cutoff_graph  = Rg
                    args.hidden = width
                    args.nlayer = depth
                    print( '\n ================== Start of this item ================= \n', args )
                    trainer = GNNtrainer(args) 
                    trainer.prepare_data( input_xyz , name_tag, if_rp_swap_included=False) # , data_save_path=f'data_active_{name_tag}_traj' )
                    trainer.prepare_model( AttnGNN, lr_start=1e-3, weight_decay=5e-5 ) 
                    trainer.train_model( patience_max=20 , max_epochs=3000)
                    trainer.test_model()
                    print( '\n ================= End of this item ================= \n', )


