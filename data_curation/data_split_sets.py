# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.model_trainer_predictor import split_data

import numpy as np
import argparse
import json

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


""" --- Parameter parser -------- """
parser = argparse.ArgumentParser()
parser.add_argument('--input_dir',  type=str, default='', help ='Input path containing all trajectory')
parser.add_argument('--output_file', type=str, default='', help='Output path name')
args = parser.parse_args()
print( 'Input args: ', args )

""" --- data process  -------- """
if args.input_dir=='': 
    raise ValueError('Input definition unassigned.')
else:
    input_dir = args.input_dir
    if args.output_file=='':
        output_file = 'split_index_'+input_dir.replace('/','')
    else:
        output_file= args.output_file

    if output_file[-5:]!='.json':
        output_file += '.json'

#input_xyz = sorted([ os.path.join(input_dir,f) for f in os.listdir(input_dir) if '.xyz' in f ])
input_xyz = sorted([ f for f in os.listdir(input_dir) if '.xyz' in f ])
# train/val/test/ = 6/2/2, with random seed
input_data = split_data(input_xyz, test_size=0.2, val_size=0.2, seed=124 ) 

with open(output_file, 'w') as json_file:
    json.dump(input_data, json_file, indent=4)

