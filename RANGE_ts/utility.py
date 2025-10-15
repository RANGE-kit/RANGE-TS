# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""


import os


def determine_model_name(model_pt_header):
    current_model = sorted([ f for f in os.listdir('./') if model_pt_header in f and '.pt' in f ])
    if len(current_model)==0:
        current_model = None
        next_model = model_pt_header+'-000.pt'
    else:
        current_model = current_model[-1]
        ind = current_model.split('-')[-1]  # xxx.pt
        ind = int(ind[:-3]) + 1 # xxx+1
        next_model = model_pt_header +'-'+ str(ind).rjust(3, '0') + '.pt'  
    return current_model , next_model

