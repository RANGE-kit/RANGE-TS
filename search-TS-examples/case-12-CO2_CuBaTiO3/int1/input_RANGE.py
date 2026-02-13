# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 09:09:47 2025

@author: d2j
"""

from RANGE_go.ga_abc import GA_ABC
from RANGE_go.cluster_model import cluster_model
from RANGE_go.energy_calculation import energy_computation

import numpy as np
#import matplotlib.pyplot as plt
import os

#from ase.visualize import view
#from ase.visualize.plot import plot_atoms
#from ase.io import read, write

from xtb.ase.calculator import XTB
from mace.calculators import MACECalculator, mace_anicc, mace_mp, mace_off

from ase import Atoms
from ase.constraints import FixedPlane, FixAtoms


print("Step 0: Preparation and user input")
# Environment setup
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Provide user input
xyz_path = '../xyz_structures'
comp1 = os.path.join(xyz_path, 'BaTiO3_Cu13.xyz' )
comp2 = os.path.join(xyz_path, 'CO2.xyz')
comp3 = os.path.join(xyz_path, 'H.xyz')

input_molecules = [ comp1, comp2, comp3 ]
input_num_of_molecules = [1,1,2]

box_region = [-4.7, -4.3, 8.0, 4.5, 4.2, 11.9,  -3.7, -3.3, 8.0, 3.5, 3.2, 10.9]
input_constraint_type =  [ 'at_position', 'in_box', 'in_box' ]
input_constraint_value = [ (), box_region, box_region ]

print( "Step 1: Setting cluster" )
# Set the cluster structure
cluster = cluster_model(input_molecules, input_num_of_molecules, 
                        input_constraint_type, input_constraint_value,
                        pbc_box=(20.26028, 20.26028, 32.13928),
                        )
cluster_template, cluster_boundary, cluster_conversion_rule = cluster.generate_bounds()

# Constraint
ase_constraint = FixAtoms( indices=[at.index for at in cluster.system_atoms if at.symbol in ['Ba','Ti'] ] )

print( "Step 2: Setting calculator" )
# Set the way to compute energy
coarse_opt_parameter = dict(coarse_calc_eps='UFF', coarse_calc_sig='UFF', coarse_calc_chg=0,
                            coarse_calc_step=20, coarse_calc_fmax=10, coarse_calc_constraint=ase_constraint)
geo_opt_parameter = dict(fmax=0.05, steps=300, ase_constraint=ase_constraint)

# for ASE
#ase_calculator = XTB(method="GFN2-xTB")
model_path = '/global/cfs/cdirs/m4621/difan/mace_foundation_models/mace-mh-1.model'
ase_calculator = mace_mp(model=model_path, dispersion=True, default_dtype="float64", device='cuda', head='omat_pbe')

#geo_opt_parameter = dict(fmax=0.02, steps=500)
computation = energy_computation(templates = cluster_template, 
                                 go_conversion_rule = cluster_conversion_rule, 
                                 calculator = ase_calculator,
                                 calculator_type = 'ase', 
                                 geo_opt_para = geo_opt_parameter, # None = single point calc, 
                                 # Below are for coarse optimization
                                 if_coarse_calc = True, 
                                 coarse_calc_para = coarse_opt_parameter,
                                 save_output_level = 'Simple',
                                 check_structure_sanity = (cluster,[1]), 
                                 )

"""
# for external xTB
xtb_exe_path = '/global/homes/z/zdf/bin/xtb'
calculator_command_line = xtb_exe_path + " --gfn2  {input_xyz} --opt normal --cycles 500 --iterations 1000 "
geo_opt_control_line = dict(method='xTB')
computation = energy_computation(templates = cluster_template, 
                                 go_conversion_rule = cluster_conversion_rule, 
                                 calculator = calculator_command_line,
                                 calculator_type = 'external', 
                                 geo_opt_para = geo_opt_control_line ,
                                 # Below are for coarse optimization
                                 if_coarse_calc = True, 
                                 coarse_calc_para = coarse_opt_parameter,
                                 save_output_level = 'Simple',
                                 )
"""
# Put together and run the algorithm
output_folder_name = 'results'
print( f"Step 3: Run. Output folder: {output_folder_name}" )
optimization = GA_ABC(computation.obj_func_compute_energy, cluster_boundary,
                      colony_size=20, limit=40, max_iteration=100, 
                      ga_interval=1, ga_parents=10, mutate_rate=0.5, mutat_sigma=0.05,
                      output_directory = output_folder_name,
                      # Restart option
                      restart_from_pool = 'structure_pool.db',
                      )
optimization.run(print_interval=1, if_return_results=False)

