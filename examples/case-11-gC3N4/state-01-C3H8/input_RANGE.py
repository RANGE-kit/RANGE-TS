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
xyz_path = '../'
comp1 = os.path.join(xyz_path, 'mace-opted-box32singlelayer-C3N4-surf-Pt4.xyz' )
comp2 = os.path.join(xyz_path, 'C3H8-propane.xyz')

input_molecules = [ comp1, comp2 ]
input_num_of_molecules = [1,1]

#input_constraint_type = ['at_position','on_surface']
#input_constraint_value = [(),(0, (1.5,2.0), 0, 1) ]
input_constraint_type =  [ 'at_position', 'in_box' ]
input_constraint_value = [ (), [7.3, 11.6, 15.5, 14.1, 19.2, 20.8,  9.3, 14.3, 15.5, 12.1, 17.2, 17.8] ]

print( "Step 1: Setting cluster" )
# Set the cluster structure
cluster = cluster_model(input_molecules, input_num_of_molecules, 
                        input_constraint_type, input_constraint_value,
                        pbc_box=(21.404922 , 24.706836 , 30.27529),
                        )
cluster_template, cluster_boundary, cluster_conversion_rule = cluster.generate_bounds()

# Constraint
cluster_atoms = Atoms()
for at in cluster_template:
    cluster_atoms += at
#ase_constraint = FixedPlane( [at.index for at in cluster_atoms if at.position[2]<2 ],  direction=[0, 0, 1] )
#ase_constraint = FixAtoms(indices=[at.index for at in cluster_atoms if at.position[2]<7 ])
ase_constraint = FixAtoms( indices=[at.index for at in cluster_atoms if at.symbol == 'N'] )

print( "Step 2: Setting calculator" )
# Set the way to compute energy
coarse_opt_parameter = dict(coarse_calc_eps='UFF', coarse_calc_sig='UFF', coarse_calc_chg=0,
                            coarse_calc_step=20, coarse_calc_fmax=10, coarse_calc_constraint=ase_constraint)
geo_opt_parameter = dict(fmax=0.05, steps=300)#, ase_constraint=ase_constraint)

# for ASE
#ase_calculator = XTB(method="GFN2-xTB") 
model_path = '/global/homes/z/zdf/software/mace-mpa-0-medium.model'
ase_calculator = mace_mp(model=model_path, dispersion=False, default_dtype="float64", device='cuda')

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

print( "Step 4: See results: use analysis script" )
