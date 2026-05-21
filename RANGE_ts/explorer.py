# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.utility import read_trajectory, structure_difference

import numpy as np
from tqdm import tqdm
import os
from pathlib import Path

from ase.io import read, write
from ase.optimize import BFGS, MDMin, FIRE, LBFGS
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixedPlane, FixAtoms

from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate
from ase.mep import NEB, SingleCalculatorNEB
from ase.mep.neb import interpolate, idpp_interpolate

from sella import Sella, Constraints

import torch


class ts_searcher:
    def __init__(self, cutoff_length=1e9):
        self.cutoff_length = cutoff_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pair_tag = ''
        
    def get_rep_structures(self, traj, Force_group_off=False):
        if Force_group_off or "E_group" not in list(traj[0].info.keys()):
            rep_indice = np.arange( len(traj) )
        else:
            rep_indice = []
            used_E_and_XYZ = {}
            for n, atoms in enumerate(traj):
                E_group = atoms.info["E_group"]
                XYZ_sim = atoms.info["XYZ_similarity"]
                if E_group not in list(used_E_and_XYZ.keys()): # A new E group
                    used_E_and_XYZ[E_group] = [XYZ_sim]
                    rep_indice.append(n)
                else: # An exsiting E group
                    diff = XYZ_sim - np.asarray(used_E_and_XYZ[E_group])
                    if np.all( np.abs(diff)>0.1 ): # Not close enough to all exsiting structures
                        rep_indice.append(n)
                        used_E_and_XYZ[E_group].append( XYZ_sim )
        return rep_indice
    
    def validate_rp_pair(self, reac, prod, cutoff_disp, ener_diff, ener_cut):
        # Check if one reac and one prod can make a good pair. 
        # R and P should not have too big E difference
        if ener_diff > ener_cut:
            return False
        # check displacement from r to p
        disp_mic, disp_length = structure_difference(reac, prod) 
        index_sorted = np.argsort(disp_length) # displace from low to high
        disp_max3 = disp_length[ index_sorted[-3:] ]   # The biggest 3 disp
        # The biggest disp is small enough to consider reac and prod are almost the same
        if np.mean(disp_max3) > cutoff_disp or disp_max3[-1]<0.3:
            return False
        return True    
    
    def get_reaction_tag_from_input_states(self, input_path1, input_path2):
        input_path1 = os.path.basename(input_path1)
        input_path2 = os.path.basename(input_path2)
        stem1 = Path(input_path1).stem
        stem2 = Path(input_path2).stem
        output = f"{stem1}-AND-{stem2}"
        return output
    
    # data loading from RANGE output (db or xyz) or any xyz trajectory. Select proper part of structures
    def make_rp_pairs( self, input1, input2, cutoff_input1, cutoff_input2, cutoff_displacement=3, cutoff_energy=5):
        self.pair_tag = self.get_reaction_tag_from_input_states(input1, input2)
        traj_1, ener_1, name_1 = read_trajectory( input1 , num=cutoff_input1 )
        traj_2, ener_2, name_2 = read_trajectory( input2 , num=cutoff_input2 )
        # Check if there is Energy group info in the input frames, and determine the pool of structures for pairing
        reac_pool = self.get_rep_structures(traj_1)
        prod_pool = self.get_rep_structures(traj_2)
        print(f"Prepared unique states with sizes {len(reac_pool)} and {len(prod_pool)} for pairing")
        # Now start pairing with the new structure pool
        traj_pairs = []
        for i in tqdm(reac_pool, total=len(reac_pool), desc="Pairing: "):
            for j in prod_pool:        
                if ener_1 is not None and ener_2 is not None:
                    v = self.validate_rp_pair(traj_1[i], traj_2[j], cutoff_displacement, abs(ener_2[j]-ener_1[i]) , cutoff_energy)
                else:
                    v = self.validate_rp_pair(traj_1[i], traj_2[j], cutoff_displacement, 0, cutoff_energy)
                if v:
                    traj_pairs.append( [ traj_1[i], traj_2[j] ] )
        print(f"Finished piaring reactant/product states... Output pair length {len(traj_pairs)}")
        if len(traj_pairs)==0:
            raise ValueError('No pair was found... Check input trajectories or pair settings')
        else:
            self.pairs = traj_pairs

    def save_pairs( self, header='PAIR-'):
        r,p = [],[]
        for pair in self.pairs:
            r.append( pair[0] )
            p.append( pair[1] )        
        output_header = f"{header}-{self.pair_tag}"
        write( output_header+'_R.xyz', r)
        write( output_header+'_P.xyz', p)
    
    def read_pairs(self, input_R, input_P):
        print("Reading from previously generated file...")
        part1 = read(input_R, index=":")
        part2 = read(input_P, index=":")
        self.pairs  = [ [r,p] for r,p in zip(part1, part2) ]
        print( 'Finish reading: ', input_R, input_P, f' and get {len(self.pairs)} frames' ) 
        

    def load_predicted_TS(self, input_dict=None, input_R=None, input_TS=None, input_P=None, frames_max=None):
        print('Start loading trajectory data...')
        if input_dict is not None:
            data = input_dict['all_data']
            self.traj_R, self.traj_TS, self.traj_P = data[0],data[1],data[2]
        elif input_R is not None and input_TS is not None and input_P is not None:
            self.traj_R  = read(input_R, index=":")
            self.traj_TS = read(input_TS, index=":")
            self.traj_P  = read(input_P, index=":")
            if self.pair_tag=='':
                self.pair_tag = input_TS.replace('_TS.xyz','_')
            if frames_max is not None:
                self.traj_R = self.traj_R[:frames_max]
                self.traj_TS= self.traj_TS[:frames_max]
                self.traj_P = self.traj_P[:frames_max]
        else:
            raise ValueError('No valid input R, TS, and P sets')
        # Check TS sanity
        good_frame_id = []
        for n in range( len(self.traj_TS) ):
            dist = self.traj_TS[n].get_all_distances(mic=True)
            np.fill_diagonal(dist, 10)
            if np.all(dist>0.5):
                good_frame_id.append( n )
        self.traj_R = [ self.traj_R[i] for i in good_frame_id]
        self.traj_TS= [ self.traj_TS[i] for i in good_frame_id]
        self.traj_P = [ self.traj_P[i] for i in good_frame_id]
        print(f'Obtained {len(self.traj_TS)} TS structures. Tag: {self.pair_tag}')


    def pre_optimization(self, ase_calculator, FixAtomID=None, fmax=0.05, steps=50 ):
        print('Start optional pre-optimization...')
        # To pre-optimized the structure before TS optimization. We can freeze TS active part and relax the relax so that they don't need to be optimized in TS opt.
        preopt_TS = []
        for n,atoms in tqdm(enumerate(self.traj_TS), total=len(self.traj_TS), desc="Pre-optimization progress: "):
            if FixAtomID is not None:
                atoms.set_constraint( FixAtoms(indices=FixAtomID) )
            atoms.calc = ase_calculator
            dyn = BFGS(atoms, logfile=None )
            dyn.run( fmax=fmax, steps=steps )
            preopt_TS.append( atoms )
        self.traj_TS = preopt_TS

        
    def refine_TS(self, ase_calculator, refine_method, FixAtomID=None, fmax=0.05, steps=300 ,if_save_separated_trajectory=False, skip_first_N_frames=False ):
        print('Start TS optimization to refine TS and get energy...')
        dir_ts = f'separated_refined_TS_by_method_{refine_method}'
        os.makedirs(dir_ts, exist_ok=True)
        
        self.refined_traj_R, self.refined_traj_TS, self.refined_traj_P  = [],[],[]
        self.final_frames = []
        for n,atoms in tqdm(enumerate(self.traj_TS), total=len(self.traj_TS), desc="Refine TS progress: "):
            output_name = os.path.join( dir_ts, f'path_{n}.xyz' )
            if skip_first_N_frames:
                if n<skip_first_N_frames:
                    print(f"Skip {n} due to skip-N-frames setting is actived.")
                    continue
             
            atoms_R = self.traj_R[n]
            atoms_P = self.traj_P[n]
            pe_R = atoms_R.get_potential_energy()
            pe_P = atoms_P.get_potential_energy()
            atoms_R.calc = SinglePointCalculator(atoms_R, energy=pe_R)
            atoms_P.calc = SinglePointCalculator(atoms_P, energy=pe_P)
            
            if FixAtomID is not None:
                ase_constraint = FixAtoms(indices=FixAtomID)
                atoms.set_constraint( ase_constraint )
                atoms_R.set_constraint( ase_constraint )
                atoms_P.set_constraint( ase_constraint )
                moveAtomID = [ i for i in range(len(atoms)) if i not in FixAtomID ]
            else:
                moveAtomID = [ i for i in range(len(atoms)) ]
            atoms.calc = ase_calculator
            
            # Single point energy
            if refine_method in [0,'Singlepoint']: 
                pe_TS = atoms.get_potential_energy()
            # Saddle point optimization be Sella. Sella internally converts ASE constraints into its own format.
            elif refine_method in [1,'Sella']: 
                dyn = Sella(atoms)  #constraints=cons, trajectory='test_emt.traj',
                dyn.run( fmax=fmax, steps=steps )
                pe_TS = atoms.get_potential_energy()
            # Use Dimer method implemented in ASE
            elif refine_method in [2,'Dimer']: 
                mask = np.zeros( len(atoms) )
                mask[moveAtomID] = 1
                displacement = np.zeros( (len(atoms), 3) )
                displacement[moveAtomID] = displacement[moveAtomID]+0.1 

                d_control = DimerControl(initial_eigenmode_method='displacement', # or 'gauss', 
                                         displacement_method='vector', logfile=None,
                                         mask=mask.tolist() )
                                         #dimer_separation=0.01,)# 
                d_atoms = MinModeAtoms(atoms, d_control)
                d_atoms.displace(displacement_vector=displacement)
                with MinModeTranslate( d_atoms, logfile=None ) as opt: # trajectory='dimer.traj' 
                    opt.run(fmax=fmax, steps=steps )
                pe_TS = atoms.get_potential_energy()
            # NEB via ASE
            elif refine_method in [3,'NEB']:
                neb_output_path = os.path.join(dir_ts,f'neb_traj_history_{n}.traj') 
                print('Start from endpoints: ', pe_R, pe_P, pe_P-pe_R)
                
                insert_images = 3  # The inserted images between R and TS, and between TS and P. Total images length = insert_images*2 +1
                R_images = [ atoms_R.copy() for _ in range(insert_images) ]
                P_images = [ atoms_P.copy() for _ in range(insert_images) ]
                images = R_images + [ atoms.copy() ] + P_images
                # Constraint setup
                for image in images[1:-1]:
                    image.calc = ase_calculator
                    if FixAtomID is not None:
                        image.set_constraint( ase_constraint )
                # Create intermediate images
                #idpp_interpolate(images=images[:insert_images+1], mic=True, traj=None, log=None)#, apply_constraint=True )  # For TS-P only
                #idpp_interpolate(images=images[insert_images:], mic=True, traj=None, log=None)#, apply_constraint=True )    # For R-TS only
                interpolate(images=images[insert_images:], mic=True, apply_constraint=True)
                interpolate(images=images[:insert_images+1], mic=True, apply_constraint=True)
                
                if os.path.exists(output_name) :
                    print(f"Skip {n} because NEB trajectory output is found at {output_name}")
                    continue

                # No CI for faster run
                neb = NEB(images, allow_shared_calculator=True) # , method='improvedtangent'  climb=True
                dyn = FIRE(neb, trajectory=None, logfile=None)
                dyn.run(fmax=0.1, steps=100)
                # By this time, the structure should not show a very high energy. Otherwise, there might be something wrong
                energy = [ atoms.get_potential_energy() for atoms in images[1:-1] ] 
                if np.max(energy)-pe_R > 20:  # Not worthy to keep going because the energy is too high
                    print( f'Aborting {n} because the pre-TSopt shows a high energy of {np.max(energy)-pe_R}' )
                    continue
                
                # Continue with no CI
                #neb = NEB(images, allow_shared_calculator=True) 
                #dyn = FIRE(neb, trajectory=neb_output_path )
                # Then turn on CI for better result
                #neb = NEB(images, allow_shared_calculator=True, climb=True) # , method='improvedtangent' 
                #dyn = LBFGS(neb, trajectory=neb_output_path )#logfile=None )
                #converged = dyn.run(fmax=fmax, steps=steps)
                
                # A iterative way
                steps_per_iteration = 50
                iterations = int(steps/steps_per_iteration)
                last_energy = 1e9
                for n in range(iterations):
                    neb = NEB( images, allow_shared_calculator=True, climb=True ) 
                    dyn = FIRE( neb, trajectory=None , logfile=None ) # trajectory=neb_output_path 
                    converged = dyn.run( fmax=fmax, steps=steps_per_iteration )
                    if converged:
                        break
                    else:
                        energy = [ atoms.get_potential_energy() for atoms in images[1:-1] ]
                        e_max = np.max(energy)
                        dE = abs( (e_max-last_energy)/(last_energy+1e-12) )
                        print( 'Checking dE: ',dE )
                        if dE < 5e-6:
                            break
                        else:
                            last_energy = e_max

                energy = [ atoms.get_potential_energy() for atoms in images[1:-1] ] # Energy of images between two endpoints
                i = np.argmax( energy ) # The largest energy indicates the TS state
                pe_TS, atoms = energy[i], images[i+1]  # image+1 since we used images[1:-1]
                print( 'E_R, Images energy, dE_PR: ', pe_R, np.asarray(energy)-pe_R, pe_P-pe_R )
            else:
                raise ValueError('refine_method is not supported')
                
            atoms.calc = SinglePointCalculator(atoms, energy=pe_TS) # To avoid fake energy from the same calculator
            self.refined_traj_R.append( atoms_R )
            self.refined_traj_TS.append( atoms )
            self.refined_traj_P.append( atoms_P )
            
            if refine_method in [3,'NEB']:
                self.final_frames.append( [n, pe_R]+[e-pe_R for e in energy]+[pe_P-pe_R] )
            else:
                self.final_frames.append( [n, pe_R, pe_TS-pe_R, pe_P-pe_R] )
                
            # Save to individual file
            if if_save_separated_trajectory: #converged: #(pe_R+pe_P)/2 + 2 > pe1:
                if refine_method in [3,'NEB']:
                    output_traj = [atoms_R]
                    for en,im in zip(energy,images[1:-1]):
                        at = im.copy()
                        at.calc = SinglePointCalculator(at, energy=en)
                        output_traj.append( at )
                    output_traj.append( atoms_P )
                    write( output_name, output_traj )
                else:
                    write( output_name, [atoms_R, atoms, atoms_P] )
                
    def print_energies(self, file_name=None):
        print('Index, R, TSs-R, P-R')
        for f in self.final_frames:
            print( f"{f[0]:<6}" + '  '.join([f"{e:.3f}" for e in f[1:] ]) )
        if file_name is not None:
            with open(file_name, 'w') as f1:
                for f in self.final_frames:
                    f1.write(f"{f[0]:<6}" + '  '.join([f"{e:.3f}" for e in f[1:] ]) +'\n' )

    def save_refined_TS(self, output_header='refined_'):
        write( output_header + self.pair_tag+'_R.xyz' , self.refined_traj_R  )
        write( output_header + self.pair_tag+'_TS.xyz', self.refined_traj_TS )
        write( output_header + self.pair_tag+'_P.xyz' , self.refined_traj_P  )

