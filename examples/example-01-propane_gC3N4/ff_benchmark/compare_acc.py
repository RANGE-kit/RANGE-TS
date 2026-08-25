import sys, os, argparse
#from mace.calculators import MACECalculator, mace_anicc, mace_mp, mace_off
#from ase.optimize import BFGS
from ase.io import read, write
import numpy as np
from scipy.stats import pearsonr
from scipy import stats

import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, default='./' ) 
parser.add_argument('--output', type=str, default='' ) 
parser.add_argument('--exclude_id', type=int, nargs="+", default='-1' ) 
parser.add_argument('--exclude_type', type=str, nargs="+", default='X' ) 
args = parser.parse_args()

def color_density(x,y):
    x= np.array(x)
    y= np.array(y)
    xy = np.vstack([x, y])
    z = stats.gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]
    return x,y,z

def get_elements(job_path, xyz='geo-pos-1.xyz', selection_args=None):
    atoms =  read( os.path.join(job_path,xyz),index="-1")
    elements = atoms.get_chemical_symbols()
    
    exclude_element, exclude_index = [],[]
    if selection_args is not None:
        if selection_args.exclude_id != -1:
            exclude_index = selection_args.exclude_id
            exclude_index = np.arange( exclude_index[0], exclude_index[1], 1)
        if selection_args.exclude_type != 'X':
            exclude_element = selection_args.exclude_type
    
    element_dict = { k:[] for k in sorted(list(set(elements))) if k not in exclude_element }
    
    for n,e in enumerate(elements):
        if n not in exclude_index and e in element_dict:
            element_dict[e].append( n )
            
    element_dict = {k: v for k, v in element_dict.items() if len(v)>0 }
    return  element_dict

def compute_e_f_diff(tag):
    both_energy = tag+'-energy.npy'
    both_force  = tag+'-force.npy'
    #both_energy = os.path.join(job_path, both_energy)
    #both_force  = os.path.join(job_path, both_force)

    #print(" Read energy and force " )
    both_force = np.load( both_force )
    both_energy= np.load( both_energy )
    mace_energy, cp2k_energy = both_energy.T
    mace_force, cp2k_force = both_force[0], both_force[1]

    #print("Unit conversion")
    cp2k_force = cp2k_force*51.4221  # Hatree/Bohr to eV/A
    cp2k_energy = cp2k_energy*27.2114 # Hatree to eV
    #print( 'E length: ', len(cp2k_energy) )    

    return cp2k_energy, mace_energy, cp2k_force, mace_force


job_dir = args.input

tags = []
frames = [os.path.join(job_dir,j) for j in os.listdir(job_dir) if "_captured_frames" in j ]

for frame in frames:
    tags += [ f.replace("-energy.npy",'') for f in os.listdir(frame) if "-energy.npy" in f ]
tags = sorted( list(set(tags)) )

elements = get_elements( frames[0] , selection_args=args )
print('Elements to consider: ', list(elements.keys()) )

colors = ['r','orange','lightblue','lightgreen','g','c','purple','darkblue','m']

row = len(tags)
col = len(elements)+1
fig, axs = plt.subplots(row,col,figsize=(3.5*col,3*row), tight_layout=True)

for nr, tag in enumerate(tags):
    print( nr, tag )
    #e1, e2, f1, f2 = compute_e_f_diff(tag)
    e1, e2, f1, f2 = [],[],[],[]
    for f in frames:
        frame_e1, frame_e2, frame_f1, frame_f2 = compute_e_f_diff( os.path.join(f,tag) ) 
        
        # E plot: 
        frame_e1 = frame_e1[::10]
        frame_e2 = frame_e2[::10]
        #frame_e1 = frame_e1- np.mean(frame_e1)
        #frame_e2 = frame_e2- np.mean(frame_e2)
        #print(frame_e1, frame_e2)
        
        # F plot: selected frames
        if len(frame_f1)>30:
            interval = int( len(frame_f1)/30 )
            frame_idx = np.arange(0, len(frame_f1), interval )
        else:
            frame_idx = np.arange( len(frame_f1) )
        frame_idx = frame_idx[:1]
        frame_f1 = frame_f1[frame_idx]
        frame_f2 = frame_f2[frame_idx]
        
        if len(e1)==0:
            e1 = frame_e1.copy()
            e2 = frame_e2.copy()
            f1 = frame_f1.copy()
            f2 = frame_f2.copy()
        else:
            e1 = np.concatenate([e1, frame_e1], axis=0)
            e2 = np.concatenate([e2, frame_e2], axis=0)
            f1 = np.concatenate([f1, frame_f1], axis=0)
            f2 = np.concatenate([f2, frame_f2], axis=0)
            
    # ------------- Plot E in column 0 ------------ #
    #print( e1.shape )
    e1_shift = e1 -np.mean(e1) 
    e2_shift = e2 -np.mean(e2) 
    focus = np.all([ -8<e1_shift, e1_shift<8 ],axis=0)
    e1_shift = e1_shift[focus]
    e2_shift = e2_shift[focus]
    emin,emax = np.amin((e1_shift,e2_shift))-0.5, np.amax((e1_shift,e2_shift))+0.5

    axs[nr][0].scatter( e1_shift, e2_shift, ec='gray', fc='pink', marker='o', s=10, label='', alpha=0.8)
    axs[nr][0].plot( [emin,emax] , [emin,emax], color='gray', lw=1, ls='--' )
    axs[nr][0].set_xlim([ emin,emax ])
    axs[nr][0].set_ylim([ emin,emax ])

    axs[nr][0].tick_params(direction='in',labelsize='8')
    axs[nr][0].set_xlabel('DFT energy (eV)',fontsize=10) ## input X name
    axs[nr][0].set_ylabel('Force field energy (eV)',fontsize=10) ## input Y name
    axs[nr][0].set_title('Energy by \n'+tag, fontsize=10)

    ## Fitting information
    #print("Fitting E...")
    a, b = np.polyfit(e1_shift, e2_shift, 1)
    y_fit = a*e1_shift + b
    r, _  = pearsonr(e2_shift, y_fit)
    mae  = mean_absolute_error(e2_shift, y_fit)
    rmse = mean_squared_error(e2_shift, y_fit, squared=False)
    text_line = f"R$^2$: {r:.3f}\nRMSE: {rmse:.3f}\nMAE: {mae:.3f}"
    axs[nr][0].text(0.1, 0.7, text_line, style='italic', fontsize=8, transform = axs[nr][0].transAxes, backgroundcolor='white', color='k' )

    # ------------- Plot F in column 1 ------------ #
    for n, (k,v) in enumerate(elements.items()):
        #print( k )
        fx = f1[:,v,:].flatten()
        fy = f2[:,v,:].flatten()
        focus = np.all([ -15<fx, fx<15 ],axis=0)
        #fx = fx[focus]
        #fy = fy[focus]
        fmin,fmax = np.amin([fx,fy])-0.5, np.amax([fx,fy])+0.5 
        #x,y,z = color_density(fx,fy)
        #axs[nr][1].scatter( x,y, c=z, cmap='jet', marker='o', s=10, alpha=0.5,)# label=b)
        c = colors[nr]
        axs[nr][n+1].scatter( fx,fy, fc=c, ec='gray', marker='o', s=10, alpha=0.5,)
               
        axs[nr][n+1].plot( [fmin,fmax], [fmin,fmax], color='gray', lw=1, ls='--' )
        axs[nr][n+1].set_ylim([ fmin,fmax ])
        axs[nr][n+1].set_xlim([ fmin,fmax ])

        axs[nr][n+1].tick_params(direction='in',labelsize='8')
        #axs[nr][1].legend(fontsize=10, frameon=True, loc='lower right', ncol=1, handlelength=1.5, handletextpad=0.5, columnspacing=0.5, )#bbox_to_anchor=(0.5, 1.25) )

        axs[nr][n+1].set_xlabel('DFT atomic force (eV/Å)',fontsize=10) ## input X name
        axs[nr][n+1].set_ylabel('Force field atomic\n force (eV/Å)',fontsize=10) ## input Y name
        axs[nr][n+1].set_title('Forces: '+k, fontsize=10)
        
        #print( k, len(fx) )
        a, b = np.polyfit(fx, fy, 1)
        y_fit = a*fx + b
        r, _  = pearsonr(fy, y_fit)
        mae  = mean_absolute_error(fy, y_fit)
        rmse = mean_squared_error(fy, y_fit, squared=False)
        text_line = f"R$^2$: {r:.3f}\nRMSE: {rmse:.3f}\nMAE: {mae:.3f}"
        axs[nr][n+1].text(0.1, 0.7, text_line, style='italic', fontsize=8, transform = axs[nr][n+1].transAxes, backgroundcolor='white', color='k' )

        axs[nr][n+1].set_xlim([ -2,2 ])
        axs[nr][n+1].set_ylim([ -2,2 ])
    
plt.savefig( f"EF_compared_{args.output}.png", dpi=800)
