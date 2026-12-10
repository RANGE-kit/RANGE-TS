import os, sys
import json
import numpy as np
from pathlib import Path

from ase.io import read, write
from ase.optimize import FIRE
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

try:
    from ase.mep import NEB, interpolate
except ImportError:
    from ase.neb import NEB, interpolate

from mace.calculators import mace_mp


os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


# --- CONFIGURATION ---
try:
    tail = sys.argv[1]
except:
    exit('Need tail keyword: T1X or OCN')
#tail= 'OCN'    
INPUT_FOLDER = Path("TSguess_dataset_"+tail) 
OUTDIR = Path("neb_benchmark_results_"+tail)
MODEL_PATH = "/global/homes/z/zdf/software/mace-mh-1.model"
HEAD = "omat_pbe"
DEVICE = "cuda"

N_BETWEEN = 3     # Intermediate images between R-TS and TS-P (total images = 2*N_BETWEEN + 3 = 9)
FMAX = 0.15       # Final CI-NEB force threshold (eV/Ang)
STEPS = 200       # Max CI-NEB steps for Stage 2

FREEZE_BOTTOM_ANGSTROM = 4.0  
SUBSTRATE_ELEMENTS = None


def get_slab_constraint(atoms_R, atoms_P, freeze_bottom_A=4.0, substrate_elements=None):
    """
    Robustly detects if a structure is a periodic slab vs. gas-phase molecule,
    and returns FixAtoms for the bottom slab layers (never freezing gas-phase atoms
    or atoms that move significantly between R and P).
    """
    # 1. Gas-phase check: if no periodic boundary conditions, fix nothing
    if not any(atoms_R.pbc) or atoms_R.cell.volume < 1.0:
        return None

    pos_R = atoms_R.get_positions()
    pos_P = atoms_P.get_positions()
    symbols = np.array(atoms_R.get_chemical_symbols())

    # 2. Never freeze any atom that participates in the reaction (moves > 0.25 A between R and P)
    disp = np.linalg.norm(pos_P - pos_R, axis=1)
    reactive_mask = disp > 0.25

    # 3. Identify candidate slab atoms
    if substrate_elements is not None:
        slab_mask = np.isin(symbols, list(substrate_elements))
    else:
        # Auto-detect: atoms with z in the bottom 'freeze_bottom_A' above the lowest atom
        z_min = np.min(pos_R[:, 2])
        slab_mask = pos_R[:, 2] < (z_min + freeze_bottom_A)

    # Combine: must be in bottom slab region AND non-reactive between R and P
    z_min = np.min(pos_R[:, 2])
    freeze_mask = slab_mask & (pos_R[:, 2] < (z_min + freeze_bottom_A)) & (~reactive_mask)
    fixed_indices = np.where(freeze_mask)[0].tolist()

    if len(fixed_indices) == 0:
        return None

    return FixAtoms(indices=fixed_indices)
    

def run_single_neb(images, pe_R, pe_P, calc, fmax, steps, traj_path, label=""):
    images[0].calc = SinglePointCalculator(images[0], energy=pe_R)
    images[-1].calc = SinglePointCalculator(images[-1], energy=pe_P)
    
    """Runs 2-stage CI-NEB with live terminal output and returns results."""
    for img in images[1:-1]:
        img.calc = calc
        if slab_constraint is not None:
            img.set_constraint(slab_constraint)

    # Use improvedtangent + FIRE so non-conservative CI-NEB forces never blow up
    neb = NEB(images, climb=False, method="improvedtangent", allow_shared_calculator=True)
    opt = FIRE(neb, trajectory=str(traj_path), logfile="-", dt=0.05, maxstep=0.1)

    print(f"\n--- [{label}] Stage 1: Regular NEB ---")
    stage1_fmax = 0.1 #max(fmax * 2.0, 0.1)
    stage1_steps = max(100, steps // 2)
    opt.run(fmax=stage1_fmax, steps=stage1_steps)

    print(f"\n--- [{label}] Stage 2: Climbing-Image NEB (CI-NEB) ---")
    neb.climb = True
    # Create a fresh FIRE optimizer for Stage 2 to clear Stage 1 momentum when climbing starts
    opt2 = FIRE(neb, trajectory=str(traj_path), append_trajectory=True, logfile="-", dt=0.05, maxstep=0.05)
    converged = opt2.run(fmax=fmax, steps=steps)
    total_iters = opt.nsteps + opt2.nsteps

    energies = [pe_R] + [img.get_potential_energy() for img in images[1:-1]] + [pe_P]
    max_i = int(np.argmax(energies))
    pe_TS = energies[max_i]
    best_TS = images[max_i].copy()
    best_TS.calc = SinglePointCalculator(best_TS, energy=pe_TS)

    ea_fwd = pe_TS - pe_R
    ea_rev = pe_TS - pe_P
    return pe_TS, ea_fwd, ea_rev, total_iters, converged, best_TS



# --- EXECUTION ---
OUTDIR.mkdir(parents=True, exist_ok=True)
master_csv = OUTDIR / "all_results.csv"
if not master_csv.exists():
    with open(master_csv, "w") as f:
        f.write(
            "tag,E_R_eV,E_P_eV,"
            "pred_E_TS_eV,pred_Ea_fwd_eV,pred_Ea_rev_eV,pred_iters,pred_conv,"
            "interp_E_TS_eV,interp_Ea_fwd_eV,interp_Ea_rev_eV,interp_iters,interp_conv,"
            "delta_Ea_fwd_eV,iter_saved_by_pred\n"
        )

xyz_files = sorted(INPUT_FOLDER.rglob("*.xyz"))
total_files = len(xyz_files)
print(f"Found {total_files} trajectory files in '{INPUT_FOLDER}'.")

calc = mace_mp(
    model=MODEL_PATH,
    dispersion=True,
    default_dtype="float64",
    device=DEVICE,
    head=HEAD,
)

n_total_images = 2 * N_BETWEEN + 3
ts_idx = N_BETWEEN + 1

for idx, fpath in enumerate(xyz_files, start=1):
    tag = fpath.stem
    rxn_dir = OUTDIR / tag

    # Skip if this trajectory's folder already exists (atomic check)
    try:
        rxn_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"[{idx}/{total_files}] Skipping '{tag}' (folder already exists).")
        continue

    print("\n" + "=" * 70)
    print(f"[{idx}/{total_files}] Starting '{tag}' -> Folder: {rxn_dir}")
    print("=" * 70)

    frames = read(fpath, index=":")
    if len(frames) != 4:
        print(f"WARNING: Skipping '{tag}' (expected 4 frames, got {len(frames)}).")
        continue

    # Frame 0 = fixed R, Frame 2 = predicted TS (3rd frame), Frame 3 = fixed P
    atoms_R = frames[0].copy()
    atoms_pred_TS = frames[2].copy()
    atoms_P = frames[3].copy()
    
    # Detect and apply slab constraint (returns None for gas-phase molecules)
    slab_constraint = get_slab_constraint(
        atoms_R, atoms_P,
        freeze_bottom_A=FREEZE_BOTTOM_ANGSTROM,
        substrate_elements=SUBSTRATE_ELEMENTS
    )
    if slab_constraint is not None:
        n_fixed = len(slab_constraint.get_indices())
        print(f"Slab detected: Fixing {n_fixed} / {len(atoms_R)} bottom slab atoms.")
        atoms_R.set_constraint(slab_constraint)
        atoms_pred_TS.set_constraint(slab_constraint)
        atoms_P.set_constraint(slab_constraint)
    else:
        print(f"Gas-phase or no fixed atoms: All {len(atoms_R)} atoms free.")

    atoms_R.calc = calc
    atoms_P.calc = calc
    pe_R = atoms_R.get_potential_energy()
    pe_P = atoms_P.get_potential_energy()
    print(f"Endpoints | E_R = {pe_R:.6f} eV | E_P = {pe_P:.6f} eV | dE_rxn = {pe_P - pe_R:.6f} eV")
    

    use_mic = any(atoms_R.pbc)

    # --- CASE 1: NEB from Predicted TS (Frame 2) ---
    images_pred = (
        [atoms_R.copy() for _ in range(N_BETWEEN + 1)]
        + [atoms_pred_TS.copy()]
        + [atoms_P.copy() for _ in range(N_BETWEEN + 1)]
    )
    interpolate(images_pred[: ts_idx + 1], mic=use_mic, apply_constraint=True)
    interpolate(images_pred[ts_idx:], mic=use_mic, apply_constraint=True)

    pe_ts_1, ea_fwd_1, ea_rev_1, iters_1, conv_1, best_ts_1 = run_single_neb(
        images_pred, pe_R, pe_P, calc, FMAX, STEPS,
        rxn_dir / "neb_predTS.traj",
        label=f"{tag} | Case 1: Predicted TS"
    )

    # --- CASE 2: NEB from Linear Interpolation (R -> P) ---
    images_interp = [atoms_R.copy() for _ in range(n_total_images - 1)] + [atoms_P.copy()]
    interpolate(images_interp, mic=use_mic, apply_constraint=True)

    pe_ts_2, ea_fwd_2, ea_rev_2, iters_2, conv_2, best_ts_2 = run_single_neb(
        images_interp, pe_R, pe_P, calc, FMAX, STEPS,
        rxn_dir / "neb_interp.traj",
        label=f"{tag} | Case 2: Interpolated"
    )

    # Save structures & summary inside this trajectory's folder
    write(rxn_dir / "converged_TS_pred.xyz", best_ts_1, format="extxyz")
    write(rxn_dir / "converged_TS_interp.xyz", best_ts_2, format="extxyz")

    summary = {
        "tag": tag,
        "E_R_eV": float(pe_R),
        "E_P_eV": float(pe_P),
        "pred_E_TS_eV": float(pe_ts_1),
        "pred_Ea_fwd_eV": float(ea_fwd_1),
        "pred_Ea_rev_eV": float(ea_rev_1),
        "pred_iters": int(iters_1),
        "pred_converged": bool(conv_1),
        "interp_E_TS_eV": float(pe_ts_2),
        "interp_Ea_fwd_eV": float(ea_fwd_2),
        "interp_Ea_rev_eV": float(ea_rev_2),
        "interp_iters": int(iters_2),
        "interp_converged": bool(conv_2),
        "delta_Ea_fwd_eV": float(ea_fwd_1 - ea_fwd_2),
        "iter_saved_by_pred": int(iters_2 - iters_1),
    }
    with open(rxn_dir / "summary.json", "w") as jf:
        json.dump(summary, jf, indent=2)

    # Append immediately to master CSV
    with open(master_csv, "a") as f_csv:
        f_csv.write(
            f"{tag},{pe_R:.6f},{pe_P:.6f},"
            f"{pe_ts_1:.6f},{ea_fwd_1:.6f},{ea_rev_1:.6f},{iters_1},{conv_1},"
            f"{pe_ts_2:.6f},{ea_fwd_2:.6f},{ea_rev_2:.6f},{iters_2},{conv_2},"
            f"{ea_fwd_1 - ea_fwd_2:.6f},{iters_2 - iters_1}\n"
        )

    # Print immediate comparison result for this reaction
    print("\n" + "-" * 70)
    print(f"RESULT [{tag}] ({idx}/{total_files} done)")
    print(f"  Case 1 (Pred TS) : Iters = {iters_1:4d} | Conv = {str(conv_1):5s} | Ea_fwd = {ea_fwd_1:.4f} eV | Ea_rev = {ea_rev_1:.4f} eV")
    print(f"  Case 2 (Interp)  : Iters = {iters_2:4d} | Conv = {str(conv_2):5s} | Ea_fwd = {ea_fwd_2:.4f} eV | Ea_rev = {ea_rev_2:.4f} eV")
    print(f"  Comparison       : Iters saved = {iters_2 - iters_1:+d} | dEa_fwd = {ea_fwd_1 - ea_fwd_2:+.4f} eV")
    print("-" * 70)


