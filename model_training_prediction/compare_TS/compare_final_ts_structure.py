import numpy as np
import pandas as pd
from pathlib import Path
from ase.io import read
from scipy.spatial.distance import pdist
from tqdm import tqdm

# --- CONFIGURATION ---
ROOT_DIR = Path("./")  # Root folder containing batch_XX/neb_benchmark_results/
OUTPUT_CSV = ROOT_DIR / "ts_structure_comparison.csv"

def extract_ts_atoms(filepath):
    """
    Reads an XYZ/extxyz file.
    - If it contains a 9-frame (or multi-frame) NEB band, picks the highest-energy middle image [1:-1].
    - If it contains 1 frame, returns that frame directly.
    """
    frames = read(filepath, index=":")
    if len(frames) == 1:
        return frames[0]
    
    # Multi-frame NEB band: select highest-energy middle image
    mid_frames = frames[1:-1] if len(frames) >= 3 else frames
    energies = [f.get_potential_energy() for f in mid_frames]
    return mid_frames[int(np.argmax(energies))]

def compute_d_mae(atoms1, atoms2):
    """
    Computes D-MAE: Mean Absolute Error (in Angstroms) of all pairwise interatomic distances.
    Uses Minimum Image Convention (mic=True) automatically for periodic surface slabs.
    """
    use_mic = any(atoms1.pbc)
    if use_mic:
        # Pairwise distance matrix with periodic boundary conditions
        dmat1 = atoms1.get_all_distances(mic=True)
        dmat2 = atoms2.get_all_distances(mic=True)
        iu = np.triu_indices(len(atoms1), k=1)
        d1 = dmat1[iu]
        d2 = dmat2[iu]
    else:
        d1 = pdist(atoms1.get_positions())
        d2 = pdist(atoms2.get_positions())
        
    return float(np.mean(np.abs(d1 - d2)))

def compute_rmsd(atoms1, atoms2, heavy_only=False):
    """
    Computes RMSD (in Angstroms) between two TS structures with identical atom ordering:
    - For periodic slabs (pbc=True): computes direct minimum-image displacement RMSD (slab anchors orientation).
    - For gas-phase molecules (pbc=False): applies optimal Kabsch rotation/translation alignment first.
    """
    pos1 = atoms1.get_positions()
    pos2 = atoms2.get_positions()
    symbols = np.array(atoms1.get_chemical_symbols())

    if heavy_only:
        mask = symbols != "H"
        if mask.sum() == 0:
            return np.nan
        pos1 = pos1[mask]
        pos2 = pos2[mask]

    if any(atoms1.pbc):
        # Minimum-image displacement vector for periodic systems
        diff = pos1 - pos2
        cell = atoms1.get_cell()
        scaled = np.linalg.solve(cell.T, diff.T).T
        scaled -= np.round(scaled)
        diff_mic = scaled @ cell
        return float(np.sqrt(np.mean(np.sum(diff_mic ** 2, axis=1))))
    else:
        # Kabsch alignment for gas-phase molecules (preserving atom index order)
        p1 = pos1 - pos1.mean(axis=0)
        p2 = pos2 - pos2.mean(axis=0)
        H = p2.T @ p1
        U, S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1.0, 1.0, d])
        R = Vt.T @ D @ U.T
        p2_aligned = p2 @ R.T
        return float(np.sqrt(np.mean(np.sum((p1 - p2_aligned) ** 2, axis=1))))

# 1. Gather all neb_benchmark_results directories (root + batch_XX)
result_dirs = []
root_res = ROOT_DIR / "neb_benchmark_results"
if root_res.exists():
    result_dirs.append(("root", root_res))

for batch_res in sorted(ROOT_DIR.glob("batch_*/neb_benchmark_results")):
    result_dirs.append((batch_res.parent.name, batch_res))

if not result_dirs:
    raise FileNotFoundError(f"No 'neb_benchmark_results' directories found under '{ROOT_DIR}'.")

# 2. Match files inside converged_TS_pred/ and converged_TS_interp/
pairs_to_compare = []
for source_name, res_dir in result_dirs:
    pred_dir = res_dir / "converged_TS_pred"
    interp_dir = res_dir / "converged_TS_interp"
    if not pred_dir.exists() or not interp_dir.exists():
        continue

    for pred_file in sorted(pred_dir.glob("*.xyz")):
        interp_file = interp_dir / pred_file.name
        if interp_file.exists():
            pairs_to_compare.append((source_name, pred_file.stem, pred_file, interp_file))

print(f"Found {len(pairs_to_compare)} matched TS structure pairs across {len(result_dirs)} result folders.")

# 3. Compute structural differences
rows = []
for source_name, tag, pred_file, interp_file in tqdm(pairs_to_compare, desc="Comparing TS structures", unit="pair"):
    atoms_pred = extract_ts_atoms(pred_file)
    atoms_interp = extract_ts_atoms(interp_file)

    if len(atoms_pred) != len(atoms_interp):
        print(f"Skipping '{tag}': atom count mismatch ({len(atoms_pred)} vs {len(atoms_interp)})")
        continue

    d_mae = compute_d_mae(atoms_pred, atoms_interp)
    rmsd_all = compute_rmsd(atoms_pred, atoms_interp, heavy_only=False)
    rmsd_heavy = compute_rmsd(atoms_pred, atoms_interp, heavy_only=True)

    # Optional: energy difference if energies are stored on the Atoms objects
    try:
        e_pred = float(atoms_pred.get_potential_energy())
        e_interp = float(atoms_interp.get_potential_energy())
        de_ts = e_pred - e_interp
    except Exception:
        e_pred, e_interp, de_ts = np.nan, np.nan, np.nan

    rows.append({
        "tag": tag,
        "source": source_name,
        "n_atoms": len(atoms_pred),
        "is_slab": bool(any(atoms_pred.pbc)),
        "D_MAE_A": d_mae,
        "RMSD_all_A": rmsd_all,
        "RMSD_heavy_A": rmsd_heavy,
        "pred_E_TS_eV": e_pred,
        "interp_E_TS_eV": e_interp,
        "delta_E_TS_eV": de_ts,
    })

# 4. Deduplicate by tag, sort, and save CSV
df = pd.DataFrame(rows)
if not df.empty:
    df = df.set_index("tag")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(OUTPUT_CSV, index=True)

print("\n================ TS STRUCTURAL DIFFERENCE SUMMARY ================")
print(f"Total unique reaction pairs compared: {len(df)}")
if not df.empty:
    print(f"D-MAE (pairwise distances):  mean = {df['D_MAE_A'].mean():.4f} Å | median = {df['D_MAE_A'].median():.4f} Å")
    print(f"RMSD (all atoms):            mean = {df['RMSD_all_A'].mean():.4f} Å | median = {df['RMSD_all_A'].median():.4f} Å")
    print(f"RMSD (heavy atoms only):     mean = {df['RMSD_heavy_A'].mean():.4f} Å | median = {df['RMSD_heavy_A'].median():.4f} Å")
    print(f"Same geometry (RMSD < 0.05 Å): {100.0 * (df['RMSD_all_A'] < 0.05).mean():.1f}%")
    print(f"Saved structural comparison CSV to: '{OUTPUT_CSV}'")
print("==================================================================")

