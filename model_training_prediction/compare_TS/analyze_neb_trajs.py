import numpy as np
import pandas as pd
from pathlib import Path
from ase.io import read, write
from tqdm import tqdm

# --- CONFIGURATION ---
ROOT_DIR = Path(".")  # Root path containing OUTPUT_XXX folders (or batch_*/neb_benchmark_results/OUTPUT_XXX)
N_IMAGES = 9          # Number of images per NEB band

OUT_DIR_PRED = ROOT_DIR / "converged_TS_pred"
OUT_DIR_INTERP = ROOT_DIR / "converged_TS_interp"
OUT_CSV = ROOT_DIR / "reanalyzed_summary.csv"

OUT_DIR_PRED.mkdir(parents=True, exist_ok=True)
OUT_DIR_INTERP.mkdir(parents=True, exist_ok=True)


def analyze_neb_traj(traj_path, n_images=9):
    """
    Reads an NEB trajectory file, computes total iterations (total_frames // n_images),
    extracts the final n_images band, and computes E_R, E_P, E_TS (max of middle images),
    and forward/reverse barriers.
    """
    frames = read(traj_path, index=":")
    total_frames = len(frames)

    if total_frames < n_images:
        raise ValueError(f"{traj_path} has only {total_frames} frames (< {n_images}).")

    # Number of iterations = total length divided by 9
    n_iters = total_frames // n_images

    # Extract the last 9-frame NEB band
    last_band = frames[-n_images:]

    # Read potential energies from each frame in the final 9-frame band
    energies = [atoms.get_potential_energy() for atoms in last_band]
    e_r = float(energies[0])
    e_p = float(energies[-1])

    # Max energy in the middle images (indices 1 to n_images-2)
    mid_energies = energies[1:-1]
    e_ts = float(np.max(mid_energies))

    ea_fwd = e_ts - e_r
    ea_rev = e_ts - e_p

    return n_iters, last_band, e_r, e_p, e_ts, ea_fwd, ea_rev


# Find all folders named OUTPUT_* (searches recursively in case they live inside batch_XX subfolders)
output_folders = sorted(p for p in ROOT_DIR.rglob("OUTPUT_*") if p.is_dir())
print(f"Found {len(output_folders)} 'OUTPUT_*' folders.")

rows = []
skipped = 0

for folder in tqdm(output_folders, desc="Analyzing OUTPUT_* folders", unit="folder"):
    tag = folder.name

    pred_file = folder / "neb_predTS.traj"
    interp_file = folder / "neb_interp.traj"
    if not pred_file.exists() or not interp_file.exists():
        skipped += 1
        continue

    try:
        iters_pred, band_pred, e_r1, e_p1, e_ts_pred, ea_fwd_pred, ea_rev_pred = analyze_neb_traj(pred_file, N_IMAGES)
        iters_interp, band_interp, e_r2, e_p2, e_ts_interp, ea_fwd_interp, ea_rev_interp = analyze_neb_traj(interp_file, N_IMAGES)
    except Exception as e:
        print(f"Skipping '{tag}' due to error: {e}")
        skipped += 1
        continue

    # Save the last 9-frame band into converged_TS_pred/ and converged_TS_interp/
    write(OUT_DIR_PRED / f"{tag}.xyz", band_pred, format="extxyz")
    write(OUT_DIR_INTERP / f"{tag}.xyz", band_interp, format="extxyz")

    rows.append({
        "tag": tag,
        "E_R_eV": e_r1,
        "E_P_eV": e_p1,
        "pred_E_TS_eV": e_ts_pred,
        "pred_Ea_fwd_eV": ea_fwd_pred,
        "pred_Ea_rev_eV": ea_rev_pred,
        "pred_iters": iters_pred,
        "interp_E_TS_eV": e_ts_interp,
        "interp_Ea_fwd_eV": ea_fwd_interp,
        "interp_Ea_rev_eV": ea_rev_interp,
        "interp_iters": iters_interp,
        "delta_Ea_fwd_eV": ea_fwd_pred - ea_fwd_interp,
        "iter_saved_by_pred": iters_interp - iters_pred,
    })

# Build DataFrame, deduplicate by tag if multiple batches exist, and save CSV
df = pd.DataFrame(rows)
if not df.empty:
    df = df.set_index("tag")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(OUT_CSV, index=True)

print("\n================ RE-ANALYSIS SUMMARY ================")
print(f"Folders processed:                  {len(df)} (skipped: {skipped})")
if not df.empty:
    print(f"Mean iterations (Pred TS vs Interp): {df['pred_iters'].mean():.1f} vs {df['interp_iters'].mean():.1f}")
    print(f"Mean iterations saved by Pred TS:   {df['iter_saved_by_pred'].mean():+.1f}")
    print(f"Mean |delta_Ea_fwd| (eV):           {df['delta_Ea_fwd_eV'].abs().mean():.4f}")
    print(f"Final 9-frame bands saved to:       '{OUT_DIR_PRED}/' and '{OUT_DIR_INTERP}/'")
    print(f"Summary CSV saved to:               '{OUT_CSV}'")
print("=====================================================")

