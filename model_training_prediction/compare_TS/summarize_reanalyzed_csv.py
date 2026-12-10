import pandas as pd
from pathlib import Path

# --- CONFIGURATION ---
ROOT_DIR = Path("./")  # Root path containing batch_00 .. batch_15 and neb_benchmark_results/
OUTPUT_CSV = ROOT_DIR / "summary.csv"

# Gather root CSV (if present) + all batch CSVs
csv_files = []
csv_files.extend(sorted(ROOT_DIR.glob("batch_*/neb_benchmark_results/reanalyzed_summary.csv")))

if not csv_files:
    raise FileNotFoundError(f"No 'all_results.csv' files found under '{ROOT_DIR}'.")

print(f"Found {len(csv_files)} CSV files:")
dfs = []
for f in csv_files:
    # Read with first column ('tag') as the DataFrame index
    df = pd.read_csv(f, index_col=0)
    source_name = f.parents[1].name
    df.insert(0, "source", source_name)
    print(f"  {f} ({source_name}) -> {len(df)} rows")
    dfs.append(df)

merged = pd.concat(dfs)

# Remove duplicate rows based on the first-column index (keeps the latest entry)
before_dedup = len(merged)
merged = merged[~merged.index.duplicated(keep="last")]
if len(merged) < before_dedup:
    print(f"Removed {before_dedup - len(merged)} duplicate index rows.")

# Sort cleanly by index name and save with index preserved
merged = merged.sort_index()
merged.to_csv(OUTPUT_CSV, index=True)

# Print quick overall benchmark summary
print("\n================ MERGED NEB BENCHMARK SUMMARY ================")
print(f"Total unique reactions merged:       {len(merged)}")
