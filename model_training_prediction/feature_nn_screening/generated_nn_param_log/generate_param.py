# generate_params.py
import itertools
import random

features      = [25]#, 36, 49, 64]
cutoff_active = [3, 4, 5]
cutoff_graph  = [3, 4, 5]
layer_width   = [8, 16, 32, 64, 128]
layer_depth   = [1, 2, 3]

combos = list(itertools.product(features, cutoff_active, cutoff_graph, layer_width, layer_depth))

random.shuffle(combos)  # shuffle so cost is spread evenly across ranks

with open("param_list.txt", "w") as f:
    for c in combos:
        f.write(f"{c[0]} {c[1]} {c[2]} {c[3]} {c[4]}\n")

print(f"Total jobs: {len(combos)}")  # 540
