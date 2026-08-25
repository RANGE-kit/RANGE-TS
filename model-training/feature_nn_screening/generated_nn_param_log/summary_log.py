import os, sys
import json


path = sys.argv[1]
output_json = sys.argv[2]

jobs = [ f for f in os.listdir(path) if ".log" in f and 'job' in f ]

param_data = {}
for job in jobs:
    job = os.path.join(path, job)
    with open(job, 'r') as f1:
        lines = f1.readlines()
    num_lines = len(lines)

    start_lines, end_lines = [],[]
    for i, line in enumerate(lines):
        if 'Start of this item' in line:
            start_lines.append( i )
        elif 'End of this item' in line:
            end_lines.append( i )

    for i, end_i in enumerate(end_lines):
        start_i = start_lines[i]
        segments = lines[start_i:end_i]

        for line in segments:
            if 'Namespace(feature' in line:
                key = line.split(',')
                key= '-'.join([ k.split('=')[-1] for k in key[:-1] ])
            elif 'Total num of parameters:' in line:
                num_param = line.split()
                num_param = num_param[-1]
            elif 'Test MAE/RMSE/WRMSE' in line:
                metrics = line.split()
                metrics = metrics[-3:]

        param_data[key] = [num_param] + metrics

with open(output_json, "w", encoding="utf-8") as f:
    json.dump(param_data, f, indent=4)
