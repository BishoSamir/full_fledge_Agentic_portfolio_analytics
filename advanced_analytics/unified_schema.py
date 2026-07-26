import pandas as pd 
import numpy as np 
import glob
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load_portfolio_data(path = 'MASR41'):
    full_dir_path = os.path.join(SCRIPT_DIR, path)
    all_files = glob.glob(f'{full_dir_path}/*.csv')
    li = []
    
    # Exclude the output file itself if it exists to avoid infinite concatenation loops
    all_files = [f for f in all_files if os.path.basename(f) != 'portfolio_data.csv']
    print(f"Found {len(all_files)} files to concatenate.")
    
    if not all_files:
        raise ValueError(f"No CSV files found in {full_dir_path}")
        
    for filename in all_files:
        df = pd.read_csv(filename)
        li.append(df)
        
    concated_data = pd.concat(li, axis=0, ignore_index=True)
    return concated_data

data = load_portfolio_data('MASR41')
output_path = os.path.join(SCRIPT_DIR, 'MASR41', 'portfolio_data.csv')
data.to_csv(output_path, index=False)
print(f"Successfully saved consolidated data to: {output_path}")