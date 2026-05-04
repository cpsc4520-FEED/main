"""
A script to remove the bad scans detected by data/find_bad_scans.py from the dataset.
"""
import numpy as np
import pandas as pd
import os

# read in the key
key_path = os.path.join('data', 'mimic', 'key.csv')
key = pd.read_csv(key_path)

# load in the list of bad scan numbers
bad_scans_path = os.path.join('data', 'bad_scan_indices.npy')
bad_scan_indices = np.load(bad_scans_path)

# filter the key to only include points with good scan numbers
keep_this_scan = np.ones(len(key), dtype = bool)
keep_this_scan[bad_scan_indices] = False

key = key[keep_this_scan]

# overwrite the existing key file
key.to_csv(key_path, index = False)
