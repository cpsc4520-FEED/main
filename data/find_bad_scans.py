"""
A script to find scans in the dataset which we are having trouble loading, so that we can clean or remove them.
"""
# imports
import numpy as np
import pandas as pd
import os
import torch
from tqdm import tqdm
from data.utils import MimicDataset
mimic_dataset = MimicDataset()

# read in the key
key_path = os.path.join('data', 'mimic', 'key.csv')
key = pd.read_csv(key_path)

bad_scan_indices = []
# get the length of the mimic dataset
dataset_length = len(mimic_dataset)

# if a scan has less than this total amount of variation, we call it a flatline
flatline_thresh = 0.05

# if a scan returns None or is a flatline, add it to bad_scan_indices
for scan_idx in tqdm(range(dataset_length)):
    scan, code = mimic_dataset.__getitem__(scan_idx)
    if scan is None:
        scan_number = key['scan_number'][scan_idx]
        bad_scan_indices.append(scan_idx)
    # check for flatline
    if torch.max(scan) - torch.min(scan) < flatline_thresh:
        bad_scan_indices.append(scan_idx)

bad_indices_path = os.path.join('data', 'bad_scan_indices.npy')
np.save(bad_indices_path, bad_scan_indices)

