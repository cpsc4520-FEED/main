"""
A script where we will visualize how well the form of some IP scans is conserved after compressing them with PCA. This will help us to determine what level of compression we can afford to use.
"""

import numpy as np
import pandas as pd
import torch
import os
from matplotlib import pyplot as plt
from data.utils import scan_view, raw_to_latent, latent_to_raw, MimicDataset

# which kind of embedding should we use?
embedding_type = 'ae_125'

mimic_dataset = MimicDataset(out_fs = 25, length = 60)

# instantiate the dataset
out_fs = 25
# length of the dataset
n = mimic_dataset.__len__()

def plot_transforms(scans_to_show):
    # initialize the figure
    fig, ax = plt.subplots(scans_to_show, 2)

    for scan_idx in range(scans_to_show):
        # get a random scan
        idx = np.random.choice(range(n))
        scan, code = mimic_dataset.__getitem__(idx)

        # transform the scan
        embedding = raw_to_latent(scan, method = embedding_type)

        # transform it back 
        scan_prime = latent_to_raw(embedding, method = embedding_type)

        # convert to a numpy array
        scan = scan.numpy()
        scan_prime = scan_prime.numpy()

        # define a time series
        time = np.arange(len(scan)) / out_fs

        # plot the scans before transformation
        ax[scan_idx][0].plot(time, scan)
        ax[scan_idx][0].set_xlabel('Time (s)')
        ax[scan_idx][0].set_ylabel('Amplitude') 
        ax[scan_idx][0].set_title('Original Scan') 

        # plot the scans after transformation
        ax[scan_idx][1].plot(time, scan_prime)
        ax[scan_idx][1].set_xlabel('Time (s)')
        ax[scan_idx][1].set_ylabel('Amplitude') 
        ax[scan_idx][1].set_title('Transformed Scan') 

    # save the figure
    fig.savefig(embedding_type + '.png')

# run the function
plot_transforms(scans_to_show = 5)
