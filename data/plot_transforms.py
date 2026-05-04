"""
A function to plot what MIMIC scans look like before and after applying Fourier transforms
"""


import numpy as np
import pandas as pd
import torch
import os
from matplotlib import pyplot as plt
from utils import MimicDataset

# instantiate the dataset
out_fs = 10
mimic_dataset = MimicDataset(out_fs = out_fs, max_length = 10)
# length of the dataset
n = mimic_dataset.__len__()

# read in the parameters
params_path = os.path.join('mimic', 'params.csv')
params = pd.read_csv(params_path)
# get the frequency of recording

def plot_transforms(scans_to_show, max_length, components_to_keep):
    # initialize the figure
    fig, ax = plt.subplots(scans_to_show, 2)

    for scan_idx in range(scans_to_show):
        # get a random scan
        idx = np.random.choice(range(n))
        scan, code = mimic_dataset.__getitem__(idx)

        # fourier-transform the scan
        t_scan = torch.fft.fft(scan)

        # if the scan is longer than components_to_keep, we will trim off some components
        if len(t_scan) > components_to_keep:
            # arrange the indices from greatest Fourier component to least
            sorted_indices = torch.argsort(torch.abs(t_scan), descending = True)
            # initialize a mask which will filter out small Fourier components
            mask = torch.zeros_like(t_scan)
            # set the entries of the mask to 1 if they correspond to large components
            mask[sorted_indices[:components_to_keep]] = 1
            # filter the transform with the mask
            t_scan = scan * mask

        # transform the scan back
        it_scan = torch.real(torch.fft.ifft(t_scan))

        # make sure they are still the same length
        assert len(scan) == len(it_scan)

        # trim the scans if they are too long
        # convert max length to units of entries
        max_entries = max_length * out_fs

        if len(scan) > max_entries:
            start_index = len(scan) // 2 - max_entries // 2
            end_index = len(scan) // 2 + max_entries 
            scan = scan[start_index:end_index]
            it_scan = it_scan[start_index:end_index]

        # define a time series
        time = np.arange(len(scan)) / out_fs

        # plot the scans before transformation
        ax[scan_idx][0].plot(time, scan)
        ax[scan_idx][0].set_xlabel('Time (s)')
        ax[scan_idx][0].set_ylabel('Amplitude') 
        ax[scan_idx][0].set_title('Original Scan') 

        # plot the scans after transformation
        ax[scan_idx][1].plot(time, it_scan)
        ax[scan_idx][1].set_xlabel('Time (s)')
        ax[scan_idx][1].set_ylabel('Amplitude') 
        ax[scan_idx][1].set_title('Transformed Scan') 

    # save the figure
    fig.savefig('FFT.png')

# run the function
plot_transforms(scans_to_show = 5, max_length = 10, components_to_keep = float('inf'))
