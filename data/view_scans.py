"""
A script for viewing randomly selected subets of either real or synthetic scans.
"""
# imports
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import os
from data.utils import scan_view


class scan_viewer:
    def __init__(self, real):
        """
        Get lists of all available real and fake scans. Parameters:
        real (bool): whether we should use real scans.
        """
        self.real = real

        # where we store our scans
        if self.real:
            self.home_dir = os.path.join('data', 'mimic')
        else:
            self.home_dir = '' # haven't figure out where these will go!

        # define the dir where the scans are stored
        self.scan_dir = os.path.join(self.home_dir, 'scans')

        # load in the key and parameters
        key_path = os.path.join(self.home_dir, 'key.csv')
        self.key = pd.read_csv(key_path)

        params_path =  os.path.join(self.home_dir, 'params.csv')
        self.params = pd.read_csv(params_path)
        
        # record total number of scans
        self.total_scans = len(self.key)

        # record frequency of scans
        self.fs = self.params['out_fs'][0]

        # get list of scan indices
        self.scan_indices = np.arange(len(self.key))

    def return_scan(self, scan_index):
        """
        Return the IP waveform and diagnosis codes for a given index. Parameters:
        scan_index (int): the index of the scan.
        Returns:
        scan (List(float)): the time series corresponding to the IP scan
        diagnoses (List(str)): the ICD9 codes of the diagnoses for this patient.
        """
        # the filename under which the scan will be stored
        scan = scan_view(scan_index)

        # the diagnosis codes
        code_string = self.key['ICD9'][scan_index]
        # split along the dash separator
        diagnoses = code_string.split('-')

        return scan, diagnoses

    def view(self, n_scans, max_time):
        indices = np.random.choice(self.scan_indices, size = n_scans, replace = False)
        # you can manually specify an index if you want to look at a specific scan
        indices[0] = 1153
        # get lists of scans and codes
        scans = []
        codes = []
        for index in indices:
            scan, code = self.return_scan(index)
            scans.append(scan)
            codes.append(code)
        # create figure
        fig, ax = plt.subplots(n_scans)
        # label axes
        fig.supxlabel('Time (s)')
        fig.supylabel('IP Response')        

        ### plot each scan one at a time
        for i in range(n_scans):
            scan = scans[i]
            code = codes[i]

            # trim scan to max_time
            if len(scan) >= max_time * self.fs:
                scan = scan[:max_time * self.fs]

            #label plot
            #ax[i].set_title("Diagnoses: " + ", ".join(code), fontsize = 8)
            #I'm deciding not to show the title - it went off the page!
               
            # get horizontal time axis
           
            time = np.arange(len(scan)) / self.fs

            # plot IP response
            ax[i].plot(time, scan)

        # save figure
        fig.tight_layout()
        #fig.show()
        fig.savefig('Scans.png')

viewer = scan_viewer(real = True)
viewer.view(5, max_time = 25) 
