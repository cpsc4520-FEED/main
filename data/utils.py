"""
Utilities to get easy access to the processed MIMIC data.
This file contains scripts for converting raw scans to latent-space embeddings and back, as well as packaging these two functionalities into a single convenient dataloader.
"""
# imports
import numpy as np
import pandas as pd
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# the directory where the mimic data is stored
mimic_dir = os.path.join('data', 'mimic')
old_mimic_dir = os.path.join('old_data', 'mimic')
scan_dir = os.path.join(mimic_dir, 'scans')
old_scan_dir = os.path.join(old_mimic_dir, 'scans')

# read in the key
key_path = os.path.join(mimic_dir, 'key.csv')
key = pd.read_csv(key_path)
old_key_path = os.path.join(old_mimic_dir, 'key.csv')
old_key = pd.read_csv(old_key_path)

# read in the parameters
params_path = os.path.join(mimic_dir, 'params.csv')
params = pd.read_csv(params_path)
# get the original frequency
in_fs = params['out_fs'][0]


"""
scan_view: a function when we only want to load part of a scan for a given application. Useful for standardizing the lengths.
"""
def scan_view(scan_idx, frequency = 25, length = 60, return_if_short = False, era = 'new'):
    """
    Parameters:
    scan_idx (int): The index of the scan in key.csv
    frequency (float): The desired output frequency
    length (float): the desired length of the scan in seconds
    return_if_short (bool): should we return the scan if it is shorter than the desired length?
    era (str): whether we want to use the new or old repository of scans.
    """
    # get maximum number of entries allowed in output scan
    max_entries = int(length * frequency)
    
    # determine the number of this scan
    if era == 'new':
        scan_number = key['scan_number'][scan_idx]
        # load in the scan
        scan_path = os.path.join(scan_dir, 'scan_' + str(scan_number) + '.npy')
        # try to load the scan, otherwise return None
        try:
            scan = np.load(scan_path)
        except:
            #print('Returning None because we couldn\'t find the path')
            return None
    
    if era == 'old':
        #print(f'Era is old; reading from {old_scan_dir}')
        scan_number = old_key['scan_number'][scan_idx]
        #print(f'Scan number: {scan_number}')
        # load in the scan
        scan_path = os.path.join(old_scan_dir, 'scan_' + str(scan_number) + '.npy')
        # try to load the scan, otherwise return None
        try:
            scan = np.load(scan_path)
        except:
            #print('Returning None because we couldn\'t find the path')
            return None

    # get lengths of input and output arrays
    in_len = len(scan)
    out_len = int(in_len * (frequency / in_fs))

    # if the desired output length is longer than the scan, this won't work
    if out_len < max_entries:
        # if we are instructed to ignore short scans, return nothing
        if not return_if_short:
            #print('Returning None because the scan is too short')
            return None
    
    # get indices of the input array, and indices to interpolate to for the output array
    in_idx = np.arange(in_len)
    out_idx = np.linspace(0, in_len - 1, out_len)

    # interpolate scan array
    scan = np.interp(out_idx, in_idx, scan)

    # trim it if it is too long
    if len(scan) > max_entries:
        # trim the middle portion (more interesting)
        start_index = len(scan) // 2 - max_entries // 2
        end_index = len(scan) // 2 + max_entries // 2
        scan = scan[start_index:end_index]

    # convert to torch tensor
    scan = torch.tensor(scan, dtype = torch.float32)

    return scan

# we will load the pca matrix for fast evaluation later
pca_matrix_path = os.path.join('embeddings', 'pca_matrix.npy')
pca_matrix = torch.tensor(np.load(pca_matrix_path), dtype = torch.float64)

# we will also load in the VAE model for fast evaluation later
#from embeddings.vae_embedding import vae
from embeddings.ae_embedding import AE
#from embeddings.fft_ae_embedding import fft_ae

# initialize autoencoders with different bottleneck sizes
ae_150 = AE(bottleneck = 150, activation = F.relu, hidden_size = 1000, hidden_layers = 1)
ae_125 = AE(bottleneck = 125, activation = F.relu, hidden_size = 1000, hidden_layers = 1)
ae_100 = AE(bottleneck = 100, activation = F.relu, hidden_size = 1000, hidden_layers = 1)
ae_75 = AE(bottleneck = 75, activation = F.relu, hidden_size = 1000, hidden_layers = 1)
ae_50 = AE(bottleneck = 50, activation = F.relu, hidden_size = 1000, hidden_layers = 1)

# get the paths where their parameters are stored
ae_150_path = os.path.join('embeddings', '150b_RELUa_1000hs_1hl_ae.pth')
ae_125_path = os.path.join('embeddings', '125b_RELUa_1000hs_1hl_ae.pth')
ae_100_path = os.path.join('embeddings', '100b_RELUa_1000hs_1hl_ae.pth')
ae_75_path = os.path.join('embeddings', '75b_RELUa_1000hs_1hl_ae.pth')
ae_50_path = os.path.join('embeddings', '50b_RELUa_1000hs_1hl_ae.pth')
"""
# load the parameters into the models
ae_150.load_state_dict(torch.load(ae_150_path))
ae_125.load_state_dict(torch.load(ae_125_path))
ae_100.load_state_dict(torch.load(ae_100_path))
ae_75.load_state_dict(torch.load(ae_75_path))
ae_50.load_state_dict(torch.load(ae_50_path))
"""

# save these models as a dictionary
models = {'ae_150' : ae_150,
          'ae_125' : ae_125, 
          'ae_100' : ae_100,
          'ae_75' : ae_75, 
          'ae_50' : ae_50}

def raw_to_latent(scan, method, out_dim = 0):
    """
    scan (np.array): a 1D waveform
    method (str): what kind of embedding we are using
    out_dim (int): the desired number of entries in the embedding vector (must be less than or equal to the size of "scan")
    """
    # raise an error of the out_dim is greater than the input dim
    if out_dim > len(scan):
        raise Exception(f'out_dim cannot exceed input dim, but out_dim = {out_dim} and input dim is {len(scan)}')

    # Fourier transform embedding (does not reduce dimensionality, but maybe highlights important frequency features)
    if method == 'fft':
        # just fourier transform for now
        return torch.fft.fft(scan)

    # PCA embedding, reduces dimensionality as much as we request
    # this method only works with 60 s scans at 25 Hz
    elif method == 'pca':
       # multiply pca matrix by scan to get loadings on each component
       #print(f'pca_matrix dimensions: {pca_matrix.shape}')
       #print(f'scan dimensions: {scan.shape}')
       
       long_embedding = pca_matrix @ scan
       # only keep the first out_dim components
       short_embedding = long_embedding[:out_dim]
      
       return short_embedding 

    elif method in models:
        model = models[method] 
        # first, unsqueeze to make this a batch of size 1
        scan = scan.unsqueeze(0)
        # pass through the vae
        with torch.no_grad():
            embedding = model.encode(scan)[0]
        # remove the scan dimension
        embedding = embedding.squeeze(0)
        return embedding

    else:
        raise Exception(f'Embedding method {method} not recognized')

def latent_to_raw(embedding, method):
    # Fourier transform embedding (does not reduce dimensionality, but maybe highlights important frequency features)
    if method == 'fft':
        # just fourier transform for now
        return torch.fft.fft(scan)

    # PCA embedding, reduces dimensionality as much as we request
    # this method only works with 60 s scans at 25 Hz
    elif method == 'pca':
       # get length of the original scan (60s, 25 Hz)
       target_length = 60 * 25
       # pad the pca vector to this length
       long_embedding = torch.zeros(target_length, dtype = torch.float64)
       long_embedding[:len(embedding)] = embedding

       # multiply pca matrix by embedding to recover the scan
       scan = long_embedding @ pca_matrix
       print(f'scan: {scan}')
      
       return scan 

    elif method in models:
        model = models[method]
        # first, unsqueeze the embedding to make a batch of size 1
        embedding = embedding.unsqueeze(0)
        # pass through the vae
        with torch.no_grad():
            reconstructed = model.decode(embedding)
        # remove the batch dimension
        reconstructed = reconstructed.squeeze(0)
        return reconstructed
    else:
        raise Exception(f'Embedding method {method} not recognized')

# now, we build the dataset where these scans can be extracted from
class MimicDataset(Dataset):
    def __init__(self, out_fs = 25, length = 60, return_if_short = False, era = 'new'):
        """
        out_fs: Desired frequency (probably shouldn't be higher than 25, but can be lower)
        length: Maximum length of a scan, in seconds
        return_if_short (bool): If False, the length is also the min_length (we won't return the scan otherwise)
        """
        super().__init__()
        self.out_fs = out_fs
        self.length = length
        self.return_if_short = return_if_short
        self.era = era
        # get the number of scans
        if era == 'new':
            self.n_scans = len(key)
        if era == 'old':
            self.n_scans = len(old_key)

    def __len__(self):
        return self.n_scans

    def __getitem__(self, idx):
        scan = scan_view(idx, self.out_fs, self.length, return_if_short = self.return_if_short, era = self.era)

        # if getting the scan failed, return None
        if scan is None:
            return None, None

        # get the diagnosis codes corresponding to this scan
        if self.era == 'new':
            code = key['ICD9'][idx]
        if self.era == 'old':
            code = old_key['ICD9'][idx]
  
        # return the diagnosis/label pair
        return scan, code

