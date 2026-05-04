"""
A script to instantiate a vae model from our trained weights which can be used to produce embedding vectors.
"""
import os
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Subset, DataLoader, random_split
from tqdm import tqdm
from torch.optim import Adam


### PART 0: SETUP PARAMETERS
frequency = 25 # using full frequency here
length = 60 # 1-minute scans
in_len = 25 * 60 # the length of these scans in entries
n_scans = None # restrict number of scans used if looking for a quick run, otherwise set this to None

class VAE(nn.Module):
    def __init__(self, out_len):
        """
        Parameters:
        out_len (int): Desired dimensionality of the embedding vectors.
        """
        super().__init__()

        # define the sizes of the hidden layers
        self.hidden1 = 150
        self.hidden2 = 150
        self.hidden3 = 150
        self.out_len = out_len

        # initialize layers of encoder
        self.encoder1 = nn.Linear(in_len, self.hidden1) # first hidden layer in encoder
        self.encoder2 = nn.Linear(self.hidden1, self.hidden2) # second hidden layer in encoder
        self.encoder3 = nn.Linear(self.hidden2, self.hidden3) # third hidden layer in encoder
        self.hiddenToMean = nn.Linear(self.hidden3, out_len) # map from last hidden layer of encoder to latent mean
        self.hiddenToStd = nn.Linear(self.hidden3, out_len) # map from last hidden layer of encoder to latent std dev

        # initialize layers of decoder
        self.decoder1 = nn.Linear(self.out_len, self.hidden3)
        self.decoder2 = nn.Linear(self.hidden3, self.hidden2)
        self.decoder3 = nn.Linear(self.hidden2, self.hidden1)
        self.decoder4 = nn.Linear(self.hidden1, in_len)

    def encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (in_len,): An input scan.
        """
        # pass through initial hidden layers and nonlinearities
        # we will use skip connections to deal with vanishing gradients
        x = self.encoder1(x)
        x = F.sigmoid(x)
        x = x + self.encoder2(x)
        x = F.sigmoid(x)
        x = x + self.encoder3(x)
        x = F.sigmoid(x)
        
        # get the mean and variance of the embedding
        mean = self.hiddenToMean(x)
        std = self.hiddenToStd(x)

        # make sure the std is positive
        std = torch.exp(std)
        
        return mean, std

    def reparam(self, mean, std):
        """
        Sample from the distribution given by a mean and std.
        Parameters:
        mean: (Tensor(double)): The mean vector of the latent vector normal distribution.
        std: (Tensor(double)): The std dev vector of the latent vector normal distribution.
        """
        noise = torch.randn_like(mean)
        return mean + std * noise

    def decode(self, x):
        """
        Map a data vector to the point it most likely came from.
        Parameters:
        x (Tensor(double)): The latent vector.
        """
        # pass through decoder hidden layers
        x = self.decoder1(x)
        x = F.sigmoid(x)
        x = x + self.decoder2(x)
        x = F.sigmoid(x)
        x = x + self.decoder3(x)
        x = F.sigmoid(x)
        x = self.decoder4(x)

        return x

    def forward(self, x):
        """
        Encode and then decode a point, measuring both reconstruction loss and KL divergence loss.
        """
        # get the mean and the std of the latent vector corresponding to this scan
        mean, std = self.encode(x)
        # sample from this distribution
        embedding = self.reparam(mean, std)
        # reconstruct the original data point
        reconstructed = self.decode(embedding)
        
        # calculate reconstruction loss: MSE loss
        recon_loss = torch.mean((x - reconstructed).pow(2)) # average over the whole batch
        # calculate KL divergence loss
        var = std.pow(2)
        log_var = torch.log(var)
        kl_loss = -0.5 * torch.mean(1 + log_var - mean ** 2 - var)

        return recon_loss, kl_loss
# setup the VAE
target_dim = 250
vae = VAE(out_len = target_dim)

# where the parameters are saved
model_path = os.path.join('embeddings', 'vae.pth')

# load saved parameters
vae.load_state_dict(torch.load(model_path, map_location = torch.device('cpu')))
vae.eval()

