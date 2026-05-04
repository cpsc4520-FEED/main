import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np

# load the pca matrix
pca_matrix_path = os.path.join('embeddings', 'pca_matrix.npy')
pca_matrix = np.load(pca_matrix_path)
pca_matrix = torch.tensor(pca_matrix, dtype = torch.float32)

class PCA_AE(nn.Module):
    def __init__(self, bottleneck, activation, hidden_size, hidden_layers, in_len = 1500):
        """
        Parameters:
        bottleneck (int): Desired dimensionality of the embedding vectors.
        """
        super().__init__()

        # define the sizes of the hidden layers
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.activation = activation

        # initialize layers of raw signal encoder
        # mapping from raw data to hidden size
        self.x_encoder1 = nn.Linear(in_len, self.hidden_size) 
        # mapping within the blocks of hidden size
        self.x_encoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.x_encoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to compressed size
        self.x_encoder2 = nn.Linear(self.hidden_size, self.bottleneck)

        # initialize layers of PCA encoder
        # mapping from raw data to hidden size
        self.pca_encoder1 = nn.Linear(in_len, self.hidden_size) 
        # mapping within the blocks of hidden size
        self.pca_encoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.pca_encoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to compressed size
        self.pca_encoder2 = nn.Linear(self.hidden_size, self.bottleneck)

        # initialize layers of decoder
        # mapping from compressed size to hidden size
        self.decoder1 = nn.Linear(self.bottleneck, self.hidden_size)
        # mapping within the blocks of hidden size
        self.decoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.decoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to output (reconstructed)
        self.decoder2 = nn.Linear(self.hidden_size, in_len)

    def x_encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (in_len,): An input scan.
        """
        # map to hidden state space
        x = self.x_encoder1(x)
        x = self.activation(x)
        # map through the blocks of hidden state space
        for connection in self.x_encoder_hidden_connections:
            x = connection(x)
            x = self.activation(x)
        # map to dense embedding space
        x = self.x_encoder2(x)
        
        return x

    def pca_encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (in_len,): An input scan in frequency domain.
        """
        # map to hidden state space
        x = self.pca_encoder1(x)
        x = self.activation(x)
        # map through the blocks of hidden state space
        for connection in self.pca_encoder_hidden_connections:
            x = connection(x)
            x = self.activation(x)
        # map to dense embedding space
        x = self.pca_encoder2(x)
        
        return x


    def decode(self, x):
        """
        Map a data vector to the point it most likely came from.
        Parameters:
        x (Tensor(double)): The latent vector.
        """
        # map to hidden state space
        x = self.decoder1(x)
        x = self.activation(x)
        # map through the blocks of hidden state space
        for connection in self.decoder_hidden_connections:
            x = connection(x)
            x = self.activation(x)
        # map to dense embedding space
        x = self.decoder2(x)

        return x

    def forward(self, x):
        """
        Encode and then decode a point, measuring reconstruction loss.
        """
        # take the fourier transform of the scan
        pca = x @ (pca_matrix.T)
        
        # get the embedding of x
        x_embedding = self.x_encode(x)
        # get the embedding of the pca
        pca_embedding = self.pca_encode(pca)
        # add these two together to get the overall embedding
        embedding = x_embedding + pca_embedding
        # reconstruct the original data point
        reconstructed = self.decode(embedding)
        
        # calculate reconstruction loss: MSE loss
        loss = torch.mean((x - reconstructed).pow(2)) # average over the whole batch

        return loss
