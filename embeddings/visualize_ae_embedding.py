import torch
import torch.nn as nn
import torch.nn.functional as F
import os
class AE(nn.Module):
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

        # initialize layers of encoder
        # mapping from raw data to hidden size
        self.encoder1 = nn.Linear(in_len, self.hidden_size) 
        # mapping within the blocks of hidden size
        self.encoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.encoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to compressed size
        self.encoder2 = nn.Linear(self.hidden_size, self.bottleneck)

        # initialize layers of decoder
        # mapping from compressed size to hidden size
        self.decoder1 = nn.Linear(self.bottleneck, self.hidden_size)
        # mapping within the blocks of hidden size
        self.decoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.decoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to output (reconstructed)
        self.decoder2 = nn.Linear(self.hidden_size, in_len)

    def encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (in_len,): An input scan.
        """
        # map to hidden state space
        x = self.encoder1(x)
        x = self.activation(x)
        # map through the blocks of hidden state space
        for connection in self.encoder_hidden_connections:
            x = connection(x)
            x = self.activation(x)
        # map to dense embedding space
        x = self.encoder2(x)
        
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
        Encode and then decode a point, measuring both reconstruction loss and KL divergence loss.
        """
        # get the mean and the std of the latent vector corresponding to this scan
        embedding = self.encode(x)
        # reconstruct the original data point
        reconstructed = self.decode(embedding)
        
        # calculate reconstruction loss: MSE loss
        loss = torch.mean((x - reconstructed).pow(2)) # average over the whole batch

        return loss

model = AE(bottleneck = 100, hidden_size = 1000, hidden_layers = 2, activation = F.relu)
from visualtorch import graph_view
from matplotlib import pyplot as plt

img = graph_view(model, (1, 1500))

plt.axis('off')
plt.tight_layout()
plt.imshow(img)
plt.savefig('ae_visualization.png')
plt.close()
