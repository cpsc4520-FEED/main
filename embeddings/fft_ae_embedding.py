import torch
import torch.nn as nn
import torch.nn.functional as F
import os
class FFT_AE(nn.Module):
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

        # initialize layers of FFT encoder
        # mapping from raw data to hidden size
        self.fft_encoder1 = nn.Linear(2 * in_len, self.hidden_size) 
        # mapping within the blocks of hidden size
        self.fft_encoder_hidden_connections = []
        for i in range(hidden_layers - 1):
            self.fft_encoder_hidden_connections.append(nn.Linear(self.hidden_size, self.hidden_size))
        # mapping from hidden size to compressed size
        self.fft_encoder2 = nn.Linear(self.hidden_size, self.bottleneck)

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

    def fft_encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (in_len,): An input scan in frequency domain.
        """
        # map to hidden state space
        x = self.fft_encoder1(x)
        x = self.activation(x)
        # map through the blocks of hidden state space
        for connection in self.fft_encoder_hidden_connections:
            x = connection(x)
            x = self.activation(x)
        # map to dense embedding space
        x = self.fft_encoder2(x)
        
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
        with torch.no_grad():
            fft = torch.fft.fft(x)

        # concatenate real and imaginary parts of fft
        fft = torch.cat((torch.real(fft), torch.imag(fft)), dim = -1)
        # get the embedding of x
        x_embedding = self.x_encode(x)
        # get the embedding of the fft
        fft_embedding = self.fft_encode(fft)
        # add these two together to get the overall embedding
        embedding = x_embedding + fft_embedding
        # reconstruct the original data point
        reconstructed = self.decode(embedding)
        
        # calculate reconstruction loss: MSE loss
        loss = torch.mean((x - reconstructed).pow(2)) # average over the whole batch

        return loss
