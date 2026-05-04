import torch
import torch.nn as nn
from embeddings.cae_embedding import CAE
from embeddings.ae_embedding import AE

class HYBRID_CAE(nn.Module):
    def __init__(self, bottleneck, activation, hidden_size, filter_size, filter_depth, pool_size, in_len = 1500):
        """
        Parameters:
        bottleneck (int): Desired dimensionality of the embedding vectors.
        """
        super().__init__()
        # define AE encoder
        self.ae = AE(bottleneck = bottleneck, activation = activation, hidden_size = hidden_size, hidden_layers = 1)
        self.cae = CAE(bottleneck = bottleneck, activation = activation, hidden_size = hidden_size, filter_size = filter_size, filter_depth = filter_depth, pool_size = pool_size) 
       

    def forward(self, x):
        """
        Encode and then decode a point, measuring both reconstruction loss and KL divergence loss.
        """
        # get the sum of the encodings from the two methods
        embedding = self.ae.encode(x) + self.cae.encode(x)
        # get the sum of the decodings from the two methods
        reconstructed = self.ae.decode(embedding) + self.cae.decode(embedding)
        
        # calculate reconstruction loss: MSE loss
        loss = torch.mean((x - reconstructed).pow(2)) # average over the whole batch

        return loss
