import torch
import torch.nn as nn

class CAE(nn.Module):
    def __init__(self, bottleneck, activation, hidden_size, filter_size, filter_depth, pool_size, in_len = 1500):
        """
        Parameters:
        bottleneck (int): Desired dimensionality of the embedding vectors.
        """
        super().__init__()

        # define hyperparameters
        self.activation = activation
        self.in_len = in_len
        self.filter_size = filter_size
        self.hidden_size = hidden_size
        self.pool_size = pool_size # how many indices to pool into one
        self.filter_depth = filter_depth
        
        # convolution over raw signal
        self.encoder_conv1 = nn.Conv1d(in_channels = 1, out_channels = filter_depth, kernel_size = filter_size, padding = 'same')
        self.encoder_pool1 = nn.MaxPool1d(kernel_size = pool_size)
        self.encoder_conv2 = nn.Conv1d(in_channels = filter_depth, out_channels = filter_depth, kernel_size = filter_size, padding = 'same')
        self.encoder_pool2 = nn.MaxPool1d(kernel_size = pool_size)
        # dense layer mapping convolution results to hidden vector
        self.encoder_dense1 = nn.Linear(filter_depth * in_len // (pool_size ** 2), hidden_size)
        self.encoder_dense2 = nn.Linear(hidden_size, bottleneck)

        # dense layers mapping embedding to activations
        self.decoder_dense1 = nn.Linear(bottleneck, hidden_size)
        self.decoder_dense2 = nn.Linear(hidden_size, in_len * filter_depth // (pool_size ** 2))

        # upsampling layer
        self.decoder_upsample = nn.Upsample(scale_factor = self.pool_size)

        # convolutional layer mapping back to a signal
        self.decoder_conv1 = nn.ConvTranspose1d(in_channels = filter_depth, out_channels = self.filter_depth, kernel_size = filter_size, padding = (filter_size - 1) // 2)
        self.decoder_conv2 = nn.ConvTranspose1d(in_channels = filter_depth, out_channels = 1, kernel_size = filter_size, padding = (filter_size - 1) // 2)

    def encode(self, x):
        """
        Encode a given scan into a mean and variance in the latent space.
        Parameters:
        x: size (N,in_len): An input scan tensor.
        """
        # reshape the tensor to prepare for convolution
        x = x.unsqueeze(1) # (N, 1, in_len)
        # convolve
        x = self.encoder_conv1(x) # (N, filter_depth, in_len)
        x = self.encoder_pool1(x) # (N, filter_depth, in_len // pool_size)
        x = self.activation(x) # (N, filter_depth, in_len // pool_size)
        x = self.encoder_conv2(x) # (N, filter_depth, in_len // pool_size^(2))
        x = self.encoder_pool2(x)
        x = self.activation(x)
        # flatten
        x = x.reshape(x.shape[0], -1) # (N, filter_depth * in_len // (pool_size^(2)))
        # pass through dense layers
        x = self.encoder_dense1(x) # (N, hidden_size)
        x = self.activation(x) # (N, hidden_size)
        x = self.encoder_dense2(x) # (N, bottleneck)

        return x

    def decode(self, embedding):
        """
        Map a data vector to the point it most likely came from.
        Parameters:
        x (N, e): The latent vector.
        """
        # pass embedding through dense layers to prepare for upsample
        x = self.decoder_dense1(embedding) # (N, hidden_size)
        x = self.activation(x) # (N, hidden_size)
        x = self.decoder_dense2(x) # (N, in_len * filter_depth / (pool_size^(2)))
        x = self.activation(x) # (N, in_len * filter_depth / (pool_size^(2)))
        x = x.reshape(x.shape[0], self.filter_depth, -1) # (N, filter_depth, in_len / (pool_size^(2))))
        # upsample x
        x = self.decoder_upsample(x) # (N, filter_depth, in_len // pool_size)
        # apply upwards convolution
        #print(f'Before first reverse convolution: {x.shape}')
        x = self.decoder_conv1(x) # (N, filter_depth, in_len // pool_size)
        #print(f'After first reverse convolution: {x.shape}')
        x = self.activation(x) # (N, filter_depth, in_len // pool_size)
        #print(f'Before second reverse convolution: {x.shape}')
        x = self.decoder_upsample(x) # (N, filter_depth, in_len)
        #print(f'After second reverse convolution: {x.shape}')
        x = self.decoder_conv2(x) # (N, 1, in_len)
        # reshape into time series
        x = x.squeeze(1) # (N, in_len)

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
