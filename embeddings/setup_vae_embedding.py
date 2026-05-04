"""
A helper script which generates the trained VAE model that can later be used efficiently to transform scans to VAE latent space.
"""
from data.utils import scan_view, MimicDataset
import numpy as np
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
n_scans = 50 # restrict number of scans used if looking for a quick run, otherwise set this to None

torch.set_num_threads(4)

# check whether cuda is available
if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'

### PART 1: BUILD SCAN MATRIX
"""
We will loop through the scans, using scan_view to only view the middle portion, and making them into one big matrix
"""
# initialize the dataset
mimic_dataset = MimicDataset(out_fs = frequency, length = length, return_if_short = False)

# first, if n_scans is not defined, set it to the length of the dataset
if not n_scans:
    n_scans = len(mimic_dataset)

# if we are restricting the number of scans, subset the MimicDataset to only include these scans
if n_scans is not None:
    # get length of the whole dataset
    ds_length = mimic_dataset.__len__()
    indices_to_keep = np.random.choice(ds_length, n_scans, replace = False)
    mimic_dataset = Subset(mimic_dataset, indices_to_keep)

# get train and test splits
train_dataset, test_dataset = random_split(mimic_dataset, (0.8, 0.2))


# turn the datasets into dataloaders
batch_size = 200
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = True)

# setup the VAE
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
        x = F.tanh(x)
        #x = self.encoder2(x)
        #x = F.tanh(x)
        #residual = x
        #x = encoder3(x)
        #x = F.tanh(x)
        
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
        x = F.tanh(x)
        #x = self.decoder2(x)
        #x = F.tanh(x)
        #x = self.decoder3(x)
        #x = F.tanh(x)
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

### TRAINING LOOP
target_dim = 250 # how much should we compress?
learning_rate = 1e-3
epochs = 200
model = VAE(out_len = target_dim).to(device)
optimizer = Adam(lr = learning_rate, params = model.parameters())
kl_weight = 1.0

# a standard to see if our model improves with each step
best_test_loss = float('inf')
# where to save the model
model_path = os.path.join('embeddings', 'vae.pth')

# save from where we left off
#model.load_state_dict(torch.load(model_path))

for epoch in tqdm(range(epochs)):
    # total loss over the training data
    running_train_recon_loss = 0
    running_train_kl_loss = 0
    # number of training points (may vary due to None results)
    train_points = 0
    # get model ready for training
    model.train()
    # iterate over the training dataloader
    for scan, code in train_loader:
        optimizer.zero_grad()
        # move scan to appropriate device
        scan = scan.to(device)
        # get the loss associated with this batch of scans
        recon_loss, kl_loss = model(scan)
        loss = recon_loss + kl_weight * kl_loss
        # add the value of the loss to the running scans
        running_train_recon_loss += recon_loss.item()
        running_train_kl_loss += kl_loss.item()
        # backpropagate
        loss.backward()
        optimizer.step()
        # log the additional train point
        train_points += 1
    # print the current training loss
    print(f'Mean train recon loss: {running_train_recon_loss / train_points}')
    print(f'Mean train kl loss: {running_train_kl_loss / train_points}')

    # iterate over the test dataloader
    running_test_recon_loss = 0
    running_test_kl_loss = 0
    test_points = 0
    # get model ready for testing
    model.eval()
    # iterate over the training dataloader
    with torch.no_grad():
        for scan, code in test_loader:
            # move scan to appropriate device
            scan = scan.to(device)
            # get the loss associated with this batch of scans
            recon_loss, kl_loss = model(scan)
            # add the value of the loss to the running total
            running_test_recon_loss += recon_loss.item()
            running_test_kl_loss += kl_loss.item()
            # log the additional test point
            test_points += 1

    # print the current test loss
    mean_test_recon_loss = running_test_recon_loss / test_points
    mean_test_kl_loss = running_test_kl_loss / test_points
    mean_test_loss = mean_test_recon_loss + kl_weight * mean_test_kl_loss
    print(f'Mean test recon loss: {mean_test_recon_loss}')
    print(f'Mean test kl loss: {mean_test_kl_loss}')
    
    # if the model has improved, save it
    if mean_test_loss < best_test_loss:
        best_test_loss = mean_test_loss
        print(f'Test loss has decreased; saving to {model_path}')
        torch.save(model.state_dict(), model_path)
        
