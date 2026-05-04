"""
A helper script which generates the trained HYBRID_CAE model that can later be used efficiently to transform scans to HYBRID_CAE latent space.
"""
from data.utils import scan_view, MimicDataset
import numpy as np
import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Subset, DataLoader, random_split
from tqdm import tqdm
from torch.optim import Adam
from embeddings.hybrid_cae_embedding import HYBRID_CAE

### PART 0: SETUP PARAMETERS
frequency = 25 # using full frequency here
length = 60 # 1-minute scans
in_len = 25 * 60 # the length of these scans in entries
n_scans = None # restrict number of scans used if looking for a quick run, otherwise set this to None

# check whether cuda is available
if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'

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
batch_size = 500
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = True)

### TRAINING LOOP
learning_rate = 1e-4
epochs = 200
def train(model, model_name, output_path):
    print()
    print(f'Now training {model_name}')
    print()
    model = model.to(device)
    optimizer = Adam(lr = learning_rate, params = model.parameters())

    # a standard to see if our model improves with each step
    best_test_loss = float('inf')
    model_path = os.path.join('embeddings', model_name + '.pth')

    # save from where we left off
    #model.load_state_dict(torch.load(model_path))

    for epoch in tqdm(range(epochs)):
        # total loss over the training data
        running_train_loss = 0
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
            loss = model(scan)
            # add the value of the loss to the running scans
            running_train_loss += loss.item()
            # backpropagate
            loss.backward()
            optimizer.step()
            # log the additional train point
            train_points += 1
        # print the current training loss
        print(f'Mean train loss: {running_train_loss / train_points}')

        # iterate over the test dataloader
        running_test_loss = 0
        test_points = 0
        # get model ready for testing
        model.eval()
        # iterate over the training dataloader
        with torch.no_grad():
            for scan, code in test_loader:
                # move scan to appropriate device
                scan = scan.to(device)
                # get the loss associated with this batch of scans
                loss = model(scan)
                # add the value of the loss to the running total
                running_test_loss += loss.item()
                # log the additional test point
                test_points += 1

        # print the current test loss
        mean_test_loss = running_test_loss / test_points
        print(f'Mean test loss: {mean_test_loss}')
        
        # if the model has improved, save it
        if mean_test_loss < best_test_loss:
            best_test_loss = mean_test_loss
            print(f'Test loss has decreased; saving to {model_path}')
            torch.save(model.state_dict(), model_path)

    with open(output_path, 'a') as f:
        f.write(f'Model {model_name}\n')
        f.write(f'Best mean test loss: {best_test_loss}\n')
           

# Train an autoencoder with different hyperparameter combos
output_path = os.path.join('embeddings', 'hybrid_cae_training_results.txt')
"""
### Model 0
model = HYBRID_CAE(bottleneck = 50, activation = F.relu, hidden_size = 250, filter_size = 11, filter_depth = 15, pool_size = 5)
model_name = '50b_250hs_11fs_15fd_5p_hybrid_cae'
train(model, model_name, output_path)
"""
### Model 1
model = HYBRID_CAE(bottleneck = 75, activation = F.relu, hidden_size = 250, filter_size = 11, filter_depth = 15, pool_size = 5)
model_name = '75b_250hs_11fs_15fd_5p_hybrid_cae'
train(model, model_name, output_path)

### Model 2
model = HYBRID_CAE(bottleneck = 100, activation = F.relu, hidden_size = 250, filter_size = 11, filter_depth = 15, pool_size = 5)
model_name = '100b_250hs_11fs_15fd_5p_hybrid_cae'
train(model, model_name, output_path)

### Model 3
model = HYBRID_CAE(bottleneck = 125, activation = F.relu, hidden_size = 250, filter_size = 11, filter_depth = 15, pool_size = 5)
model_name = '125b_250hs_11fs_15fd_5p_hybrid_cae'
train(model, model_name, output_path)

### Model 4
model = HYBRID_CAE(bottleneck = 150, activation = F.relu, hidden_size = 250, filter_size = 11, filter_depth = 15, pool_size = 5)
model_name = '150b_250hs_11fs_15fd_5p_hybrid_cae'
train(model, model_name, output_path)
