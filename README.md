# main
This repository contains a complete codebase for training a latent diffusion model on Impedance Pneumography (IP) scans. Folders:
- data: contains data pipeline/download scripts, including the scripts which link patient scans to diagnoses across two different databases. Also includes the critical script data/utils.py, which contains the data wrapper and latent transformation functions.
- evaluation: contains some scripts to visualize the performance of various embedding routines.
- embeddings: contains all the autoencoder models used to generate dense embeddings of the raw scan data. There are many files in this folder, as we tried many different embedding methods, but the files embeddings/ae_embedding.py, embeddings/cae_embedding.py and embeddings/hybrid_cae_embedding.py contain the model architectures for the three kinds of autoencoders that we ended up using.
- classifier-model: contains Jupyter notebooks with our classification scripts.
- generative model: contains all the different generative models that we tried, as well as the scripts that were used to visualize their performance.
