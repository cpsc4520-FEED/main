"""
A script to plot the reconstruction error achieved by various autoencoders against the size of their latent spaces.
"""

from matplotlib import pyplot as plt
import numpy as np

# latent-space sizes that we used
latent_sizes = [50, 75, 100, 125, 150]

# reconstruction errors of vanilla aes
ae_mse = np.array([0.05500329498733793, 0.02757421774523599, 0.018885683534400805, 0.015733592212200165, 0.015015777998736926])

# reconstruction errors of caes
cae_mse = np.array([0.05571657632078443, 0.036420777440071106, 0.03155587720019477, 0.029674033767410686, 0.0342662377016885])

# reconstruction errors of hybrid_caes
hybrid_mse = np.array([0.05526827648282051, 0.028546627344829694, 0.02282439810889108, 0.021308964118361473, 0.021012134850025177])

# convert mses to rmses for clarity
ae_rmse = np.sqrt(ae_mse)
cae_rmse = np.sqrt(cae_mse)
hybrid_rmse = np.sqrt(hybrid_mse)

# plot these
plt.scatter(latent_sizes, ae_rmse, label = 'Vanilla Autoencoder')
plt.scatter(latent_sizes, cae_rmse, label = 'Convolutional Autoencoder')
plt.scatter(latent_sizes, hybrid_rmse, label = 'Hybrid Convolutional Autoencoder')

plt.xlabel('Bottleneck Size')
plt.ylabel('Reconstruction RMSE')
plt.legend()
plt.savefig('ae_performance.png')
plt.close()
