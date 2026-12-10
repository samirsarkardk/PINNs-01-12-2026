import torch
import torch.nn as nn
import numpy as np
from Aconfig import (config, DEVICE)
import matplotlib.pyplot as plt

c = config.c
x_min = config.x_min
x_max = config.x_max    
t_min = config.t_min
t_max = config.t_max

# ==========================================================
# OMEGA
# ==========================================================

def sample_omega(N):

    t = np.random.uniform(
        t_min,
        t_max,
        (N,1)
    )

    x = np.random.uniform(
        x_min,
        x_max,      
        (N,1)
    )

    return x,t



# # ==========================================================
# # RESIDUAL POINTS
# # ==========================================================

# Nr = 8000


# x_r , t_r = sample_omega(Nr)




# # ==========================================================
# # CHECK SAMPLING
# # ==========================================================

# plt.figure(figsize=(10,6))

# plt.scatter(
#     x_r,
#     t_r,
#     s=1,
#     label='Omega'
# )

# plt.legend()

# plt.xlabel("x")
# plt.ylabel("t")

# plt.title("Residual Sampling")

# plt.show()
