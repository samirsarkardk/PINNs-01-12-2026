import torch
import torch.nn as nn
import numpy as np
from Aconfig import (Config, DEVICE)
import matplotlib.pyplot as plt

config = Config()
c = config.c
x_min = config.x_min
x_max = config.x_max    
t_min = config.t_min
t_max = config.t_max
delta = config.delta

def interface_left(t):

    return -0.2 + c * t


def interface_right(t):

    return 0.2 + c * t

def interface_left_lower(t):
    return interface_left(t) - delta

def interface_left_upper(t):
    return interface_left(t) + delta

def interface_right_lower(t):
    return interface_right(t) - delta

def interface_right_upper(t):
    return interface_right(t) + delta



# ==========================================================
# OMEGA 1
# ==========================================================

def sample_omega1(N):

    x_all = []
    t_all = []
    count = 0

    while count < N:

        M = max(2 * (N - count), 100)

        t = np.random.uniform(
            t_min, t_max, (M, 1)
        )

        x = np.random.uniform(
            x_min, x_max, (M, 1)
        )

        left_lower = interface_left_lower(t)
        left_upper = interface_left_upper(t)

        right_lower = interface_right_lower(t)
        right_upper = interface_right_upper(t)

        mask = (
            ((x < left_lower) | (x > left_upper)) &
            ((x < right_lower) | (x > right_upper))
        )

        x_valid = x[mask[:, 0]]
        t_valid = t[mask[:, 0]]

        x_all.append(x_valid)
        t_all.append(t_valid)
        count += len(x_valid)

    x = np.concatenate(x_all)[:N].reshape(-1, 1)
    t = np.concatenate(t_all)[:N].reshape(-1, 1)

    return x, t

# ==========================================================
# OMEGA 2
# ==========================================================

def sample_omega2(N):

    t = np.random.uniform(
        t_min,
        t_max,
        (N,1)
    )

    left = interface_left_lower(t)
    right = interface_left_upper(t)

    x = left + (right - left) * np.random.rand(N,1)

    return x,t

# ==========================================================
# OMEGA 3
# ==========================================================

def sample_omega3(N):

    t = np.random.uniform(
        t_min,
        t_max,
        (N,1)
    )

    left = interface_right_lower(t)
    right = interface_right_upper(t)

    x = left + (right - left) * np.random.rand(N,1)

    return x,t


# # ==========================================================
# # RESIDUAL POINTS
# # ==========================================================

# Nr1 = 2000
# Nr2 = 2000
# Nr3 = 2000

# x_r1 , t_r1 = sample_omega1(Nr1)

# x_r2 , t_r2 = sample_omega2(Nr2)

# x_r3 , t_r3 = sample_omega3(Nr3)


# # ==========================================================
# # CHECK SAMPLING
# # ==========================================================

# plt.figure(figsize=(10,6))

# plt.scatter(
#     x_r1,
#     t_r1,
#     s=1,
#     label='Omega1'
# )


# plt.scatter(
#     x_r2,
#     t_r2,
#     s=1,
#     label='Omega2'
# )


# plt.scatter(
#     x_r3,
#     t_r3,
#     s=1,
#     label='Omega3'
# )

# plt.legend()

# plt.xlabel("x")
# plt.ylabel("t")

# plt.title("Residual Sampling")

# plt.show()
