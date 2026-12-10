import torch
import torch.nn as nn
import torch.optim as optim
from Aconfig import (config, DEVICE)
import numpy as np


t_min = config.t_min
t_max = config.t_max
x_min = config.x_min
x_max = config.x_max
c = config.c


def PDE_Residual(model, x, t, c):
    # Ensure x and t require gradients for autograd
    x.requires_grad_(True)
    t.requires_grad_(True)

    # Forward pass through the model
    u = model(x, t)

    # Compute gradients
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    # PDE residual for the advection equation: u_t + c * u_x = 0
    residual = u_t + c * u_x

    return residual

def Omega_Loss(model, x, t, x_i_1, x_i_2, x_i_3, c):
    # Compute the PDE residual for Omega1
    residual = PDE_Residual(model, x, t, c)
    
    # Compute the loss as the mean squared error of the residual
    ResidualLoss = nn.MSELoss()(residual, torch.zeros_like(residual))
    
    # compute the initial condition loss
    u_i_1 = model(x_i_1, torch.zeros_like(x_i_1))
    u_i_2 = model(x_i_2, torch.zeros_like(x_i_2))
    u_i_3 = model(x_i_3, torch.zeros_like(x_i_3))

    I_1 = nn.MSELoss()(u_i_1, torch.zeros_like(u_i_1))
    I_2 = nn.MSELoss()(u_i_2, torch.ones_like(u_i_2))
    I_3 = nn.MSELoss()(u_i_3, torch.zeros_like(u_i_3))
    InitialConditionLoss = I_1 + I_2 + I_3

    x_bc = torch.full((200, 1), x_min, device=DEVICE)
    t_bc = torch.linspace(t_min, t_max, 200, device=DEVICE).view(-1, 1)
    BC = nn.MSELoss()(model(x_bc, t_bc), torch.zeros_like(x_bc))

    return ResidualLoss + InitialConditionLoss + BC
