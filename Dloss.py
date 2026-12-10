import torch
import torch.nn as nn
import torch.optim as optim
from Aconfig import (Config, DEVICE)
import numpy as np
from Cdomain import (interface_left, interface_right)

config = Config()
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

def Omega1_Loss(model1, x, t, x_i_1, x_i_2, x_i_3, c):
    # Compute the PDE residual for Omega1
    residual = PDE_Residual(model1, x, t, c)
    
    # Compute the loss as the mean squared error of the residual
    ResidualLoss = nn.MSELoss()(residual, torch.zeros_like(residual))
    
    # compute the initial condition loss
    u_i_1 = model1(x_i_1, torch.zeros_like(x_i_1))
    u_i_2 = model1(x_i_2, torch.zeros_like(x_i_2))
    u_i_3 = model1(x_i_3, torch.zeros_like(x_i_3))

    I_1 = nn.MSELoss()(u_i_1, torch.zeros_like(u_i_1))
    I_2 = nn.MSELoss()(u_i_2, torch.ones_like(u_i_2))
    I_3 = nn.MSELoss()(u_i_3, torch.zeros_like(u_i_3))
    InitialConditionLoss = I_1 + I_2 + I_3

    x_bc = torch.full((200, 1), x_min, device=DEVICE)
    t_bc = torch.linspace(t_min, t_max, 200, device=DEVICE).view(-1, 1)
    BC = nn.MSELoss()(model1(x_bc, t_bc), torch.zeros_like(x_bc))

    return ResidualLoss + InitialConditionLoss + BC

def Omega2_Loss(model1, model2, x, t, x_i_1, x_i_2, x_I_l, t_I_l, x_I_r, t_I_r, c):
    # Compute the PDE residual for Omega2
    residual = PDE_Residual(model2, x, t, c)
    
    # Compute the loss as the mean squared error of the residual
    ResidualLoss = nn.MSELoss()(residual, torch.zeros_like(residual))
    
    # compute the initial condition loss
    u_i_1 = model2(x_i_1, torch.zeros_like(x_i_1))
    I_1 = nn.MSELoss()(u_i_1, torch.zeros_like(u_i_1))
    u_i_2 = model2(x_i_2, torch.zeros_like(x_i_2))
    I_2 = nn.MSELoss()(u_i_2, torch.ones_like(u_i_2))
    I = I_1 + I_2

    # Left interface conditions

    # average loss
    u_l_1 = model1(x_I_l, t_I_l)
    u_l_2 = model2(x_I_l, t_I_l)
    LAL = nn.MSELoss()(u_l_1, u_l_2)
    
    # residual loss difference
    res_l_1 = PDE_Residual(model1, x_I_l, t_I_l, c)
    res_l_2 = PDE_Residual(model2, x_I_l, t_I_l, c)
    LRL = nn.MSELoss()(res_l_1, res_l_2)

    # Right interface conditions

    # average loss

    u_r_1 = model1(x_I_r, t_I_r)
    u_r_2 = model2(x_I_r, t_I_r)
    RAL = nn.MSELoss()(u_r_1, u_r_2)

    # residual loss difference
    res_r_1 = PDE_Residual(model1, x_I_r, t_I_r, c)
    res_r_2 = PDE_Residual(model2, x_I_r, t_I_r, c)
    RRL = nn.MSELoss()(res_r_1, res_r_2)

    return ResidualLoss + I + LAL + LRL + RAL + RRL


def Omega3_Loss(model1, model3,  x, t, x_i_1, x_i_2, x_I_l, t_I_l, x_I_r, t_I_r, c):
    # Compute the PDE residual for Omega3
    residual = PDE_Residual(model3, x, t, c)
    
    # Compute the loss as the mean squared error of the residual
    ResidualLoss = nn.MSELoss()(residual, torch.zeros_like(residual))
    
    # compute the initial condition loss
    u_i_3_1 = model3(x_i_1, torch.zeros_like(x_i_1))
    I_13 = nn.MSELoss()(u_i_3_1, torch.ones_like(u_i_3_1))
    u_i_3_3 = model3(x_i_2, torch.zeros_like(x_i_2))
    I_23 = nn.MSELoss()(u_i_3_3, torch.zeros_like(u_i_3_3))
    I3 = I_13 + I_23

    # Left interface conditions

    # average loss
    u_l_1 = model1(x_I_l, t_I_l)
    u_l_3 = model3(x_I_l, t_I_l)
    LAL3 = nn.MSELoss()(u_l_1, u_l_3)
    
    # residual loss difference
    res_l_1 = PDE_Residual(model1, x_I_l, t_I_l, c)
    res_l_3 = PDE_Residual(model3, x_I_l, t_I_l, c)
    LRL3 = nn.MSELoss()(res_l_1, res_l_3)

    # Right interface conditions

    # average loss

    u_r_1 = model1(x_I_r, t_I_r)
    u_r_3 = model3(x_I_r, t_I_r)
    RAL3 = nn.MSELoss()(u_r_1, u_r_3)

    # residual loss difference
    res_r_1 = PDE_Residual(model1, x_I_r, t_I_r, c)
    res_r_3 = PDE_Residual(model3, x_I_r, t_I_r, c)
    RRL3 = nn.MSELoss()(res_r_1, res_r_3)

    return ResidualLoss +  I3 + LAL3 + LRL3 + RAL3 + RRL3

