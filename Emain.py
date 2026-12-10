import torch
import torch.nn as nn
from Aconfig import (Config, DEVICE)
import matplotlib.pyplot as plt
import numpy as np
import os
import torch.optim as optim
from Bmodel import (PINN1, PINN2, PINN3)
from Dloss import (PDE_Residual, Omega1_Loss, Omega2_Loss, Omega3_Loss)
from Cdomain import (sample_omega1, sample_omega2, 
                     sample_omega3)
import time
time_start = time.time()
c = Config().c
x_max = Config().x_max
x_min = Config().x_min
t_min = Config().t_min
t_max = Config().t_max
delta = Config().delta


# ==========================================================
# RESIDUAL POINTS
# ==========================================================

Nr1 = 6000
Nr2 = 4000
Nr3 = 4000

x_r1 , t_r1 = sample_omega1(Nr1)
x_r2 , t_r2 = sample_omega2(Nr2)
x_r3 , t_r3 = sample_omega3(Nr3)

x_r1 = torch.tensor(x_r1, dtype=torch.float32, device=DEVICE)
t_r1 = torch.tensor(t_r1, dtype=torch.float32, device=DEVICE)
x_r2 = torch.tensor(x_r2, dtype=torch.float32, device=DEVICE)
t_r2 = torch.tensor(t_r2, dtype=torch.float32, device=DEVICE)
x_r3 = torch.tensor(x_r3, dtype=torch.float32, device=DEVICE)
t_r3 = torch.tensor(t_r3, dtype=torch.float32, device=DEVICE)

omega1_x_i_1 = torch.linspace(x_min, -0.2 - delta  , 200, device=DEVICE).view(-1, 1)
omega1_x_i_2 = torch.linspace(-0.2 + delta, +0.2 - delta, 200, device=DEVICE).view(-1, 1)
omega1_x_i_3 = torch.linspace(0.2 + delta, x_max, 200, device=DEVICE).view(-1, 1)

omega2_x_i_1 = torch.linspace(-0.2 - delta , -0.2 , 50, device=DEVICE).view(-1, 1)
omega2_x_i_2 = torch.linspace(-0.2 , -0.2 + delta , 50, device=DEVICE).view(-1, 1)

omega3_x_i_1 = torch.linspace(0.2 - delta , 0.2, 50, device=DEVICE).view(-1, 1)
omega3_x_i_2 = torch.linspace(0.2  ,0.2 + delta, 50, device=DEVICE).view(-1, 1)

# now collect points on the interfaces in the strip1
t_I_left_2 = torch.linspace(t_min, t_max, 1000, device=DEVICE).view(-1, 1)
x_I_left_2 = -0.2 - delta + c * t_I_left_2 
t_I_right_2 = torch.linspace(t_min, t_max, 1000, device=DEVICE).view(-1, 1)
x_I_right_2 = -0.2 + delta + c * t_I_left_2 

t_I_left_3 = torch.linspace(t_min, t_max, 1000, device=DEVICE).view(-1, 1)
x_I_left_3 = 0.2 - delta + c * t_I_left_3
t_I_right_3 = torch.linspace(t_min, t_max, 1000, device=DEVICE).view(-1, 1)
x_I_right_3 = 0.2 + delta + c * t_I_left_3

model1 = PINN1().to(DEVICE)
model2 = PINN2().to(DEVICE)
model3 = PINN3().to(DEVICE)


params = list(model1.parameters()) + list(model2.parameters()) + list(model3.parameters())
optimizer = optim.Adam(params, lr=Config().learning_rate)


for epoch in range(Config().num_epochs):
    optimizer.zero_grad()
    loss1 = Omega1_Loss(model1, x_r1, t_r1, omega1_x_i_1, omega1_x_i_2, omega1_x_i_3, Config().c)
    loss1.backward()
    optimizer.step()

    optimizer.zero_grad()
    loss2 = Omega2_Loss(model1, model2, x_r2, t_r2, omega2_x_i_1, omega2_x_i_2, x_I_left_2, t_I_left_2, x_I_right_2, t_I_right_2, Config().c)
    loss2.backward()
    optimizer.step()


    optimizer.zero_grad()
    loss3 = Omega3_Loss(model1, model3, x_r3, t_r3, omega3_x_i_1, omega3_x_i_2, x_I_left_3, t_I_left_3, x_I_right_3, t_I_right_3, Config().c)
    loss3.backward()    
    optimizer.step()

   
    if epoch % 500 == 0 or epoch == Config().num_epochs - 1:
        print(
            f"Epoch = {epoch:6d} | "
            f"Loss1 = {loss1.item():.6e} | "
            f"Loss2 = {loss2.item():.6e} | "
            f"Loss3 = {loss3.item():.6e} | "
        )


time_end = time.time()
print(f"Training time: {time_end - time_start:.2f} seconds")


os.makedirs("saved_models", exist_ok=True)

torch.save({
    "model1": model1.state_dict(),
    "model2": model2.state_dict(),
    "model3": model3.state_dict(),
}, "saved_models/hybrid_apinn.pth")

print("All trained models saved successfully.")