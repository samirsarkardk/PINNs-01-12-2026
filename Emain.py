import torch
import torch.nn as nn
from Aconfig import (Config, config, DEVICE)
import matplotlib.pyplot as plt
import numpy as np
import os
import torch.optim as optim
from Bmodel import (PINN)
from Dloss import (PDE_Residual, Omega_Loss)
from Cdomain import (sample_omega)
import time
time_start = time.time()
c = config.c
x_max = config.x_max
x_min = config.x_min
t_min = config.t_min
t_max = config.t_max



# ==========================================================
# RESIDUAL POINTS
# ==========================================================

Nr = 8000


x_r , t_r = sample_omega(Nr)

x_r = torch.tensor(x_r, dtype=torch.float64, device=DEVICE)
t_r = torch.tensor(t_r, dtype=torch.float64, device=DEVICE)


omega1_x_i_1 = torch.linspace(x_min, -0.2 , 200, device=DEVICE).view(-1, 1)
omega1_x_i_2 = torch.linspace(-0.2 , +0.2 , 200, device=DEVICE).view(-1, 1)
omega1_x_i_3 = torch.linspace(0.2 , x_max, 200, device=DEVICE).view(-1, 1)


model = PINN().to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)


for epoch in range(config.num_epochs):
    optimizer.zero_grad()
    loss = Omega_Loss(model, x_r, t_r, omega1_x_i_1, omega1_x_i_2, omega1_x_i_3, config.c)
    loss.backward()
    optimizer.step()


    if epoch % 500 == 0 or epoch == config.num_epochs - 1:
        print(
            f"Epoch = {epoch:6d} | "
            f"Loss = {loss.item():.6e}"
        )


time_end = time.time()
print(f"Training time: {time_end - time_start:.2f} seconds")


os.makedirs("saved_models", exist_ok=True)

torch.save({
    "model": model.state_dict(),
}, "saved_models/hybrid_apinn.pth")

print("All trained models saved successfully.")