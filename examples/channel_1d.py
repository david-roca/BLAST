# %%
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementL3
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver

# Fluid data
height = 2.0 * 4.2e-4
fprop = FluidProperties(
    Re=6000, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    height = height,
    ny = 128,
    spacing = "geometric",
    growth_rate = (1.05, 0),
    boundaries = { 
        "top":      "wall",   # Rigid wall
        "bottom":   "wall",   # Rigid wall
    }
)

# Generate meshes
fmesh = generate_fluid_mesh(fconfig)

# Plot base flow velocity profile
y_data = fmesh.y_coords
V_data, dV_dy_data = fprop.get_base_flow(y_data)
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(V_data / fprop.V_ref, y_data / fprop.L_ref, label="V")
ax1.plot(dV_dy_data / fprop.V_ref * fprop.L_ref, y_data / fprop.L_ref, label="dV/dy")
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc="upper right")
ax1.set_ylabel('Y')
ax1.set_title('Base flow velocity profile')

# DOF Handler
fdofs = FluidDofHandler(mesh=fmesh)

# Get elements
felem = ElementL3(n_gauss=3)

# Compute fluid matrices
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

# Boundary conditions
fbcs = FluidBoundaryConditions(dofs=fdofs)

# Solve system
fslv = StabilitySolver(fprop, fdofs, bcs=fbcs, fluid_matrices=fmat)

# Spatial problem
w_input = 0.26 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, target_wavenumber=(1.0 / fprop.L_ref), n_modes=250)
print(f"Most unstable spatial mode: k = {k_sp[0] * fprop.L_ref:.5f}")

# Temporal problem
k_input = 1.0 / fprop.L_ref
w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input, target_frequency=(0.26 * fprop.V_ref / fprop.L_ref), n_modes=250)
print(f"Most unstable temporal mode: w = {w_tp[0] * fprop.L_ref / fprop.V_ref:.5f}")

# Plot eigenvalues
fig2, ax2 = plt.subplots(1, 2, figsize=(10, 5))
ax2[0].plot(np.real(k_sp * fprop.L_ref), np.imag(k_sp * fprop.L_ref), '.', label='Spatial')
ax2[0].set_xlim(0.0, 1.5)
ax2[0].set_ylim(-0.05, 1.0)
ax2[0].set_xlabel('Real k')
ax2[0].set_ylabel('Imaginary k')
ax2[0].grid(True, linestyle='--', alpha=0.5)
ax2[0].set_title(f'Spatial stability (Re = {fprop.Re:.0f}, w = {w_input * fprop.L_ref / fprop.V_ref:.2f})')
ax2[1].plot(np.real(w_tp * fprop.L_ref / fprop.V_ref), np.imag(w_tp * fprop.L_ref / fprop.V_ref), '.', label='Temporal')
ax2[1].set_xlim(0.0, 1.0)
ax2[1].set_ylim(-0.6, 0.1)
ax2[1].set_xlabel('Real w')
ax2[1].set_ylabel('Imaginary w')
ax2[1].grid(True, linestyle='--', alpha=0.5)
ax2[1].set_title(f'Temporal stability (Re = {fprop.Re:.0f}, k = {k_input * fprop.L_ref:.2f})')

# Show plots
plt.show()

# %%
