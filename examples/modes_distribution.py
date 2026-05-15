import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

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
    Re=10000, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    height = height,
    ny = 300,#128,
    spacing = "geometric",
    growth_rate = (1.05, 0),
    boundaries = { 
        "top":      "wall",   # Rigid wall
        "bottom":   "wall",   # Rigid wall
    }
)

# Generate meshes
fmesh = generate_fluid_mesh(fconfig)

# DOF Handler
fdofs = FluidDofHandler(mesh=fmesh)

# Get elements
felem = ElementL3(n_gauss=5)

# Compute fluid matrices
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

# Boundary conditions
fbcs = FluidBoundaryConditions(dofs=fdofs, fixed_p_node=False)

# Solve system
fslv = StabilitySolver(fdofs, fprop)

# Spatial problem
w_input = 0.26 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(1.0 / fprop.L_ref), n_modes=200)
print(f"Most unstable spatial mode: k = {k_sp[0] * fprop.L_ref:.7f}")

# Temporal problem
k_input = 1.0 / fprop.L_ref
w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input, fbcs, fmat, target_w=(0.26 / fprop.L_ref), n_modes=500)
print(f"Most unstable temporal mode: w = {w_tp[0] * fprop.L_ref / fprop.V_ref:.7f}")

# Plot eigenvalues
fig, ax = plt.subplots(1, 4, figsize=(11,3))
ax[0].plot(np.real(w_tp * fprop.L_ref/ fprop.V_ref), np.imag(w_tp * fprop.L_ref/ fprop.V_ref), '.', color='darkblue', label='Spatial')
ax[0].set_xlabel(r'Real wave freq. $\omega_r$')
ax[0].set_ylabel(r'Complex wave freq. $\omega_i$')
ax[0].hlines(y=0,xmin=-5,xmax=5,linestyle='--',color='red')
ax[0].set_xlim([-0,1])
# Zoom 0
ax[1].plot(np.real(w_tp * fprop.L_ref/ fprop.V_ref), np.imag(w_tp * fprop.L_ref/ fprop.V_ref), '.', color='darkblue', label='Spatial')
ax[1].set_xlabel(r'Real wave freq. $\omega_r$')
ax[1].set_ylim([-2,0.1])
ax[1].set_xlim([-0,1.0])
ax[1].hlines(y=0,xmin=-5,xmax=5,linestyle='--',color='red')
# Zoom 2
ax[2].plot(np.real(w_tp * fprop.L_ref/ fprop.V_ref), np.imag(w_tp * fprop.L_ref/ fprop.V_ref), '.', color='darkblue', label='Spatial')
ax[2].set_xlabel(r'Real wave freq. $\omega_r$')
ax[2].set_ylim([-0.5,0.1])
ax[2].set_xlim([0,1])
ax[2].hlines(y=0,xmin=-5,xmax=5,linestyle='--',color='red')
# Zoom 3
ax[3].plot(np.real(w_tp * fprop.L_ref/ fprop.V_ref), np.imag(w_tp * fprop.L_ref/ fprop.V_ref), '.', color='darkblue', label='Spatial')
ax[3].set_xlabel(r'Real wave freq. $\omega_r$')
ax[3].set_ylim([-0.06,0.05])
ax[3].set_xlim([0.2,0.3])
ax[3].hlines(y=0,xmin=-5,xmax=5,linestyle='--',color='red')
plt.hlines
plt.tight_layout()
plt.show()