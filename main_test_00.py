#%%
# %matplotlib widget

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.mesh import MeshConfig, CompliantWall, generate_mesh
from fem.post import plot_mesh_2d
from fem.dofs import DofHandler
from fem.elements import ElementQ9
from fem.assembly import FluidMatrices
from fem.physics import FluidProperties
from fem.bcs import BoundaryConditions
from fem.solver import StabilitySolver

# Close all plots
plt.close("all")

# Problem data
Re = 7500
rho_f = 1000
mu_f = 0.001
height = 2.0 * 4.2e-4
width = np.pi * height
width_solid = 0.25 * width

# 1D mesh
config1 = MeshConfig(
    height = height,
    ny = 64,
    spacing = "geometric",
    growth_rate = (1.05, 0),
    boundaries = {
        "top":    "wall", # Rigid wall
        "bottom": CompliantWall(0.0) # Compliant section
    }
)
fmesh1 = generate_mesh(config1)

# 2D mesh
config2 = MeshConfig(
    width = width,
    height = height,
    nx = 16,
    ny = 64,
    spacing = "uniform",
    # growth_rate = ([1.05, 1.05], [1, 1], [0, 0.2], [32, 32]), # Good for 'Blasius' if height = 10 * L_ref (L_ref = delta)
    growth_rate = (1.00, 0),
    boundaries = {
        "top":    "wall", # Rigid wall
        "bottom": "wall" #CompliantWall(start=-0.5 * width_solid, end=0.5 * width_solid, n_nodes=17) # Compliant section
    }
)
fmesh2 = generate_mesh(config2)
plot_mesh_2d(fmesh2, show_nodes=True)

# Fluid properties
# fprop = FluidProperties(Re=Re, L_ref=0.1 * height, rho=rho_f, mu=mu_f, base_flow="blasius") # For Blasius, we must set the domain height to be 10 * L_ref (boundary layer height)
fprop = FluidProperties(Re=Re, L_ref=0.5 * height, rho=rho_f, mu=mu_f, base_flow="poiseuille")

# Plot base flow velocity profile
y_data = fmesh2.y_coords
V_data, dV_dy_data = fprop.get_base_flow(y_data)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(V_data / fprop.V_ref, y_data / fprop.L_ref, label="V")
ax.plot(dV_dy_data / fprop.V_ref * fprop.L_ref, y_data / fprop.L_ref, label="dV/dy")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc="upper right")
ax.set_ylabel('Y')
ax.set_title('Base flow velocity profile')

# DOF Handler
fdof = DofHandler(mesh=fmesh2, n_dim=2)

# Choose element type
n_gauss = 9
felem = ElementQ9(n_gauss)

# Compute fluid matrices
fmat = FluidMatrices(element=felem, dofs=fdof, properties=fprop)

# Assembly fluid matrices
fmat.assemble()

# Boundary conditions
fbcs = BoundaryConditions(fdof)

# Solve problem
fslv = StabilitySolver(fdof, fprop)
w_input = 0.25 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fslv.solve_spatial(fmat, fbcs, w_input, target_k=(1.0/fprop.L_ref))
print(k_sp * fprop.L_ref)

# # Export matrices for MATLAB verification
# mat_dict = {
#     'M0_py':  fmat.M0,
#     'K0_py':  fmat.K0,
#     'K1_py':  fmat.K1,
#     'K11_py': fmat.K11,
#     'C0_py':  fmat.C0,
#     'C1_py':  fmat.C1,
#     'D0_py':  fmat.D0,
#     'D1_py':  fmat.D1,
#     'P0_py':  fbcs.P0,
#     'coords_py': fmesh2.coords,
#     'elem_py':   fmesh2.elements,
#     'free_dofs': fbcs.free_dofs,
#     'Q_py': Q,
#     'F_py': F,
# }
# sio.savemat('python_matrices.mat', mat_dict)

plt.show()

# %%
