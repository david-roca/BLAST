# %%
import numpy as np
import matplotlib.pyplot as plt

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementQ9
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver
from fem.post import plot_mesh_2d,plot_mode_shapes_2d

# Fluid data
height = 2.0 * 4.2e-4
width = np.pi * height
fprop = FluidProperties(
    Re=10000, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
    ny = 128,  # Remember nx=ny/4
    spacing = "geometric",
    growth_rate = (1.0, 0),
    boundaries = { 
        "top":      "wall",   # Rigid wall
        "bottom":   "wall",   # Rigid wall
    }
)

# Generate meshes
fmesh = generate_fluid_mesh(fconfig)

# Plot mesh
plot_mesh_2d(fmesh.coords / height, fmesh.elements, show_nodes=False)

# Plot base flow velocity profile
y_data = fmesh.y_coords
V_data, dV_dy_data = fprop.get_base_flow(y_data)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(V_data / fprop.V_ref, y_data / fprop.L_ref, label="V")
ax.plot(dV_dy_data / fprop.V_ref * fprop.L_ref, y_data / fprop.L_ref, label="dV/dy")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc="upper right")
ax.set_ylabel('Y')
ax.set_title('Base flow velocity profile')

# DOF Handler
fdofs = FluidDofHandler(mesh=fmesh)

# Get elements
felem = ElementQ9(n_gauss=9)

# Compute fluid matrices
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

# Boundary conditions
fbcs = FluidBoundaryConditions(dofs=fdofs)

# Solve system
fslv = StabilitySolver(fdofs, fprop)

# Temporal problem
k_input = 1.0 / fprop.L_ref
w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input, fbcs, fmat, target_w=(0.26 * fprop.V_ref / fprop.L_ref), n_modes=10)
print(f"Most unstable temporal mode: w = {w_tp[0] * fprop.L_ref / fprop.V_ref:.5f}")

V_data, dV_dy_data = fprop.get_base_flow(fmesh.coords)
plot_mode_shapes_2d(eigvecs=vec_tp, eigvals=w_tp * fprop.L_ref / fprop.V_ref, mode_idx=0, dofs=fdofs, coords_fluid=fmesh.coords / fprop.L_ref)

# Show plots
plt.show()




exit()