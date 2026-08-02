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
from fem.post import plot_mesh_2d,plot_mode_shapes_2d,sort_modes_2d

# Fluid data based on Willey et al. 2023
rho = 1.225
mu = 1.825e-5 # At 20 ºC
nu = mu/rho
# Position of analyzed point
x =0.001
Rex = 1000
Uinf = Rex * nu/x
deltax = 1.0 #(nu/Uinf)*np.sqrt(Rex)
# mesh
height = deltax*1
width = np.pi*height

fprop = FluidProperties(
    #V_ref=Uinf,
    Re=1000,
    rho=rho, 
    mu=mu, 
    L_ref=deltax,
    base_flow="blasius" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
    nx=1,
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
plot_mesh_2d(fmesh.coords/height, fmesh.elements, show_nodes=False)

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
k_input = 0.2/fprop.L_ref

w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input, fbcs, fmat, target_w=((0.35+0.0125j)* fprop.V_ref / fprop.L_ref), n_modes=20)

print(f"Most unstable temporal mode: w = {w_tp[0] * fprop.L_ref / fprop.V_ref:.5f}")

w_tp, vec_tp, f_tp = sort_modes_2d(eigvecs=vec_tp, eigvals=w_tp,forces=f_tp, dofs=fdofs, coords_fluid=fmesh.coords/fprop.L_ref)

plot_mode_shapes_2d(eigvecs=vec_tp, eigvals=w_tp * fprop.L_ref / fprop.V_ref, mode_idx=0, dofs=fdofs, coords_fluid=fmesh.coords/fprop.L_ref)



plt.figure()
plt.plot(w_tp.real*(fprop.L_ref/fprop.V_ref),w_tp.imag*(fprop.L_ref/fprop.V_ref),'o')
plt.show()
