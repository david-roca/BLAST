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

# Fluid data based on Michelis et al. 2023
rho = 1.225
mu = 1.825e-5 # At 20 ºC
nu = mu/rho
# Position of analyzed point


Re = 1000
Uinf = 10.0
delta_disp = nu*Re/Uinf # diplacement thickness
delta = 2.853*delta_disp

print((Re/1.7208))

#print("Local boundary layer thickness is:",deltax*1000,"mm")
#print("Displacement thickness is:",(1.72*x/np.sqrt(Rex))*1000,"mm")
#print("Local Reynolds is:",(1.72*np.sqrt(Rex)))

# mesh
height = delta
width = np.pi*height

fprop = FluidProperties(
    rho=rho, 
    mu=mu, 
    L_ref=delta,
    V_ref=Uinf,
    base_flow="blasius" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
    #nx = 1,
    ny = 256,  # Remember nx=ny/4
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

# Input target 
w_input = 0.26 * fprop.V_ref / fprop.L_ref

k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=((0.54+0.083j)/fprop.L_ref),n_modes=10)
k_sp, vec_sp, f_sp = sort_modes_2d(eigvecs=vec_sp, eigvals=k_sp,forces=f_sp, dofs=fdofs, coords_fluid=fmesh.coords/fprop.L_ref)

print(k_sp * fprop.L_ref)
plot_mode_shapes_2d(eigvecs=vec_sp, eigvals=k_sp * fprop.L_ref, mode_idx=0, dofs=fdofs, coords_fluid=fmesh.coords/fprop.L_ref)
# Show plots
print(f"Most unstable spatial mode: w = {k_sp[0] * fprop.L_ref:.5f}")


plt.figure()
plt.plot(k_sp.real*fprop.L_ref,k_sp.imag*fprop.L_ref,'o')
plt.show()
