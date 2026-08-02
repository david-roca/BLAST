# %%
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementQ9
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver
from fem.post import plot_mesh_2d

# Fluid data
height = 2.0 * 4.2e-4
width = np.pi * height
fprop = FluidProperties(
    Re=7500, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)



nylst=2**np.arange(1, 9)
kappalst=[]

for i in range(len(nylst)):

    # Get Fluid mesh configuration
    fconfig = FluidConfig(
        width = width,
        height = height,
        ny = int(nylst[i]),  # Remember nx=ny/4
        spacing = "geometric",
        growth_rate = (1.0, 0),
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
    felem = ElementQ9(n_gauss=9)
    # Compute fluid matrices
    fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()
    # Boundary conditions
    fbcs = FluidBoundaryConditions(dofs=fdofs)
    # Solve system
    fslv = StabilitySolver(fdofs, fprop)
    w_input = 0.25 * fprop.V_ref / fprop.L_ref
    k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(1.0/fprop.L_ref))
    print(k_sp * fprop.L_ref)

    kappalst.append(k_sp[0] * fprop.L_ref)

# Show plots

plt.figure()
plt.plot(nylst,np.real(kappalst),"-o")

plt.figure()
plt.plot(nylst,np.imag(kappalst),"-o")

plt.show()