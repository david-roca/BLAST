import numpy as np
import matplotlib.pyplot as plt

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementQ9
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver
from fem.post import plot_mesh_2d,sort_modes_2d


sqRex = np.linspace(500,2e3,20)
Flst = np.linspace(100,300,20)

contour = np.zeros((len(sqRex),len(Flst)),dtype=complex)
contour1 = np.zeros((len(sqRex),len(Flst)),dtype=complex)
contour2 = np.zeros((len(sqRex),len(Flst)),dtype=complex)
contour3 = np.zeros((len(sqRex),len(Flst)),dtype=complex)
target_k = (0.54 + 0.083j)

for i in range(len(sqRex)):
    for j in range(len(Flst)):

        # Fluid data based on Michelis et al. 2023
        Uinf = 1
        rho = 1.225
        mu = 1.825e-5 # At 20 ºC
        nu = mu/rho
        # Define the Reynolds based on displacement thickness
        Re = 1.7208 * sqRex[i]
        # Displacement thickness
        delta_disp = nu * Re / Uinf
        # Local boundary layer thickness
        delta = 2.853 * delta_disp
        # mesh
        height = delta
        width = np.pi*height
        # Fluid properties
        fprop = FluidProperties(
            V_ref=Uinf,
            rho=rho, 
            mu=mu, 
            L_ref=delta,
            base_flow="blasius" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
        )
        # Get Fluid mesh configuration
        fconfig = FluidConfig(
            width = width,
            height = height,
            nx=1,
            ny = 200,  # Remember nx=ny/4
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
        # Input target 
        w = Flst[j] * Re / 1e6
        w_input = w * fprop.V_ref / fprop.L_ref

        k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(target_k/fprop.L_ref))
        k_sp, vec_sp, f_sp = sort_modes_2d(eigvecs=vec_sp, eigvals=k_sp,forces=f_sp, dofs=fdofs, coords_fluid=fmesh.coords/fprop.L_ref)
        target_k = k_sp[0] * fprop.L_ref
        
        print(k_sp[0] * fprop.L_ref, "at:",sqRex[i],w)
        contour[i,j] = k_sp[0]*fprop.L_ref
        contour1[i,j] = k_sp[1]*fprop.L_ref
        contour2[i,j] = k_sp[2]*fprop.L_ref
        contour3[i,j] = k_sp[3]*fprop.L_ref
        



X, W = np.meshgrid(sqRex,Flst)
plt.figure(figsize=(8, 6))
cp = plt.contourf(X, W, np.imag(contour), levels=50, cmap="jet")
# Add a colorbar and labels
cbar = plt.colorbar(cp)
cbar.set_label(r"$k_i \cdot L_{ref}$ (Spatial Growth Rate)", fontsize=12)
plt.xlabel(r"$x$ [m]", fontsize=12)
plt.ylabel(r"$\omega$ [rad/s]", fontsize=12)
plt.title("Spatial Stability Contour Map", fontsize=14)

plt.figure(figsize=(8, 6))
cp = plt.contourf(X, W, np.real(contour), levels=50, cmap="jet")
# Add a colorbar and labels
cbar = plt.colorbar(cp)
cbar.set_label(r"$k_i \cdot L_{ref}$ (Spatial Growth Rate)", fontsize=12)
plt.xlabel(r"$x$ [m]", fontsize=12)
plt.ylabel(r"$\omega$ [rad/s]", fontsize=12)
plt.title("Spatial Stability Contour Map", fontsize=14)

plt.show()

