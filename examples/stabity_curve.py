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

k_sp_c_lst=[]
k_sp_lst=[]

Relst=np.linspace(100,2e4,30)
wlst=np.linspace(0.1,0.35,30)
contour_stability = np.zeros((len(wlst), len(Relst)))

for i in range(len(wlst)):
    for j in range(len(Relst)):
        # Fluid data
        height = 2.0 * 4.2e-4
        fprop = FluidProperties(
            Re=Relst[j], 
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
        w_input = wlst[i] * fprop.V_ref / fprop.L_ref
        k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(1.0 / fprop.L_ref))
        print(f"Most unstable spatial mode: k = {k_sp[0] * fprop.L_ref:.7f}")

        contour_stability[i, j] = np.imag(k_sp[0] * fprop.L_ref) 

X,Y = np.meshgrid(Relst, wlst)
plt.figure(figsize=(9, 6))
# Generate filled contour plot
contour = plt.contourf(X, Y, contour_stability, levels=100, cmap='jet')
# Add colorbar label
cbar = plt.colorbar(contour)
cbar.set_label(r'Dimensionless Spatial Wavenumber $k_{sp}[0] \cdot L_{ref}$', fontsize=12)
zero_line = plt.contour(X, Y, contour_stability,levels=[0.0],colors='black',linewidths=2.5)
# Label the zero line directly on the plot (optional but very helpful)
plt.clabel(zero_line, inline=True, fmt='Stability Curve', fontsize=10, colors='black')
# Labels and Styling
plt.xlabel(r'Reynolds Number (Re)', fontsize=12)
plt.ylabel(r'Frequency ($\omega_{lst}$)', fontsize=12)
plt.title(r'Stability Analysis', fontsize=14)

plt.tight_layout()
plt.show()