# %%
import numpy as np
import matplotlib.pyplot as plt
import os 
from scipy.interpolate import Akima1DInterpolator

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementQ9
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver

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

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
    ny = 32,  # Remember nx=ny/4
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

wlst = np.linspace(0.4,0.1,30)
klst1=[]
klst2=[]
klst3=[]

# Fix wall channel flow
datapath='/home/benja/Documents/00_Satibility/DataPaper'
fix_complete=np.loadtxt(os.path.join(datapath,'spatial/kappa.txt'),dtype=complex)
rigid_walls_real=Akima1DInterpolator(np.real(fix_complete[:,0]),fix_complete[:,1])
rigid_walls_imag=Akima1DInterpolator(np.real(fix_complete[:,0]),fix_complete[:,2])



for i in range(len(wlst)):

    w_input = wlst[i] * fprop.V_ref / fprop.L_ref
    k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=((rigid_walls_real(wlst[i])+1j*rigid_walls_imag(wlst[i]))/fprop.L_ref))
    print(k_sp * fprop.L_ref)
    # Show plots
    klst1.append(k_sp[0] * fprop.L_ref)
    

plt.figure()
plt.plot(wlst,np.real(klst1))
plt.plot(wlst,rigid_walls_imag(wlst),'--k')


plt.figure()
plt.plot(wlst,np.imag(klst1))
plt.plot(wlst,rigid_walls_imag(wlst),'--k')
plt.show()




