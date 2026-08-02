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

klst = np.linspace(0.8,1.2,30)
wlst1=[]
klst2=[]
klst3=[]

# Fix wall channel flow
datapath='/home/benja/Documents/00_Satibility/DataPaper'
fix_complete=np.loadtxt(os.path.join(datapath,'temporal/wvskappa.txt'),dtype=complex)
rigid_walls_real=Akima1DInterpolator(np.real(fix_complete[::-1,0]),fix_complete[::-1,1])
rigid_walls_imag=Akima1DInterpolator(np.real(fix_complete[::-1,0]),fix_complete[::-1,2])

for i in range(len(klst)):
    k_input = klst[i] / fprop.L_ref
    w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input,fbcs,fmat,target_w=(0.26/fprop.L_ref), n_modes=10)
    print(w_tp * fprop.L_ref/ fprop.V_ref)
    # Show plots
    wlst1.append(w_tp[0] * fprop.L_ref/ fprop.V_ref)
    
plt.figure()
plt.plot(klst,np.real(wlst1))
plt.plot(klst,rigid_walls_imag(klst),'--k')

plt.figure()
plt.plot(klst,np.imag(wlst1))
plt.plot(klst,rigid_walls_imag(klst),'--k')
plt.show()




