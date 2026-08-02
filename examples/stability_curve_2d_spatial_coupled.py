# %%
import numpy as np
import matplotlib.pyplot as plt
import os 
from scipy.interpolate import Akima1DInterpolator

from fem.physics import SolidProperties, FluidProperties
from fem.mesh import SolidConfig, FluidConfig, generate_fluid_mesh, generate_solid_mesh
from fem.dofs import CoupledDofHandler, FluidDofHandler, SolidDofHandler
from fem.elements import ElementQ9, ElementQ4
from fem.assembly import FluidMatrices, SolidMatrices
from fem.bcs import FluidBoundaryConditions, SolidBoundaryConditions, FSIBoundaryConditions
from fem.solver import StabilitySolver
from fem.post import plot_mesh_2d, sort_modes_2d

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

# Solid data
height_s = [0.1 * 0.4, 0.9 * 0.4]
width_s = width * 0.8
n_cell_y = 10
n_cell_x = 1

materials = {
    0: SolidProperties.from_isotropic(rho=2700, E=68.8e9, nu=0.33, damping_coeff=1e-6, dim=2),
    1: SolidProperties.from_isotropic(rho=1040, E=2.4e9, nu=0.42, damping_coeff=1e-6, dim=2)}


sconfig = {
    "bottom": SolidConfig(
        x0 = -0.5 * np.sum(width_s),
        y0 = -np.sum(height_s) * n_cell_y,
        cell_width = width_s,
        cell_height = height_s,
        nx = 13,
        ny = [3, 27],
        cell_materials = [0, 1],
        n_cell_x = n_cell_x,
        n_cell_y = n_cell_y,
        quadratic = True,
        boundaries = { # Admissible boundaries: "top", "bottom"; plus "left", "right" for 2D; plus "front" and "rear" for 3D
            "top":      "fluid",                    # Fluid-solid interface
            "bottom":   "fixed",                    # Rigid wall attachment
            "left":     "fixed_x",                 # Periodic BCs of the left and right boundaries
            "right":    "fixed_x",                 # Periodic BCs of the left and right boundaries
        #    "bottom":   ["fixed_x", "spring_y"],    # Compliant attachment with a spring in the y direction
        #    "k_spring": {"bottom": 1e5}             # Spring stiffness for the "spring_y" BC applied at the bottom boundary
        },
    ),
}

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
    nx=15,
    ny = 128,
    spacing = "geometric",
    growth_rate = (1.0, 0),
    boundaries = { # IMPORTANT: Name the boundary as the corresponding key of the solid configuration dictionary, if it is a fluid-solid interface
        "top":      "wall",                                         # Rigid wall
        "bottom":   sconfig["bottom"].get_fluid_solid_interface()   # Fluid-solid interface
    }
)

# Generate meshes
smesh = {}
for solid_domain, config in sconfig.items():
    smesh[solid_domain] = generate_solid_mesh(config)
fmesh = generate_fluid_mesh(fconfig)

# Plot mesh
#plot_mesh_2d(smesh["bottom"].coords / np.array([height, np.sum(height_s) * n_cell]), smesh["bottom"].elements, show_nodes=False)
#plot_mesh_2d(fmesh.coords / height, fmesh.elements, show_nodes=False)

# DOFs handlers
sdofs = {}
for solid_domain, mesh in smesh.items():
    sdofs[solid_domain] = SolidDofHandler(mesh=mesh, materials=materials)
fdofs = FluidDofHandler(mesh=fmesh)
cdofs = CoupledDofHandler(fluid_dofs=fdofs, solid_dofs=sdofs)

# Get elements
felem = ElementQ9(n_gauss=9)
selem = ElementQ9(n_gauss=9)

# Compute matrices
smat = {}
for solid_domain, dofs in sdofs.items():
    smat[solid_domain] = SolidMatrices(element=selem, dofs=dofs, materials=materials).assemble()
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

# Compute boundary conditions
sbcs = {}
for solid_domain, config in sconfig.items():
    sbcs[solid_domain] = SolidBoundaryConditions(dofs=sdofs[solid_domain], config=config.boundaries)
fbcs = FluidBoundaryConditions(dofs=fdofs)
cbcs = FSIBoundaryConditions(dofs=cdofs, solid_bcs=sbcs, fluid_bcs=fbcs)

# Solve coupled FSI system
cslv = StabilitySolver(cdofs, fprop)

wlst = np.linspace(0.22,0.32,100)
klst1=[]
klst2=[]
klst3=[]

# Fix wall channel flow
datapath='/home/benja/Documents/00_Satibility/DataPaper'
fix_complete=np.loadtxt(os.path.join(datapath,'spatial/beta_phononic_q1e6.txt'),delimiter=',',dtype=complex)
rigid_walls_real=Akima1DInterpolator(np.real(fix_complete[:,0]),np.real(fix_complete[:,1]))
rigid_walls_imag=Akima1DInterpolator(np.real(fix_complete[:,0]),np.imag(fix_complete[:,1]))

# loop of stabilty curve
for i in range(len(wlst)):
    w_input = wlst[i] * fprop.V_ref / fprop.L_ref
    target = rigid_walls_real(wlst[i])+rigid_walls_imag(wlst[i])*1j
    k_sp_c, vec_sp_c, f_sp_c = cslv.solve_spatial(w_input, cbcs, fmat, solid_matrices=smat, target_k=((target)/fprop.L_ref),n_modes=20,block_shear=True)
    k_sp_c, vec_sp_c, f_sp_c = sort_modes_2d(eigvecs=vec_sp_c, eigvals=k_sp_c, forces=f_sp_c, dofs=cdofs, coords_fluid=fmesh.coords/fprop.L_ref,tol=1e3)
    print(k_sp_c * fprop.L_ref)
    # Show plots
    klst1.append(k_sp_c[0] * fprop.L_ref)
    

plt.figure()
plt.plot(wlst,np.real(klst1),'o',label='PSub 2D')
plt.plot(wlst,rigid_walls_real(wlst),'--k',label='1D')
plt.xlabel('wave frequency')
plt.ylabel('Complex wave number')
plt.legend()

plt.figure()
plt.plot(wlst,np.imag(klst1),'o',label='PSub 2D')
plt.plot(wlst,rigid_walls_imag(wlst),'--k',label='1D')
plt.xlabel('wave frequency')
plt.ylabel('Complex wave number')
plt.legend()
plt.show()
