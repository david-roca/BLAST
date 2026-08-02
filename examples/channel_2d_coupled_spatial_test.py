import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.physics import SolidProperties, FluidProperties
from fem.mesh import SolidConfig, FluidConfig, generate_fluid_mesh, generate_solid_mesh
from fem.dofs import CoupledDofHandler, FluidDofHandler, SolidDofHandler
from fem.elements import ElementQ9, ElementQ4
from fem.assembly import FluidMatrices, SolidMatrices
from fem.bcs import FluidBoundaryConditions, SolidBoundaryConditions, FSIBoundaryConditions
from fem.solver import StabilitySolver
from fem.post import plot_mesh_2d, plot_mode_shapes_2d,sort_modes_2d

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
height_s = 0.4
width_s = [width*0.05, width*0.9, width*0.05]
n_cell_y = 1
n_cell_x = 1

materials = {
    0: SolidProperties.from_isotropic(rho=7040, E=200e9, nu=0.42, damping_coeff=1e-9, dim=2),
    1: SolidProperties.from_isotropic(rho=2700, E=69e9, nu=0.42, damping_coeff=1e-9, dim=2)
}

# Prescribed displacements can be applied by adding the BC "fixed_x", "fixed_y", "fixed_z" or simply "fixed" (for prescribing all directions) to the corresponding boundary.
# Compliant boundaries can be applied by adding "spring_x", "spring_y", "spring_z" to the corresponding boundary. If so, a dictionary entry "k_spring" can be added to define the spring stiffnesses: either as a global value or a dictionary with values for each boundary (e.g., {"bottom": 1e5, "top": 1e6}).
# Multiple BCs can be applied to the same boundary by providing a list of BC types (e.g., ["fixed_x", "spring_y"]).
sconfig = {
    "bottom": SolidConfig(
        x0 = -0.5 * np.sum(width_s),
        y0 = -np.sum(height_s) * n_cell_y,
        cell_width = width_s,
        cell_height = height_s,
        nx = [1, 18, 1],
        ny = 64,
        cell_materials = [1, 0, 1],
        n_cell_x = n_cell_x,
        n_cell_y = n_cell_y,
        quadratic = True,
        boundaries = { # Admissible boundaries: "top", "bottom"; plus "left", "right" for 2D; plus "front" and "rear" for 3D
            "top":      "fluid",                    # Fluid-solid interface
            "left":     "periodic",                 # Periodic BCs of the left and right boundaries
            "bottom":   "fixed",                    # Rigid wall attachment
        #    "bottom":   ["fixed_x", "spring_y"],    # Compliant attachment with a spring in the y direction
        #    "k_spring": {"bottom": 1e5}             # Spring stiffness for the "spring_y" BC applied at the bottom boundary
        },
    ),
}

# Get Fluid mesh configuration
fconfig = FluidConfig(
    width = width,
    height = height,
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
plot_mesh_2d(smesh["bottom"].coords / np.array([height, np.sum(height_s) * n_cell_y]), smesh["bottom"].elements, show_nodes=False)
plot_mesh_2d(fmesh.coords / height, fmesh.elements, show_nodes=False)

plt.show()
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


# Solve fluid-only system
fslv = StabilitySolver(fdofs, fprop)
w_input = 0.25 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(1.0/fprop.L_ref))
print(k_sp * fprop.L_ref)

# Solve coupled FSI system
cslv = StabilitySolver(cdofs, fprop)
w_input = 0.25 * fprop.V_ref / fprop.L_ref

k_sp_c, vec_sp_c, f_sp_c = cslv.solve_spatial(w_input, cbcs, fmat, solid_matrices=smat, target_k=((1.0)/fprop.L_ref),n_modes=25,block_shear=False)
print(k_sp_c*fprop.L_ref)


k_sp_c, vec_sp_c, f_sp_c = sort_modes_2d(eigvecs=vec_sp_c, eigvals=k_sp_c,forces=f_sp_c, dofs=cdofs, coords_fluid=fmesh.coords/fprop.L_ref,tol=1e-1)
print(k_sp_c * fprop.L_ref)


plot_mode_shapes_2d(eigvecs=vec_sp_c, eigvals=k_sp_c * fprop.L_ref, mode_idx=0, dofs=cdofs, coords_fluid=fmesh.coords/fprop.L_ref, coords_solid= smesh["bottom"].coords / np.array([height, np.sum(height_s) * n_cell_y]))
plt.show()