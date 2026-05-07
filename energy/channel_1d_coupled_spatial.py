import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.physics import SolidProperties, FluidProperties
from fem.mesh import SolidConfig, FluidConfig, generate_fluid_mesh, generate_solid_mesh
from fem.dofs import CoupledDofHandler, FluidDofHandler, SolidDofHandler
from fem.elements import ElementL3
from fem.assembly import FluidMatrices, SolidMatrices
from fem.bcs import FluidBoundaryConditions, SolidBoundaryConditions, FSIBoundaryConditions
from fem.post import plot_mode_shapes_1d
from fem.solver import StabilitySolver
from energy.balance import EnergyBalance

# Fluid data
height = 2.0 * 4.2e-4
fprop = FluidProperties(
    Re=7500, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Solid data
height_s = [0.1 * 0.4, 0.9 * 0.4]
n_cell = 10
materials = {
    0: SolidProperties.from_isotropic(rho=2700, E=68.8e9, nu=0.33, damping_coeff=6.0e-9, dim=1),
    1: SolidProperties.from_isotropic(rho=1040, E=2.4e9, nu=0.42, damping_coeff=6.0e-8, dim=1),
}

# Solid mesh configuration (We define each solid domain as a dictionary entry)
# Boundary conditions for the solid domain
# Either "top" or "bottom" must be set to "fluid" or "fsi".
# To apply periodic BCs in the x-direction set either "left" or "right" to "periodic". In 3D, periodic BCs can also be applied in the z-direction seting either "front" or "rear" to "periodic".
# Prescribed displacements can be applied by adding the BC "fixed_x", "fixed_y", "fixed_z" or simply "fixed" (for prescribing all directions) to the corresponding boundary.
# Compliant boundaries can be applied by adding "spring_x", "spring_y", "spring_z" to the corresponding boundary. If so, a dictionary entry "k_spring" can be added to define the spring stiffnesses: either as a global value or a dictionary with values for each boundary (e.g., {"bottom": 1e5, "top": 1e6}).
# Multiple BCs can be applied to the same boundary by providing a list of BC types (e.g., ["fixed_x", "spring_y"]).
sconfig = {
    "bottom": SolidConfig(
        y0 = -np.sum(height_s) * n_cell,
        cell_height = height_s,
        ny = [3, 6],
        cell_materials = [0, 1],
        n_cell_y = n_cell,
        quadratic = True,
        boundaries = { # Admissible boundaries: "top", "bottom"; plus "left", "right" for 2D; plus "front" and "rear" for 3D
            "top":      "fluid",            # Fluid-solid interface
            "bottom":   "fixed",            # "fixed": Rigid wall attachment | "spring_y": Compliant attachment with a spring in the y direction
        #    "k_spring": {"bottom": 1e5}     # Spring stiffness for the "spring_y" BC applied at the bottom boundary
        },
    ),
}

# Get Fluid mesh configuration
fconfig = FluidConfig(
    height = height,
    ny = 96,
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

# DOFs handlers
sdofs = {}
for solid_domain, mesh in smesh.items():
    sdofs[solid_domain] = SolidDofHandler(mesh=mesh, materials=materials)
fdofs = FluidDofHandler(mesh=fmesh)
cdofs = CoupledDofHandler(fluid_dofs=fdofs, solid_dofs=sdofs)

# Get elements
felem = ElementL3(n_gauss=3)
selem = ElementL3(n_gauss=3)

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

# Compute admittance
w = 0.25 * fprop.V_ref / fprop.L_ref
Dmat = sbcs["bottom"].P.T @ (smat["bottom"].K0 - 1j * w * smat["bottom"].C0 - w**2 * smat["bottom"].M0) @ sbcs["bottom"].P
Y = -1j * w * sbcs["bottom"].P[-1, :] @ sp.sparse.linalg.spsolve(Dmat, sbcs["bottom"].P[-1, :].T)
print(f"Admittance: {Y}")

# Solve fluid-only system
fslv = StabilitySolver(fdofs, fprop)
w_input = 0.25 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fslv.solve_spatial(w_input, fbcs, fmat, target_k=(1.0/fprop.L_ref))
print(k_sp * fprop.L_ref)
plot_mode_shapes_1d(eigvecs=vec_sp, eigvals=k_sp * fprop.L_ref, mode_idx=0, dofs=fdofs, y_coords_fluid=fmesh.coords.flatten() / fprop.L_ref)

# Solve coupled FSI system
cslv = StabilitySolver(cdofs, fprop)
w_input = 0.25 * fprop.V_ref / fprop.L_ref
k_sp_c, vec_sp_c, f_sp_c = cslv.solve_spatial(w_input, cbcs, fmat, solid_matrices=smat, target_k=(1.0/fprop.L_ref), block_shear=True)

print(k_sp_c)



print(k_sp_c * fprop.L_ref)
plot_mode_shapes_1d(eigvecs=vec_sp_c, eigvals=k_sp_c * fprop.L_ref, mode_idx=0, dofs=cdofs, y_coords_fluid=fmesh.coords.flatten() / fprop.L_ref, y_coords_solid=smesh["bottom"].coords.flatten() / max(abs(smesh["bottom"].coords.flatten())))

pwr = EnergyBalance(eigvecs=vec_sp_c, eigvals=k_sp_c * fprop.L_ref, forces=f_sp_c, mode_idx=0, waveinput=w_input, dofs=cdofs, fprop=fprop, y_coords_fluid=fmesh.coords.flatten() / fprop.L_ref, y_coords_solid=smesh["bottom"].coords.flatten() / max(abs(smesh["bottom"].coords.flatten())))
pwr.compute_net_power()
print(pwr.K_net)

print(f_sp_c.shape)

plt.show()