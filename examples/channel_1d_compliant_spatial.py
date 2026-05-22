import numpy as np
import matplotlib.pyplot as plt

from fem.physics import SolidProperties, FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh, generate_compliant_wall_mesh
from fem.dofs import FluidDofHandler, FluidCompliantDofHandler
from fem.elements import ElementL3
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions, CompliantBoundaryConditions
from fem.post import plot_mode_shapes_1d
from fem.solver import StabilitySolver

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

# Get Fluid mesh configuration
fconfig = FluidConfig(
    height = height,
    ny = 10,
    spacing = "geometric",
    growth_rate = (1.0, 0),
    boundaries = { # IMPORTANT: Name the boundary as the corresponding key of the solid configuration dictionary, if it is a fluid-solid interface
        "top":      "compliant",                                         # Rigid wall
        #"bottom":  "wall"   # Fluid-solid interface
        "bottom":   "compliant"   # Fluid-solid interface
    }
)

# Generate meshes
fmesh = generate_fluid_mesh(fconfig)
cmesh = generate_compliant_wall_mesh(fconfig)
# DOFs handlers
fdofs = FluidDofHandler(mesh=fmesh)
cdofs = FluidCompliantDofHandler(
    fluid_dofs=fdofs,
    compliant_meshes={
        "bottom_compliant": cmesh,
        "top_compliant":    cmesh
    }
)
compliant_wall_configs = {
    "bottom_compliant": {"m": 2.0, "d": 0.05, "k": 250.0, "T": 12.0, "B": 4.0},
    "top_compliant":    {"m": 1.5, "d": 0.02, "k": 120.0, "T": 10.0, "B": 4.0}
}

# Get elements
felem = ElementL3(n_gauss=3)
selem = ElementL3(n_gauss=3)
# Compute matrices
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()
# ==============================================================================
# UPDATED: Setup Compliant Boundary Conditions
# ==============================================================================
# 1. Build the base fluid boundary definitions 
fbcs_fluid_base = FluidBoundaryConditions(dofs=fdofs)

# 2. Wrap them into the compliant boundary conditions handler
cbcs = CompliantBoundaryConditions(dofs=cdofs, fluid_bcs=fbcs_fluid_base)

# ==============================================================================
# UPDATED: Setup Solver and Execute for Compliant Walls
# ==============================================================================
# 3. Initialize the stability solver with your compliant handler 'cdofs'
fslv = StabilitySolver(cdofs, fprop)

w_input = 0.25 * fprop.V_ref / fprop.L_ref

# 4. Run the spatial solver passing the compliant boundary mapping class
k_sp, vec_sp, f_sp = fslv.solve_spatial(
    input_w=w_input, 
    bcs=cbcs,                                    # <-- Pass your compliant BCs object here
    fluid_matrices=fmat, 
    compliant_prop=compliant_wall_configs,                         # <-- Keeps global matrix assembly loop active
    target_k=(1.0 / fprop.L_ref)
)

print(k_sp * fprop.L_ref)
plot_mode_shapes_1d(eigvecs=vec_sp, eigvals=k_sp * fprop.L_ref, mode_idx=0, dofs=fdofs, y_coords_fluid=fmesh.coords.flatten() / fprop.L_ref)

plt.show()