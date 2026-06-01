import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import scipy.io as sio

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementL3
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import StabilitySolver,CompliantSolver

# Fluid data
height = 2.0 * 4.2e-4
fprop = FluidProperties(
    Re=10000, 
    L_ref=0.5 * height, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
)

# Get Fluid mesh configuration
fconfig = FluidConfig(
    height = height,
    ny = 100,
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
felem = ElementL3(n_gauss=3)

# Compute fluid matrices
fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

# Boundary conditions
fbcs = FluidBoundaryConditions(dofs=fdofs, fixed_p_node=False)

# Solve system
#fslv = StabilitySolver(fdofs, fprop)
K=2e7
compliant_properties = {'K': K, 'm': 2, 'B': 4*K}
fco = CompliantSolver(fdofs, fprop,compliant_props=compliant_properties)
k_input = 1.0 / fprop.L_ref
w_tp, vec_tp, f_tp = fco.solve_compliant_temporal(k_input, fbcs, fmat, target_w=(0.23 * fprop.V_ref / fprop.L_ref))
print(f"Most unstable spatial mode: w = {w_tp[0] * fprop.L_ref / fprop.V_ref:.6f}")













exit()
# Spatial problem
w_input = 0.26 * fprop.V_ref / fprop.L_ref
k_sp, vec_sp, f_sp = fco.solve_compliant_spatial(w_input, fbcs, fmat, target_k=(1.0 / fprop.L_ref), n_modes=250)
print(f"Most unstable spatial mode: k = {k_sp[0] * fprop.L_ref:.5f}")
