# Number of elements convergence in temporal stability analysis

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
from fem.solver import StabilitySolver

# Reynolds number
Re = 10000

# Wavenumber for temporal stability analysis
k_input = 1.0

# Number of modes
n_modes = 16

# Fluid data
fprop = FluidProperties(
    Re=Re, 
    L_ref=1.0, 
    rho=1.0, 
    mu=1.0 / Re, 
    base_flow="poiseuille" 
)

# Element type
felem = ElementL3(n_gauss=3)

# Number of elements
N_ele = 2 ** np.arange(5, 11)

# Array to store results complex frequency
w_unst = np.zeros(len(N_ele), dtype=complex)

# List to store eigenvectors for the most unstable mode (variable size)
v_unst = []

for i, n in enumerate(N_ele):

    # Get Fluid mesh configuration
    fconfig = FluidConfig(
        height = 2 * fprop.L_ref,
        ny = n,
        spacing = "uniform",
        boundaries = { 
            "top":      "wall",   # Rigid wall
            "bottom":   "wall",   # Rigid wall
        }
    )

    # Generate meshes
    fmesh = generate_fluid_mesh(fconfig)

    # DOF Handler
    fdofs = FluidDofHandler(mesh=fmesh)

    # Compute fluid matrices
    fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

    # Boundary conditions
    fbcs = FluidBoundaryConditions(dofs=fdofs)

    # Solve system
    fslv = StabilitySolver(fprop, fdofs, bcs=fbcs, fluid_matrices=fmat)

    # Temporal stability problem
    w_tp, vec_tp, f_tp = fslv.solve_temporal(k_input, target_frequency=0.23, n_modes=16)

    # Find most unstable mode by growth rate (largest imaginary part)
    idx_max = np.argmax(np.imag(w_tp))

    # Store results in numpy arrays
    w_unst[i] = w_tp[idx_max]

    # Retrive velocities
    v_unst.append(np.array([fmesh.coords[:, 0], vec_tp[fdofs.v_dofs[:, 0], idx_max], vec_tp[fdofs.v_dofs[:, 1], idx_max]], dtype=complex))

    print(f"Most unstable temporal mode: w = {w_unst[i]:.6f} for N = {n}")

reference = 0.237526 + 0.003739j
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
# Plot convergence of growth rate
ax[0].plot(N_ele, np.imag(w_unst), 'o-')
ax[0].axhline(np.imag(reference), color='r', linestyle='--', label='Reference')
ax[0].set_xscale('log', base=10)
ax[0].set_ylabel('Growth rate')
ax[1].plot(N_ele, np.real(w_unst), 'o-')
ax[1].axhline(np.real(reference), color='r', linestyle='--', label='Reference')
ax[1].set_xscale('log', base=10)
ax[1].set_xlabel('Number of elements (N)')
ax[1].set_ylabel('Frequency')

# Plot eigenvector of the most unstable mode for the finest mesh
fig, ax = plt.subplots(1, 2, figsize=(10, 6))
for i, v in enumerate(v_unst):
    ax[0].plot(np.abs(v[1, :]), v[0, :], label=N_ele[i])
    ax[0].set_xlabel('u')
    ax[0].set_ylabel('y')
    ax[1].plot(np.abs(v[2, :]), v[0, :], label=N_ele[i])
    ax[1].set_xlabel('v')
    ax[1].legend()

# Show plots
plt.show()
