import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler

def plot_mesh_2d(coords: np.ndarray, elements: np.ndarray, show_nodes: bool = True):
    """
    Plots the 2D mesh
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # Extract the 4 corner nodes of each Q9 element
    corner_indices = elements[:, :4]
    # Map indices to physical coordinates
    polygons = coords[corner_indices]
    # Create the "Patch" collection
    mesh_patch = PolyCollection(
        polygons, 
        facecolors='none',
        edgecolors='black',
        linewidths=0.75
    )
    # Add the collection to the axes
    ax.add_collection(mesh_patch)
    # Optional: Scatter plot to show all nodes (corners + mid-sides + centers)
    if show_nodes:
        # zorder=3 ensures nodes are drawn on top of the mesh lines
        ax.scatter(coords[:, 0], coords[:, 1], c='red', s=5, zorder=3, label='Nodes')
        ax.legend(loc="upper right")
    # Adjust visualization settings
    ax.autoscale_view()
    ax.set_aspect('equal')    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f'Mesh: {len(elements)} Q9 Elements, {len(coords)} Nodes')
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    #plt.show(block=False)

def plot_mode_shapes_1d(eigvecs: np.ndarray, eigvals: np.ndarray, mode_idx: int, dofs: FluidDofHandler | CoupledDofHandler, y_coords_fluid: np.ndarray, y_coords_solid: np.ndarray = None):
    """
    Plots the Real part and Amplitude of the mode shapes for a given eigenvalue.
    
    Parameters:
    - eigvecs: The full eigenvector matrix from the solver
    - mode_idx: The index of the mode you want to plot (e.g., 0 for the most unstable)
    - dofs: DOF handler object
    - y_coords_fluid: The y-coordinates for the fluid nodes
    - y_coords_solid: The y-coordinates for the solid nodes
    """
    # Check is it is a coupled system
    is_coupled = isinstance(dofs, CoupledDofHandler) and y_coords_solid is not None 
    # Extract the single complex eigenvector for the chosen mode
    mode = eigvecs[:, mode_idx]
    # ---------------------------------------------------------
    # 1. EXTRACT DOF INDICES 
    # ---------------------------------------------------------
    # Assuming dofs.v_dofs is shape (N_fluid_nodes, 2) for u and v velocities
    vx_idx = dofs.v_dofs[:, 0]
    vy_idx = dofs.v_dofs[:, 1]
    p_idx  = dofs.p_dofs.flatten()
    if is_coupled:
        u_idx = dofs.u_dofs.flatten()
    # Extract the actual complex mode shapes arrays
    phi_vx = mode[vx_idx]
    phi_vy = mode[vy_idx]
    phi_p  = mode[p_idx[p_idx != -1]]
    if is_coupled:
        phi_u  = mode[u_idx]
    # ---------------------------------------------------------
    # 2. SET UP THE PLOT (1x4 Grid)
    # ---------------------------------------------------------
    if is_coupled:
        fig, axs = plt.subplots(1, 4, figsize=(16, 5), sharey=False)
    else:
        fig, axs = plt.subplots(1, 3, figsize=(12, 5), sharey=False)
    fig.suptitle(f'Mode Shape Profiles (Mode {1 + mode_idx}): λ = {eigvals[mode_idx]:.5f}', fontsize=14, fontweight='bold')
    # Styles
    real_style = {'color': 'tab:blue', 'linestyle': '-', 'linewidth': 2, 'label': 'Real'}
    amp_style  = {'color': 'tab:red', 'linestyle': '--', 'linewidth': 2, 'label': 'Amplitude'}
    # Subplot 1: Fluid X-Velocity (u)
    axs[0].plot(np.real(phi_vx), y_coords_fluid, **real_style)
    axs[0].plot(np.abs(phi_vx),  y_coords_fluid, **amp_style)
    axs[0].set_title('X-Velocity ($u$)')
    axs[0].set_xlabel('Velocity')
    axs[0].set_ylabel('y-coordinate')
    axs[0].grid(True, linestyle=':', alpha=0.7)
    axs[0].legend()
    # Subplot 2: Fluid Y-Velocity (v)
    axs[1].plot(np.real(phi_vy), y_coords_fluid, **real_style)
    axs[1].plot(np.abs(phi_vy),  y_coords_fluid, **amp_style)
    axs[1].set_title('Y-Velocity ($v$)')
    axs[1].set_xlabel('Velocity')
    axs[1].grid(True, linestyle=':', alpha=0.7)
    # Subplot 3: Fluid Pressure (p)
    axs[2].plot(np.real(phi_p), y_coords_fluid[::2], **real_style)
    #axs[2].plot(np.abs(phi_p),  y_coords_fluid[::2], **amp_style)
    axs[2].set_title('Pressure ($p$)')
    axs[2].set_xlabel('Pressure')
    axs[2].grid(True, linestyle=':', alpha=0.7)
    if is_coupled:
        # Subplot 4: Solid Displacement
        axs[3].plot(np.real(phi_u), y_coords_solid, **real_style)
        axs[3].plot(np.abs(phi_u),  y_coords_solid, **amp_style)
        axs[3].set_title('Solid Displacement')
        axs[3].set_xlabel('Displacement')
        axs[3].grid(True, linestyle=':', alpha=0.7)
    # Clean up layout
    plt.tight_layout()
    #plt.show()