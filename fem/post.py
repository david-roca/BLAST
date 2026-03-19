import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from fem.mesh import Mesh2D

def plot_mesh_2d(mesh: Mesh2D, show_nodes: bool = True):
    """
    Plots the 2D mesh
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # Extract the 4 corner nodes of each Q9 element
    corner_indices = mesh.elements[:, :4]
    # Map indices to physical coordinates
    polygons = mesh.coords[corner_indices]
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
        ax.scatter(mesh.coords[:, 0], mesh.coords[:, 1], c='red', s=5, zorder=3, label='Nodes')
        ax.legend(loc="upper right")
    # Adjust visualization settings
    ax.autoscale_view()
    ax.set_aspect('equal')    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f'Mesh: {len(mesh.elements)} Q9 Elements, {len(mesh.coords)} Nodes')
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    #plt.show(block=False)