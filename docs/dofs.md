# Degrees of Freedom Management (`dofs.py`)

The `dofs.py` module bridges the physical geometry (`Mesh`) and the algebraic system (`StabilitySolver`). It maps physical variables (like velocity, pressure, and solid displacement) to indices in the global matrices.

Understanding how to query the `FluidDofHandler`, `SolidDofHandler` or `CoupledDofHandler` is critical for **post-processing**, as it allows you to extract specific physical fields from the raw eigenvectors returned by the solver.

---

## 1. Understanding DOF Arrays

The `FluidDofHandler` and `SolidDofHandler` objects store arrays that map specific nodal Degrees of Freedom (DOFs) to its global system index. 
If a node does *not* possess a certain DOF (for example, mid-element nodes in a Taylor-Hood element do not have pressure DOFs), the array stores `-1`.

### Fluid DOFs (`FluidDofHandler`)
* `dofs.v_dofs`: Shape `(n_nodes, 2)`. Contains global indices for fluid velocity components of each node.
* `dofs.p_dofs`: Shape `(n_nodes, 1)`. Contains global indices for fluid pressure. Nodes without pressure DOFs will have `-1` in this array.

*Note: You can access DOF indices for a specific node set using the* `v_dofs_({node_set})`, `p_dofs_({node_set})` *and* `dofs_({node_set})` *methods, where* `{node_set}` *can be any of the keys defined in the* `nodes_` *dictionary of the associated* `Mesh` *object (e.g.,* `"bottom"`, `"top"`, `"int"`, *etc.).*

```python
# Example: Extracting velocity DOFs for the bottom boundary
u_dofs_bottom = dofs.v_dofs_("bottom")[:, 0]
v_dofs_bottom = dofs.v_dofs_("bottom")[:, 1]

# Example: Extracting pressure DOFs for the entire mesh
p_dofs_all = dofs.p_dofs_("all")[:, 0] # This is equivalent to dofs.p_dofs[dofs.p_dofs != -1, 0]
```

### Solid DOFs (`SolidDofHandler`)
* `dofs.u_dofs`: Shape `(n_nodes, n_dim)`. Contains global indices for solid displacements.
* `dofs.q_dofs`: Dictionary mapping the internal resonator DOFs to their global indices. The keys correspond to material indices as defined in the `Mesh` object. For each material, the shape of the array is `(n_nodes, n_res)`, where `n_res` is the number of local resonance modes (determined by the material properties). Nodes without internal resonator DOFs will have `-1` in this array. 

*Note: You can access DOF indices for a specific node set using the* `u_dofs_({node_set})`, `q_dofs_({node_set})` *and* `dofs_({node_set})` *methods, where* `{node_set}` *can be any of the keys defined in the* `nodes_` *dictionary of the associated* `Mesh` *object (e.g.,* `"bottom"`, `"top"`, `"int"`, *etc.).*

```python
# Example: Extracting solid displacement DOFs for the left boundary
ux_dofs_left = dofs.u_dofs_("left")[:, 0]
uy_dofs_left = dofs.u_dofs_("left")[:, 1]

# Example: Extracting internal resonator DOFs for material index 2
q_dofs_mat2 = dofs.q_dofs_[2]
q_dofs_mat2 = q_dofs_mat2[q_dofs_mat2 != -1] # Filter out nodes without resonator DOFs 

```

---

## 2. Coupled System DOFs (`CoupledDofHandler`)

The `CoupledDofHandler` combines the DOF mappings from the fluid and solid domains, stacking their respective DOFs into a single global vector. The handler manages the offsets for each domain, allowing you to query the global indices for any variable across the coupled system.

Specifically, the `CoupledDofHandler` contains the `FluidDofHandler` and `SolidDofHandler` objects of the different domains in the attributes `fluid_dofs` and `solid_dofs` (dictionary for multiple solid domains). You can directly access `v_dofs`, `p_dofs`, `u_dofs` and `q_dofs` from the `CoupledDofHandler` as well, which will return the global indices for each variable across the entire coupled system. Since multiple solid domains are supported, the `u_dofs` and `q_dofs` return dictionaries that map each solid domain name to its respective DOF array. The object also includes `f_dofs` array and `s_dofs` dictionary of arrays, which return the global indices for all fluid and solid DOFs, respectively.

It is possible to extract specific DOF indices for a given node set with the `global_dofs_from({domain_key}, {attr_name}, {node_set})` method. The `{domain_key}` can be `"fluid"` or the name of a solid domain defined in the configuration, `{attr_name}` can be `"v_dofs_"`, `"p_dofs_"`, `"u_dofs_"` or `"q_dofs_"`, and `{node_set}` can be any of the keys defined in the `nodes_` dictionary of the associated `Mesh` object (e.g., `"bottom"`, `"top"`, `"int"`, etc.).

### Example 1: Extract and plot the pressure field from the eigenvector
```python
import matplotlib.pyplot as plt

# 1. Get the global matrix indices for pressure
# "fluid": We want to query the fluid DOFs
# "p_dofs_": Attribute we want to access from the FluidDofHandler
# "all": Argument to the attribute: we want the pressure DOFs for all nodes in the mesh (this filters out the -1 entries automatically)
p_indices = dofs.global_dofs_from("fluid", "p_dofs_", "all")

# 2. Get the coordinates of the nodes that have pressure DOFs
p_coords = dofs.fluid_dofs.mesh.base_coords_("all") 

# 3. Extract the physical pressure values from the eigenvector
pressure_field = eigvec[p_indices, 0] # Assuming we want the 1st mode

# 4. Plot the real part of the pressure fluctuation
plt.plot(pressure_field.real, p_coords)
plt.title("Pressure Mode Shape")
plt.xlabel("Pressure")
plt.ylabel("Y Coordinate")
plt.show()
```

### Example 2: Extract and plot the vertical solid displacement at the FSI boundary from the eigenvector
```python
import matplotlib.pyplot as plt

# 1. Get the global DOF indices for the solid displacement on the bottom wall
# "bottom": The key identifying the solid domain we defined in the solid configuration dictionary
# "u_dofs_": The attribute inside SolidDofHandler we want to access
# "top": We want the DOFs for nodes in this solid domain boundary
u_indices = dofs.global_dofs_from_("bottom", "u_dofs_", "top")

# 2. Assuming 2D, extract the y-displacement (wall-normal)
uy_indices = u_indices[:, 1]

# 3. Extract the displacement mode shape from the eigenvector
uy_disp = eigvec[uy_indices, 0] # Assuming we want the 1st mode

# 4. Extract corresponding coordinates
x_coords = dofs.solid_dofs["bottom"].mesh.coords_("top")[:, 0]

# 5. Plot displacement field
plt.plot(x_coords, uy_disp.real)
plt.title("Vertical Displacement at FSI Boundary")
plt.xlabel("X Coordinate")
plt.ylabel("Y Displacement")
plt.show()
```

---

## Additional Notes

The `FluidDofHandler` and `SolidDofHandler` contain their respective `Mesh` objects, as well as an `element_dofs` attribute that acts as a DOFs connectivity array (typically used in the system matrices assembly process).