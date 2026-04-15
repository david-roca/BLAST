# Mesh Data Structure (`mesh.py`)

The `mesh.py` module is responsible for generating the finite element geometry. While the `FluidConfig` and `SolidConfig` dataclasses handle the *definition* of the mesh (see [Problem Setup](problem_setup.md)), the resulting `Mesh` object is what you will interact with when writing custom post-processing scripts or plotting results.

This page explains how to extract coordinates, node and element sets from a generated `Mesh` object.

---

## 1. Accessing Global Coordinates

The `Mesh` object stores the physical locations of all nodes in the `coords` array.

* `mesh.n_dim`: The dimensionality of the mesh (1 or 2).
* `mesh.n_nodes`: The total number of nodes.
* `mesh.coords`: A NumPy array of shape `(n_nodes, n_dim)` containing the spatial coordinates.

```python
# Extracting coordinates for a 2D mesh
x_coords = mesh.coords[:, 0]
y_coords = mesh.coords[:, 1]

# Extracting coordinates for a 1D mesh
y_coords = mesh.coords[:, 0]
```

*Note: You can also obtain the unique $x$ and $y$ coordinates using the* `x_coords` *and* `y_coords` *properties of the* `Mesh` *object.* 

---

## 2. Working with Node Sets (`nodes_`)

Instead of searching for nodes by their values, the `Mesh` object automatically groups node indices into physical regions using the `nodes_` dictionary.

Common keys in the `mesh.nodes_` dictionary include:
* `"bottom"`, `"top"`, `"left"`, `"right"`: Nodes lying on the respective geometric boundaries.
* `"{domain_name}_fsi"` (only for fluid domains): Nodes located on a fluid-solid interface, where `{domain_name}` is the name of the domain defined in the configuration.
* `"{domain_name}_wall"` (only for fluid domains): Nodes where fixed boundary conditions are applied. Typically, the nodes not included in the fluid-solid interface of the `{domain_name}` boundary.

Alternatively, you can call the `list_nodes_({node_set})` and `list_base_nodes_({node_set})` methods to get, for a specific `{node_set}`, all the node indices and element corner node indices (e.g., pressure nodes in fluid meshes), respectively. The `{node_set}` can be any of the keys mentioned above or one of the following special sets:
* `"all"`: Every node in the mesh.
* `"int"`: Nodes that lie in the interior of the domain, excluding any boundaries.
* `"bnd"`: Nodes that lie on the geometric boundaries of the domain.

```python
# Example: Extracting node indices and nodal coordinates for the bottom boundary
bottom_nodes = mesh.nodes_["bottom"]
bottom_coords = mesh.coords[bottom_nodes, :]

# Example: Extracting the pressure nodes coordinates for the domain boundary
bnd_p_coords = mesh.coords[mesh.list_base_nodes_("bnd"), :]
```

*Note: You can call the* `coords_({node_set})` *and* `base_coords_({node_set})` *methods to directly obtain the coordinates of a specific* `{node_set}`.

---

## 3. Element Connectivities (`elements`)

You can access the element connectivities through the `elements` attribute, which is an array of shape `(n_elements, n_nodes_per_element)`. Each row contains the indices of the nodes that form a particular element. In the case of quadratic elements, the first columns correspond to the corner nodes, which can be accessed by the `base_elements` property.

There exists also an `elements_` dictionary that groups element indices into physical regions, similar to the `nodes_` dictionary. In this case, the keys correspond to material indices defined in the configuration, and the values are lists of element indices that belong to each material.

```python
# Example: Extracting all elements belonging to material index 2
elements_mat2 = mesh.elements_[2]
```

*Note: You can use the* `list_nodes_element_({element_set})` *and* `list_base_nodes_element_({element_set})` *methods to get the node indices corresponding to a specific* `{element_set}`.

---

## 4. Boundary Elements Connectivities (`bnd_elements`)

The attribute `bnd_elements` contains the connectivities arrays corresponding to all the boundary elements. For 1D meshes, these are just the edge nodes, while for 2D meshes these are line element connectivities. In the latter case, the line elements are ordered following a counter-clockwise path around the domain, starting from the bottom-left corner.

The dictionary `bnd_elements_` groups the boundary element indices into physical regions, which are the same as those defined in the `nodes_` dictionary.

```python
# Example: Extracting the boundary element connectivities corresponding to the bottom boundary
bottom_bnd_elements = mesh.bnd_elements[mesh.bnd_elements_["bottom"], :]
```

*Note: You can use the* `list_nodes_bnd_element_({bnd_element_set})` *and* `list_base_nodes_bnd_element_({bnd_element_set})` *methods to get the node indices corresponding to a specific* `{bnd_element_set}`.