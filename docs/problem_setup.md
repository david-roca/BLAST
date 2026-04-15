# Problem Setup

Setting up a stability problem requires a strict four-step pipeline:
1. **Materials (`physics.py`):** Define the physical properties of the fluid and solid domains.
2. **Mesh (`mesh.py`):** Define the physical geometry and discretize it into nodes and elements.
3. **DOFs (`dofs.py`):** Assign Degrees of Freedom (velocities, pressure, displacements) to the mesh nodes.
4. **Boundary Conditions (`bcs.py`):** Apply constraints (walls, periodic boundaries, FSI coupling) to the free DOFs.

This guide walks through setting up both standalone fluid problems and fully coupled FSI problems.

---

## 1. Defining Physical Properties (`physics.py`)

The first step is to define the physical properties of the fluid and solid domains. This is done by instantiating the `FluidProperties` and `SolidProperties` (or `MetamaterialProperties`) dataclasses. Details on how to configure these properties, including the base flow profiles for the fluid and the constitutive laws for the solids, can be found in the [Defining Physics and Materials](physics.md) page.

---

## 2. Generating the Mesh (`mesh.py`)

The meshing module uses configuration dataclasses (`FluidConfig` and `SolidConfig`) to automatically generate 1D or 2D structured rectangular grids. Support for unstructured meshes and 3D geometries is not currently implemented. For more details on the `Mesh` dataclass refer to the [Mesh Data Structure](mesh.md) page.

### Fluid Mesh Generation

The fluid domain is defined by its `height` ($y$-direction) and optional `width` ($x$-direction). If no width is provided, the solver assumes a 1D cross-section. The `FluidConfig` allows you to provide the number of elements in each direction, `nx` and `ny`. By default, the element spacing is set to `"uniform"`. A non-uniform spacing can be defined for the domain discretization in the vertical $y$-direction by setting `spacing` to `"geometric"`. In this case, the `growth_rate` argument controls the elements clustering in different sections:

* If `growth_rate` is a two-element tuple ($a$, $b$) the elements growth rate is assumed constant in the whole domain. Here, $a$ is the actual growth ratio and $b$ determines at which boundary the elements clustering occurs (`b=1` near the bottom boundary, `b=-1` near the top boundary, and `b=0` near both boundaries).

* If `growth_rate` is a three-element tuple ($a$, $b$, $c$), the arguments $a$, $b$ and $c$ are expected to be lists or NumPy arrays with the growth rate, direction (`b=1` growth upwards, `b=-1` growth downwards), and relative position of the section start (fraction of total height), respectively.

*Note: The fluid mesh extends in the following domain $x \in$* `[-width/2, width/2]` *and* $y \in$ `[0, height]`.
```python
from fem.mesh import FluidConfig, generate_fluid_mesh

# 1D Fluid Mesh (e.g., for standard Poiseuille flow temporal stability)
fluid_cfg_1d = FluidConfig(
    height=2.0,             # Domain height
    ny=128,                 # Number of elements
    spacing="geometric",    
    growth_rate=(1.05, 0)   # Clusters nodes near y=0 and y=h
)
mesh_1d = generate_fluid_mesh(fluid_cfg_1d)

# 2D Fluid Mesh with nodes clustering near the walls and centerline
ratio = [1.1, 1.1, 1.1, 1.1]            # Growth ratios of each section
direc = [1, -1, 1, -1]                  # Direction of elements growth
start = [0.0, 0.25, 0.5, 0.75]          # Relative section start with respect to total height
fluid_cfg_2d = FluidConfig(
    height=2.0, ny=64,
    width=5.0,  nx=32,                  # Creates a 5 x 2 rectangular domain with 32 x 64 elements
    spacing="geometric",
    growth_rate=(ratio, direc, start)   # Applies clustering near walls and centerline
)
mesh_2d = generate_fluid_mesh(fluid_cfg_2d)
```

### Solid Mesh Generation

Solid domains are defined similarly to the fluid domain, but as dictionary entries. The key of each entry must contain the words `"bottom"` or `"top"` to indicate the position of the solid domain with respect to the fluid domain. The solid domain can be split into multiple cells in each direction by providing the arguments `n_cell_x`and `n_cell_y`. Each cell can be further split into multiple subdomains, which is specified by defining the arguments `cell_height` and `cell_width` as lists or NumPy arrays. The number of elements in each cell is defined by the arguments `nx` and `ny`, which must also be provided as lists or NumPy arrays if multiple subdomains are defined. The `SolidConfig` dataclass also allows you to assign different materials to each cell subdomain. This is done by providing the argument `cell_materials` as a list or NumPy array forming a 2D grid of material indices, with dimensions matching the number of subdomains in the y and x directions (see Examples). The flag `quadratic` can be set to `True` to generate a mesh with quadratic elements.

```python
from fem.mesh import SolidConfig, generate_solid_mesh

# Example of a solid domain located at the bottom wall of the fluid with 10 cells in the y direction and 3 cells in the x direction, where each cell consists of a square of size 0.7 x 0.7, with a frame of thickness 0.1 (3 x 3 subdomain partition). Material '0' is assigned to the frame subdomains and Material '1' is assigned to the inner subdomain.
solid_cfg = {
    "bottom": SolidConfig(
        cell_height=[0.1, 0.5, 0.1], ny=[3, 5, 3], n_cell_y=10,
        cell_width=[0.1, 0.5, 0.1],  nx=[3, 5, 3], n_cell_x=3,
        cell_materials=[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        x0=-1.05, y0=-7.0,  # Bottom left corner of the solid domain
        quadratic=True,     # Use quadratic elements
    )
}

# Generate the solid mesh for each solid domain defined in the configuration dictionary
mesh_solid = {}
for solid_domain, config in solid_cfg.items():
    mesh_solid[solid_domain] = generate_solid_mesh(config)
```

---

## 3. Assigning DOFs (`dofs.py`)

The `dofs.py` module is responsible for assigning Degrees of Freedom (DOFs) to the nodes of the fluid and solid meshes. This includes defining the velocity and pressure DOFs for the fluid domain, as well as the displacement and internal resonance modal amplitude DOFs (if any) for the solid domain. This assignment is automatically managed by the `FluidDofHandler` and `SolidDofHandler` classes, which are instantiated with the corresponding mesh. In coupled FSI problems, the `CoupledDofHandler` class is used to manage the DOFs of all domains together. For more details on the DOF handler classes refer to the [Degrees of Freedom Management](dofs.md) page.

```python
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler

# Assign DOFs for the fluid mesh
fluid_dofs = FluidDofHandler(mesh=mesh_2d)

# Assign DOFs for the solid meshes
solid_dofs = {}
for solid_domain, mesh in mesh_solid.items():
    solid_dofs[solid_domain] = SolidDofHandler(mesh=mesh, materials=materials) # It requires the materials dictionary defined

# Assign DOFs for the coupled FSI problem
coupled_dofs = CoupledDofHandler(fluid_dofs=fluid_dofs, solid_dofs=solid_dofs)
```

---

## 4. Applying Boundary Conditions (`bcs.py`)

The `bcs.py` module is responsible for implementing the boundary conditions through the construction of Boolean projection matrices through the classes `FluidBoundaryConditions` and `SolidBoundaryConditions`, and `CoupledBoundaryConditions`. However, the definition of the boundary conditions is set up in the `FluidConfig` and `SolidConfig` dataclasses through the `boundary` argument.

* **Solid Bounadry Conditions:** The `boundary` argument of the `SolidConfig` dataclass is defined as a dictionary that allows you to assign different boundary conditions to each boundary of the solid domain: `"bottom"`, `"top"` and `"left"`, and `"right"` (for 2D domains). The supported boundary conditions are:
    * `"fluid"`: This denotes the FSI boundary. Either the `"bottom"` or `"top"` boundary must have this condition.
    * `"fixed"`, `"fixed_x"`, `"fixed_y"`: This prescribes the displacement (or the corresponding displacement component) of the nodes on the boundary to zero.
    * `"periodic"`: The DOFs of the current boundary are constrained to be equal to the DOFs of the opposite boundary. This can only be applied to the `"left"` and `"right"` boundaries of the solid domain.
    * `"spring_x"`, `"spring_y"`: This applies a linear spring boundary condition in the x or y direction, respectively. The spring stiffness can be optionally provided adding a `"k_spring"` key to the `boundary` dictionary with the corresponding stiffness value given as a dictionary with values for each boundary (e.g., `{"bottom": "spring_y", "k_spring": {"bottom": 1000.0}`). The default spring stiffness is set to $10^6$ if not defined.

*Note: It is possible to apply multiple boundary conditions to the same boundary. For example, a spring boundary condition can be applied to a boundary with a fixed displacement. In this case, the types of boundary conditions must be specified as a list of strings. For example, `boundary={"bottom": ["fixed_x", "spring_y"], "k_spring": {"bottom": 1000.0}}` applies both a fixed and a spring boundary condition to the bottom boundary.*

* **Fluid Boundary Conditions:** The `boundary` argument of the `FluidConfig` dataclass is defined as a dictionary that allows you to assign different boundary conditions to the `"top"` and `"bottom"` boundaries (periodic boundary conditions are always applied to the `"left"` and `"right"` boundaries). The supported boundary conditions are:
    * `"fluid"`: This assigns a fluid to the boundary.
    * `"wall"`: This assigns a rigid wall to the boundary.
    * `FluidSolidInterface` object: To assign a fluid-solid interface condition to the boundary a `FluidSolidInterface` object must be instantiated. To ensure the compatibility between the fluid and solid meshes, we recommend creating this object from the `get_fluid_solid_interface` method of the `SolidConfig` dataclass. The code knows to which solid domain the interface condition applies by matching the name of the boundary with the name of the solid domain (which must include the `"bottom"` or `"top"` keywords).  

*Note: For the purposes of stability analysis,* `"fluid"` *and* `"wall"` *boundary conditions are equivalent, in the sense that they both imply that the perturbation velocity DOFs are set to zero.*

---

## 5. Building the System Matrices (`elements.py` and `assembly.py`)

To build the system matrices, first a you must choose an element type for the fluid and solid domains. This is done by instantiating the corresponding element class. For the fluid domain, the supported element types are `ElementL3` (quadratic element for 1D meshes) and `ElementQ9` (bi-quadratic element for 2D meshes). For the solid domain, the same elements can be used if the `quadratic` flag of the `SolidConfig` dataclass is set to `True`. Otherwise, you must choose `ElementL2` or `ElementQ4` for 1D or 2D meshes, respectively. To instantiate the element classes, you must provide the number of Gauss points for the numerical integration (we recommend using 3 Gauss points for 1D elements and 9 Gauss points for 3D elements). The system matrices are built by calling the `assemble` method of the `FluidMatrices` or `SolidMatrices` class.

---

## 6. Solving the Eigenvalue Problem (`solvers.py`)

The `StabilitySolver` class is responsible for initializing the solver for the stability analysis. The `solve_temporal` and `solve_spatial` methods of this class can be called to solve the temporal and spatial stability problems, respectively. Both methods require the fluid and solid matrices as input, along with a boundary conditions object. 

* **Temporal analysis:** For the temporal analysis, you must provide as input the wavenumber as the `input_k` argument, and optionally set the target frequency as the `target_w` argument. The method returns a NumPy array with the complex frequencies, a 2D NumPy matrix with the system DOFs for each mode (each column corresponds to a mode), and another 2D NumPy matrix with the force vectors (which contains the reaction forces at the prescribed boundaries) associated with each mode.
* **Spatial analysis:** For the spatial analysis, you must provide as input the frequency as the `input_w` argument, and optionally set the target wavenumber as the `target_k` argument. The method returns a NumPy array with the complex wavenumbers, a 2D NumPy matrix with the system DOFs for each mode (each column corresponds to a mode), and another 2D NumPy matrix with the force vectors (which contains the reaction forces at the prescribed boundaries) associated with each mode.

*Note: In both cases, additional optional inputs can be provided to set the number of eigenvalues to compute (*`n_modes`*) or to block shear components in the solid domain (setting *`block_shear`* flag to `True` *). The latter is typically used in 1D problems to only consider longitudinal wave propagation in the $y$-direction.*


---

## Examples:

### Example 1: 1D Channel Flow Temporal Stability Problem
```python
from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.bcs import FluidBoundaryConditions
from fem.elements import ElementL3
from fem.assembly import FluidMatrices
from fem.solvers import StabilitySolver

# Define the fluid properties
fluid = FluidProperties(Re=10000, base_flow="poiseuille") # It is assumed that V_ref = Re

# Set up the fluid domain and boundary conditions
fluid_cfg = FluidConfig(
    height=2.0, 
    ny=128, 
    spacing="geometric", 
    growth_rate=(1.05, 0),
    boundary={
        "bottom": "wall",
        "top":    "wall"
    }
)

# Create the mesh
mesh = generate_fluid_mesh(fluid_cfg)

# Assign DOFs
dofs = FluidDofHandler(mesh=mesh)

# Apply boundary conditions
bcs = FluidBoundaryConditions(dofs=dofs)

# Build the system matrices
mat = FluidMatrices(element=ElementL3(n_gauss=3), dofs=dofs, properties=fluid).assemble()

# Solve the temporal stability problem for a given wavenumber
k_input = 1.0
w, modes, forces = StabilitySolver(dofs, fluid).solve_temporal(k_input, bcs, mat, 
    target_w=0.25 * fluid.V_ref / fluid.L_ref,      # Target frequency (with proper dimensions)
    n_modes=10                                      # Look for 10 modes closest to target frequency
)
print(w * fluid.L_ref / fluid.V_ref) # Print non-dimensional complex frequencies
```

### Example 2: 1D Coupled FSI Problem with a Metamaterial Wall
```python
import numpy as np
from fem.physics import FluidProperties, MetamaterialProperties
from fem.mesh import FluidConfig, SolidConfig, generate_fluid_mesh, generate_solid_mesh
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler
from fem.bcs import FluidBoundaryConditions, SolidBoundaryConditions, FSIBoundaryConditions
from fem.elements import ElementL2, ElementL3
from fem.assembly import FluidMatrices, SolidMatrices
from fem.solvers import StabilitySolver

# Fluid properties
delta = 1.0e-2
properties = FluidProperties(
    Re=10000, 
    L_ref=delta, 
    rho=1.2, 
    mu=1.8e-5, 
    base_flow="blasius"
)

# Metamaterial configuration
materials = {
    0: MetamaterialProperties(
        rho=1200, 
        C=np.array([[70e9]]),
        loss_factor=0.001, 
        res_rho=np.array([500.0, 200.0]), 
        res_omega=np.array([1500.0, 3000.0]),
        D_tensor=np.array([[100.0, 50.0]]))
}

# Solid domain
solid = {
    "bottom": SolidConfig(
        y0=-10 * 0.5 * delta, 
        cell_height=0.5 * delta, 
        ny=8, 
        n_cell_y=10, 
        cell_materials=[[0]],
        boundaries={
            "top":       "fluid",
            "bottom":    ["fixed_x", "spring_y"],
            "k_spring":  {"bottom": 1e5} # The metamaterial is attached to the bottom wall through a spring with stiffness 1e5 N/m
        }
    )
}

# Fluid domain
fluid = FluidConfig(
    height=10.0 * delta,  
    ny=96, 
    spacing="geometric", 
    growth_rate=([1.05, 1.0], [1, 1], [0.0, 0.1]), # In [0, delta] nodes will be clustered near the wall, while in [delta, 10*delta] nodes will be uniformly distributed
    boundaries={
        "top":          "fluid",
        "bottom":  solid["bottom"].get_fluid_solid_interface() # The bottom boundary is the fluid-solid interface
    }
)

# Generate meshes
smesh = {}
for solid_domain, config in sconfig.items():
    smesh[solid_domain] = generate_solid_mesh(config)
fmesh = generate_fluid_mesh(fluid)

# DOFs handlers
sdofs = {}
for solid_domain, mesh in smesh.items():
    sdofs[solid_domain] = SolidDofHandler(mesh=mesh, materials=materials)
fdofs = FluidDofHandler(mesh=fmesh)
cdofs = CoupledDofHandler(fluid_dofs=fdofs, solid_dofs=sdofs)

# Compute boundary conditions
sbcs = {}
for solid_domain, config in sconfig.items():
    sbcs[solid_domain] = SolidBoundaryConditions(dofs=sdofs[solid_domain], config=config.boundaries)
fbcs = FluidBoundaryConditions(dofs=fdofs)
cbcs = FSIBoundaryConditions(dofs=cdofs, solid_bcs=sbcs, fluid_bcs=fbcs)

# Compute matrices
smat = {}
for solid_domain, dofs in sdofs.items():
    smat[solid_domain] = SolidMatrices(element=ElementL3(n_gauss=3), dofs=dofs, materials=materials).assemble()
fmat = FluidMatrices(element=ElementL3(n_gauss=3), dofs=fdofs, properties=properties).assemble()

# Solve spatial stability of thecoupled FSI system
w_input = 0.25 * properties.V_ref / properties.L_ref
k, modes, forces = StabilitySolver(cdofs, properties).solve_spatial(w_input, cbcs, fmat, solid_matrices=smat, target_k=(1.0/properties.L_ref), block_shear=True)
print(k * properties.L_ref)
```
### Example 3: 2D Coupled Channel FSI Problem with Bottom and Top Phononic Subsurfaces
```python
import numpy as np
from fem.physics import FluidProperties, SolidProperties
from fem.mesh import FluidConfig, SolidConfig, generate_fluid_mesh, generate_solid_mesh
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler
from fem.bcs import FluidBoundaryConditions, SolidBoundaryConditions, FSIBoundaryConditions
from fem.elements import ElementL2, ElementL3
from fem.assembly import FluidMatrices, SolidMatrices
from fem.solvers import StabilitySolver

# Fluid properties
delta = 4.2e-4
lmbd = 2.0 * np.pi * delta
properties = FluidProperties(
    Re=7500, 
    L_ref=delta, 
    rho=1000, 
    mu=0.001, 
    base_flow="poiseuille"
)

# Materials
materials = {
    0: SolidProperties.from_isotropic(rho=2700, E=68.8e9, nu=0.33, damping_coeff=6.0e-9, dim=2),
    1: SolidProperties.from_isotropic(rho=1040, E=2.4e9, nu=0.42, damping_coeff=6.0e-8, dim=2),
}

# Solid domain
h_cell = [4.0 * delta, 2.0 * delta, 4.0 * delta]
w_cell = [0.25 * lmbd]
solid = {
    "bottom": SolidConfig(
        y0=-10.0 * delta, 
        x0=-0.5 * w_cell[0],
        cell_height=h_cell,
        cell_width=w_cell, 
        ny=[4, 2, 4],
        nx=[4],
        n_cell_y=10,
        n_cell_x=1, 
        cell_materials=[1, 0, 1],
        boundaries={"top": "fluid", "bottom": "fixed", "left": "fixed_x", "right": "fixed_x"}
    ),
    "top": SolidConfig(
        y0=2.0 * delta, 
        x0=-0.5 * w_cell[0],
        cell_height=h_cell,
        cell_width=w_cell, 
        ny=[4, 2, 4],
        nx=[4],
        n_cell_y=10,
        n_cell_x=1, 
        cell_materials=[1, 0, 1],
        boundaries={"bottom": "fluid", "top": "fixed", "left": "fixed_x", "right": "fixed_x"}
    )
}

# Fluid domain
fluid = FluidConfig(
    height=2.0 * delta, 
    width=lmbd, 
    ny=64, # nx will be automatically set to accommodate the solid domain interface
    spacing="geometric", 
    growth_rate=(1.05, 0),
    boundaries={
        "bottom":  solid["bottom"].get_fluid_solid_interface() 
        "top":     solid["top"].get_fluid_solid_interface(),
    }
)

# Generate meshes
smesh = {}
for solid_domain, config in sconfig.items():
    smesh[solid_domain] = generate_solid_mesh(config)
fmesh = generate_fluid_mesh(fluid)

# DOFs handlers
sdofs = {}
for solid_domain, mesh in smesh.items():
    sdofs[solid_domain] = SolidDofHandler(mesh=mesh, materials=materials)
fdofs = FluidDofHandler(mesh=fmesh)
cdofs = CoupledDofHandler(fluid_dofs=fdofs, solid_dofs=sdofs)

# Compute boundary conditions
sbcs = {}
for solid_domain, config in sconfig.items():
    sbcs[solid_domain] = SolidBoundaryConditions(dofs=sdofs[solid_domain], config=config.boundaries)
fbcs = FluidBoundaryConditions(dofs=fdofs)
cbcs = FSIBoundaryConditions(dofs=cdofs, solid_bcs=sbcs, fluid_bcs=fbcs)

# Compute matrices
smat = {}
for solid_domain, dofs in sdofs.items():
    smat[solid_domain] = SolidMatrices(element=ElementL3(n_gauss=3), dofs=dofs, materials=materials).assemble()
fmat = FluidMatrices(element=ElementL3(n_gauss=3), dofs=fdofs, properties=properties).assemble()

# Solve spatial stability of thecoupled FSI system
w_input = 0.25 * properties.V_ref / properties.L_ref
k, modes, forces = StabilitySolver(cdofs, properties).solve_spatial(w_input, cbcs, fmat, solid_matrices=smat, target_k=(1.0/properties.L_ref), block_shear=True)
print(k * properties.L_ref)
```
