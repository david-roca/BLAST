# Defining Physics and Materials (`physics.py`)

The `physics.py` module is responsible for defining the physical properties of the fluid and solid domains, including constitutive laws, base flow profiles, structural damping, and frequency-dependent metamaterial properties. 

This page explains how to instantiate and configure `FluidProperties`, `SolidProperties`, and `MetamaterialProperties` for your stability analysis.

---

## 1. Fluid Properties (`FluidProperties`)

The `FluidProperties` dataclass handles the fluid density, viscosity, scaling parameters, and the base flow velocity profile. 

### Reynolds number
To ensure non-dimensional consistency, the class automatically calculates the Reynolds number (`Re`) if you provide the reference velocity (`V_ref`), or vice versa. You **must** provide exactly one of these two parameters. Optionally, you can provide a reference length (`L_ref`), the fluid density (`rho`) and/or the fluid viscosity (`mu`). If not defined, a default value of 1.0 is considered.

```python
from fem.physics import FluidProperties

# Option A: Specify the Physical Properties (Re is calculated automatically)
fluid = FluidProperties(rho=1000, mu=0.001, L_ref=0.1, V_ref=15.0)

# Option B: Specify the Reynolds Number (V_ref is calculated automatically assuming L_ref=1.0, rho=1.0 and mu=1.0)
fluid = FluidProperties(Re=10000)
```

### Base Flow Profiles
The stability equations require a base flow velocity profile (V) and its derivative (dV/dy). The solver supports 6 different ways to define this using the `base_flow` argument:
1. `"poiseuille"` **(Default):** A parabolic channel flow where `V_ref` is the maximum centerline velocity and `L_ref` is half the channel's height.
2. `"couette"`**:** A linear shear flow where `V_ref` is the top wall velocity and `L_ref` is the domain's height.
3. `"uniform"`**:** A constant plug flow with uniform flow velocity `V_ref` in the whole domain. 
4. `"blasius"`**:** A boundary layer profile automatically interpolated from a built-in similarity solution (`blasius.npy`). The profile is scaled so that 99% of `V_ref` is reached at y = `L_ref`.
5. `"custom"`**:** If your flow has an analytical solution not listed above, you can pass your own Python functions:
```python
def my_velocity(y):
    return 100.0 * np.sin(np.pi * y)

def my_derivative(y):
    return 100.0 * np.pi * np.cos(np.pi * y)

fluid_custom = FluidProperties(
    Re=100, 
    base_flow="custom", 
    custom_V=my_velocity, 
    custom_dV_dy=my_derivative
)
```
6. `"data"`**:** If you have raw data points from a CFD simulation or experiment, you can directly provide such data and the solver will automatically build a `CubicSpline` to interpolate the velocity and compute its exact derivative:
```python
y_data = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
v_data = np.array([0.0, 50.0, 100.0, 80.0, 0.0])

fluid_data = FluiProperties(
    Re=100,
    base_flow="data",
    custom_data=(y_data, v_data)
)
```

## 2. Solid properties (`SolidProperties`)

The `SolidProperties` class defines structural density ($\rho$), the constitutive stiffness tensor ($\mathbf{C}$), and optional damping ($\eta$, $\beta$):
$$
\dot{\boldsymbol{p}} = \rho \ddot{\boldsymbol{u}} \\
\boldsymbol{\sigma} = (1 + \text{i}\eta)\mathbf{C} : \boldsymbol{\varepsilon} + \beta\mathbf{C} :\dot{\boldsymbol{\varepsilon}}
$$
*Note: The constitutive tensor is given in Voigt notation as a 2D matrix.*

### Creating an Isotropic Material (Recommended)
You rarely need to build the constitutive tensor by hand. Instead, use the `from_isotropic` helper method to automatically generate the correct tensor for 1D, 2D (plate strain/stress), or 3D gemoetries using Young's Modulus ($E$) and Poisson's Ratio ($\nu$):
```python
aluminum = SolidProperties.from_isotropic(rho=2700.0, E=69.9, nu=0.33, dim=2, plane_stress=False)
```

### Applying Structural Damping
You can apply damping in one of two ways (you cannot use both simultaneously):
* `loss_factor`**:** Applies a constant, frequency-independent structural damping ($\eta$).
* `damping_coeff`**:** Applies a frequency-dependent viscous damping ($\beta$).
```python
# Adding a 2% constant loss factor
steel_damped = SolidProperties.from_isotropic(rho=7800.0, E=200e9, nu=0.3, dim=1, loss_factor=0.02)
```

## 3. Metamaterial properties (`MetamaterialProperties`)

For advanced vibroacoustic or FSI problems involving internal resonators and/or Willis coupling, use `MetamaterialProperties`, which inherits all features of `SolidProperties` but adds internal variables to account for (homogenized) local resonance features.

This class also computes frequency-dependent effective properties by internally inverting the dynamic impedance matrix of the resonator arrays.

### Defining a Metamaterial

To define a metamaterial, you must supply the homogenized solid properties along with the resonator masses (`res_rho`), natural frequencies (`res_omega`), and coupling tensors (`D_tensor`, `S_tensor`, `T_tensor`).
$$
\dot{\boldsymbol{p}} = \rho \ddot{\boldsymbol{u}} + \mathbf{D}_i \ddot{q}_i \\
\boldsymbol{\sigma} = (1 + \text{i}\eta)\mathbf{C} : \boldsymbol{\varepsilon} + \beta\mathbf{C} :\dot{\boldsymbol{\varepsilon}} + \mathbf{S}_i \ddot{q}_i \\
\mathbf{T}_{ij} \ddddot{q_j} + \rho_{\text{res},i} \ddot{q}_i + \rho_{\text{res},i}\omega_{\text{res},i}^2 q_i + \mathbf{D}_i^\text{T} \cdot \ddot{\boldsymbol{u}} + \mathbf{S}_i^\text{T} : \ddot{\boldsymbol{\varepsilon}} = 0
$$
```python
from fem.physics import MetamaterialProperties

# Define the effective elastic tensor (e.g., 1D rod)
C_eff = np.array([[70e9]])

# Define resonator arrays
res_rho = np.array([500.0, 200.0])      # Mass densities (kg/m^3)  
res_omega = np.array([1500.0, 3000.0])  # Natural frequencies (rad/s)

# Define the translational coupling tensor (D_tensor). Size: (n_dim, n_resonators)
D_tensor = np.array([[100.0, 50.0]])    # kg/m^3

# Instantiate the metamaterial
meta = MetamaterialProperties(rho=1200.0, C=C_eff, loss_factor=0.001, res_rho=res_rho, res_omega=res_omega, D_tensor=D_tensor)
```
*Note: If* `S_tensor` *or* `T_tensor` *are not provided, they default to matrices of zeros, assuming no strain/micro-inertia coupling.*

### Obtaining dynamic properties

Once the metamaterial properties are defined, it is possible to get the dynamic effective tensors for a given frequency:
$$
\left\{ \begin{matrix} \boldsymbol{p} \\ \boldsymbol{\sigma} \end{matrix} \right\} = \left[ \begin{matrix} \rho_\text{eff} (\omega) & \mathbf{D}_\text{eff} (\omega) \\ \mathbf{S}_\text{eff} (\omega) & \mathbf{C}_\text{eff} (\omega) \end{matrix} \right] \left\{ \begin{matrix} \dot{\boldsymbol{u}} \\ \boldsymbol{\varepsilon} \end{matrix} \right\}
$$

```python
# Define the frequency
omega = 2000.0  # rad/s

# Get dynamic properties of an instantiated MetamaterialProperties object 'meta' at given frequency
rho_eff = meta.get_rho_eff(omega)
C_eff = meta.get_C_eff(omega)
D_eff = meta.get_D_eff(omega)
S_eff = meta.get_S_eff(omega)
```

## 4. Plate/membrane properties (`PlateProperties`)

For thin structures like spring-backed plates and membranes, use `PlateProperties`. The DOF handler will also assign DOFs accordingly (e.g., in a 2D case, the x-displacement is replaced by the plate section rotation). The governing equations are:
$$
m \ddot{u} +  \beta_\text{k}K \dot{u} + (1 + \text{j}\eta_\text{k})Ku + \partial_x (\beta_\text{t} T \partial_x \dot{u}) + \partial_x[(1+\text{j}\eta_\text{t})T \partial_xu] - \partial_x^2(\beta_\text{b}B \partial_x^2\dot{u}) - \partial_x^2[(1 + \text{j}\eta_\text{b})B \partial_x^2 u]  = f
$$
where $m$ is the mass per unit area, $K$ is the distributed spring stiffness, $T$ is the in-plane tension, and $B$ is the bending stiffness. The damping coefficients $\beta_\text{k}$, $\beta_\text{t}$, and $\beta_\text{b}$ apply viscous damping to the corresponding terms, while the loss factors $\eta_\text{k}$, $\eta_\text{t}$, and $\eta_\text{b}$ apply structural damping.

The mass and bending stiffness can be calculated from the plate thickness and the material properties using the `from_material` helper method:

```python
from fem.physics import PlateProperties

# Define the properties for a damped 2D aluminum plate of thickness 0.01 m
Al_plate = PlateProperties.from_material(rho=2700.0, E=70e9, nu=0.3, thickness=0.01, loss_factor_b=0.001)

# Define the properties for a spring-backed plate with mass per unit area of 5 kg/m^2 and spring stiffness of 1000 N/m^3
spring_plate = PlateProperties(m=5.0, K=1000.0)
```
