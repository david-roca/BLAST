import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

from fem.physics import FluidProperties
from fem.mesh import FluidConfig, generate_fluid_mesh
from fem.dofs import FluidDofHandler
from fem.elements import ElementL3
from fem.assembly import FluidMatrices
from fem.bcs import FluidBoundaryConditions
from fem.solver import CompliantSolver

k_sp_c_lst=[]
k_sp_lst=[]

Relst = np.linspace(4000,1.5e4,50)
klst = np.linspace(0.6,1.0,50)
contour_stability = np.zeros((len(klst), len(Relst)),dtype=complex)

for i in range(len(klst)):
    for j in range(len(Relst)):
        # Fluid data
        height = 2.0 
        fprop = FluidProperties(
            Re=Relst[j], 
            L_ref=0.5 * height, 
            V_ref=1.0,
            rho=1, 
            mu=1/Relst[j], 
            base_flow="poiseuille" # Set to "blasius" for Blasius boundary layer, "poiseuille" for channel flow
        )
        # Get Fluid mesh configuration
        fconfig = FluidConfig(
            height = height,
            ny = 300,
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
        felem = ElementL3(n_gauss=5)

        # Compute fluid matrices
        fmat = FluidMatrices(element=felem, dofs=fdofs, properties=fprop).assemble()

        # Boundary conditions
        fbcs = FluidBoundaryConditions(dofs=fdofs, fixed_p_node=False)
        K = 1e7
        compliant_properties = {'K':K, 'm': 2, 'B': 4*K}

        fco = CompliantSolver(fdofs, fprop,compliant_props=compliant_properties)
        k_input = klst[i] / fprop.L_ref
        
        w_tp, vec_tp, f_tp = fco.solve_compliant_temporal(k_input, fbcs, fmat, target_w=(0.2 * fprop.V_ref / fprop.L_ref))
        
        # Check the correct selection of unstable eigenvalue
        if i > 0 and j > 0:
            neighbors = []
            if i > 0:
                neighbors.append(contour_stability[i-1, j])  # Left neighbor
            if j > 0:
                neighbors.append(contour_stability[i, j-1])  # Down neighbor
            if i > 0 and j > 0:
                neighbors.append(contour_stability[i-1, j-1]) # Diagonal neighbor
            target_guess = np.mean(neighbors)
            print(target_guess)
            # Find the computed eigenvalue closest to our spatial prediction
            distances = np.abs(w_tp - target_guess)
            x = np.argmin(distances)
        else:
            # First iteration (i=0, j=0): Fall back to your original selection method 
            x = 0

        print(f"Most unstable spatial mode: w = {w_tp[x] * fprop.L_ref / fprop.V_ref:.6f}")
        contour_stability[i, j] = (np.real(w_tp[x]) + 1j*np.imag(w_tp[x])) * fprop.L_ref/fprop.V_ref 


import pandas as pd
m1 = pd.read_csv("/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k6e7carpenter.csv", header=None) 
m2 = pd.read_csv("/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k2e7carpenter.csv", header=None) 
m3 = pd.read_csv("/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k1e7carpenter.csv", header=None) 

# Old Code
files = ["/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k_imag_membranek6e7.txt", 
         "/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k_imag_membranek2e7.txt",
         "/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k_imag_membranek1e7.txt",
         "/home/benja/Documents/03_OrrSommerfeld_1D_old/00_OrrSommerfeld_1D/Orr-Sommerfeld/Results/1D/Channel_Flow/Coupled/Membrane/k_imag_membranek6e7_d1000.txt"]

membrane1 = np.loadtxt(files[0],skiprows=1)
membrane2 = np.loadtxt(files[1],skiprows=1)
membrane3 = np.loadtxt(files[2],skiprows=1)

Re_min, Re_max = 4000, 15000
k_min, k_max = 0.2, 1.2  
k_min_3, k_max_3 = 4000, 10000 

Re_list = np.linspace(Re_min, Re_max, membrane1.shape[1]) 
k_list = np.linspace(k_min, k_max, membrane1.shape[0]) 
Re_list2 = np.linspace(k_min_3, k_max_3, membrane1.shape[1]) 

# Crear la malla
Re_mesh, k_mesh = np.meshgrid(Re_list, k_list)
Re_mesh2, k_mesh2 = np.meshgrid(Re_list2, k_list)
membrane1 = np.rot90(membrane1, k=2)
membrane2 = np.rot90(membrane2, k=2)
membrane3 = np.rot90(membrane3, k=2)


plt.figure(figsize=(9, 6))
plt.plot(m1[0], m1[1], color='black', marker="x", markerfacecolor="none", linestyle="", label=r"$M_1$ (Davies et al.1997)")
plt.plot(m2[0], m2[1], color='blue', marker="o", markerfacecolor="none", linestyle="", label=r"$M_2$ (Davies et al.1997)")
plt.plot(m3[0], m3[1], color='red', marker="v", markerfacecolor="none", linestyle="", label=r"$M_3$ (Davies et al.1997)")

plt.contour(Re_mesh, k_mesh, membrane1.T, levels=[0], colors='black', linewidths=1.5, label=r"$M_1$ Old Code")
plt.contour(Re_mesh, k_mesh, membrane2.T, levels=[0], colors='blue', linewidths=1.5, label=r"$M_2$ Old Code")
plt.contour(Re_mesh2, k_mesh2, membrane3.T, levels=[0], colors='red', linewidths=1.5, label=r"$M_3$ Old Code")

X,Y = np.meshgrid(Relst, klst)
zero_line = plt.contour(X, Y, np.imag(contour_stability),levels=[0.0],colors='green',linewidths=2.5)
plt.xlabel('Reynolds Number (Re)', fontsize=12)
plt.ylabel('Frequency ($\omega_{lst}$)', fontsize=12)
plt.title('Stability Analysis', fontsize=14)
plt.legend()
plt.tight_layout()
plt.show()
