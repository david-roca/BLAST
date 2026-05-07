import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
from matplotlib.collections import PolyCollection
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler
from fem.physics import SolidProperties, FluidProperties

class EnergyBalance():

    def __init__(self, eigvecs: np.ndarray, eigvals: np.ndarray, forces: np.ndarray, mode_idx: int, waveinput: float, dofs: FluidDofHandler | CoupledDofHandler, fprop: FluidProperties, y_coords_fluid: np.ndarray, y_coords_solid: np.ndarray = None, spatial: bool = True):
        # Core variables
        self.fprop = fprop
        self.dofs = dofs
        self.yf = y_coords_fluid
        self.mode = eigvecs[:, mode_idx]
        self.force = forces[:, mode_idx]
        if spatial:
            self.omega = waveinput
            self.kappa = eigvals[mode_idx]
        else:
            self.kappa = waveinput
            self.omega = eigvals[mode_idx]
        # Get base flow velocity gradients 
        self.Ubar , self.dUbar_dy = self.fprop.get_base_flow(self.yf)

        plt.figure()
        plt.plot(self.yf,self.dUbar_dy)
        plt.show()

        
        self._extract_phi()
        self._get_beta(0,0)
        self._get_velocity_vector()
        self._normalization()

    def _extract_phi(self):
        '''Creates '''
        # Check is it is a coupled system
        is_coupled = isinstance(self.dofs, CoupledDofHandler) 
        # Extract the single complex eigenvector for the chosen mode
        # Assuming dofs.v_dofs is shape (N_fluid_nodes, 2) for u and v velocities
        vx_idx = self.dofs.v_dofs[:, 0]
        vy_idx = self.dofs.v_dofs[:, 1]
        p_idx  = self.dofs.p_dofs.flatten()
        if is_coupled:
            u_idx = self.dofs.u_dofs.flatten()
        # Extract the actual complex mode shapes arrays
        self.phi_vx = self.mode[vx_idx]
        self.phi_vy = self.mode[vy_idx]
        self.phi_p  = self.mode[p_idx[p_idx != -1]]
        if is_coupled:
            self.phi_u  = self.mode[u_idx]
        # Forces
        self.fx = self.force[vx_idx]
        self.fy = self.force[vy_idx]
        if is_coupled:
            self.fs = self.force[u_idx]

    def _get_beta(self,time,spacex):
        '''Compute beta paramteters that indicate the increase/decrease of energy terms for specific
            time instant or space position'''
        wi=np.imag(self.omega); wr=np.real(self.omega); dt=np.pi/wr
        ki=np.imag(self.kappa); kr=np.real(self.kappa); dx=np.pi/kr
        argw=2*wi*dt
        argk=2*ki*dx 
        # Mathematical solution of exponential limit 
        limitw=1.0;limitk=1.0
        expt=np.where(np.abs(argw)<1e-20,limitw,(np.exp(argw)-1)/argw)
        expx=np.where(np.abs(argk)<1e-20,limitk,(np.exp(-argk)-1)/(-argk))
        # get coefficients        
        self.betat=expt*dt*np.exp(2*wi*time)
        self.betax=expx*dx*np.exp(-2*ki*spacex)

    def _get_velocity_vector(self):
        '''Get every term associated with the flow perturbation velocities'''
        self.Vvec0=np.array([self.phi_vx[0],self.phi_vy[0]])
        self.Vvec=np.array([self.phi_vx,self.phi_vy])
        #self.Vyvec=np.array([self.Uy,self.Vy])        
        #self.Dvec=np.array([1j*self.kappa*self.U,self.Vy,1j*self.kappa*self.V+self.Uy])

    def _normalization(self):
        '''Get a normalized energy terms using net energy value'''
        intvalue=scipy.integrate.simpson(y=self.fprop.rho*np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.Vvec),x=self.yf)
        self.norm=np.abs(intvalue)

    def compute_net_power(self):
        intvalue=scipy.integrate.simpson(y=self.fprop.rho*np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.Vvec),x=self.yf)
        K_net=self.betat*self.betax*(-1j*self.omega)*intvalue
        self.K_net=np.real(K_net+np.conjugate(K_net))/self.norm

    def compute_transfer_1(self):
        intvalue=scipy.integrate.simpson(y=(self.fprop.rho*self.Uyb*np.conjugate(self.phi_vx)*self.phi_vy),x=self.yf)
        K_trans=-self.betat*self.betax*intvalue
        self.K1=np.real(K_trans+np.conjugate(K_trans))/self.norm


    

        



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
    is_coupled = isinstance(dofs, CoupledDofHandler) 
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
    axs[2].plot(np.abs(phi_p),  y_coords_fluid[::2], **amp_style)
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