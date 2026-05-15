import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
from fem.dofs import FluidDofHandler, CoupledDofHandler
from fem.physics import FluidProperties
from fem.elements import ElementL3
from scipy.interpolate import Akima1DInterpolator

class EnergyBalance():

    def __init__(self, eigvecs: np.ndarray, eigvals: np.ndarray, forces: np.ndarray, mode_idx: int, waveinput: float, dofs: FluidDofHandler | CoupledDofHandler, fprop: FluidProperties, y_coords_fluid: np.ndarray, y_coords_solid: np.ndarray = None, spatial: bool = True):
        # Core variables
        self.fprop = fprop
        self.dofs = dofs
        self.yf = y_coords_fluid*fprop.L_ref
        self.mode = eigvecs[:, mode_idx] 
        self.force = forces[:, mode_idx] * -1 # Force of the fluid over the solid
        if spatial:
            self.omega = waveinput 
            self.kappa = eigvals[mode_idx] 
        else:
            self.kappa = waveinput
            self.omega = eigvals[mode_idx]
        # Get base flow velocity gradients 
        self.Ubar , self.dUbar_dy = self.fprop.get_base_flow(self.yf)
        self._extract_phi()
        self._get_beta(0,0)
        self._get_velocity_vector()
        self._normalization()

    def _extract_phi(self):
        '''Creates velocity, pressure and force function from solver outputs'''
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
        '''Compute beta paramteters that indicate the increase/decrease of energy terms for specific time instant or space position'''
        wi = np.imag(self.omega); wr = np.real(self.omega); dt = np.pi/wr
        ki = np.imag(self.kappa); kr = np.real(self.kappa); dx = np.pi/kr
        argw = 2*wi*dt
        argk = 2*ki*dx 
        # Mathematical solution of exponential limit 
        limitw = 1.0;limitk = 1.0
        expt = np.where(np.abs(argw)<1e-20,limitw,(np.exp(argw)-1)/argw)
        expx = np.where(np.abs(argk)<1e-20,limitk,(np.exp(-argk)-1)/(-argk))
        # get coefficients        
        self.betat = expt*dt*np.exp(2*wi*time)
        self.betax = expx*dx*np.exp(-2*ki*spacex)

    def _get_derivatives(self):
        '''Get derivative using fluid finite elements elements (Quadratic)'''
        felem = ElementL3(n_gauss=5)
        dN_dxi=felem.dNq_dn
        phi_dvx_dy=[]
        phi_dvy_dy=[]
        for i in range(0, len(self.phi_vy) - 2, 2): 
            L = self.yf[i+2] - self.yf[i] # Element size 
            J = L/2 # Jacobian 
            # Define derivates at element level
            dvy = (J**-1)*(dN_dxi[2, 0, 0]*self.phi_vy[i] + 
                           dN_dxi[2, 0, 2]*self.phi_vy[i+1] + 
                           dN_dxi[2, 0, 1]*self.phi_vy[i+2])
            
            dvx = (J**-1)*(dN_dxi[2, 0, 0]*self.phi_vx[i] +    # (xi-0.5)*vx
                           dN_dxi[2, 0, 2]*self.phi_vx[i+1] +  # (-2xi)*vx
                           dN_dxi[2, 0, 1]*self.phi_vx[i+2])   # (xi+0.5)*vx
            phi_dvx_dy.append(dvx)
            phi_dvy_dy.append(dvy)
        # Derivate values are defined at the center of element, to extrapolate the information to nodal values a akima spline is applied
        spline_x = Akima1DInterpolator(self.yf[1:-1:2], phi_dvx_dy)
        spline_y = Akima1DInterpolator(self.yf[1:-1:2], phi_dvy_dy)
        # Define the derivate values at nodal level
        self.phi_dvx_dy = spline_x(self.yf, extrapolate=True)
        self.phi_dvy_dy = spline_y(self.yf, extrapolate=True)

    def _get_velocity_vector(self):
        '''Get every term associated with the flow perturbation velocities'''
        self.Vvec0 = np.array([self.phi_vx[0], self.phi_vy[0]])
        self.Vvec = np.array([self.phi_vx, self.phi_vy])
        self._get_derivatives()
        self.Vyvec = np.array([self.phi_dvx_dy, self.phi_dvy_dy])
        self.Dvec=np.array([1j * self.kappa * self.phi_vx, 
                            self.phi_dvy_dy, 
                            1j * self.kappa * self.phi_vy + self.phi_dvx_dy])
        # Get shear stress tensor in x-direction
        M=np.array([
                [2 * self.fprop.mu, 0, 0],
                [0, 2 * self.fprop.mu, 0],
                [0, 0, self.fprop.mu]])
        self.tauvec=np.einsum('ij,jk->ik',M,self.Dvec)
        self.taux=np.einsum('ij,jk->ik',np.array([[1,0,0],[0,0,1]]),self.tauvec)

    def _normalization(self):
        '''Get a normalized energy terms using net energy value'''
        self.norm=np.abs(scipy.integrate.simpson(y=self.fprop.rho*np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.Vvec),x=self.yf))

    def power_net(self):
        '''Calculate the rate of change of perturbation kinetic energy'''
        K = scipy.integrate.simpson(y=self.betat * self.betax * (-1j * self.omega) * self.fprop.rho*np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.Vvec),x=self.yf)
        self.K_net = np.real(K + np.conjugate(K))/self.norm

    def power_dissipation(self):
        '''Calculate viscous dissipation rate'''
        K = scipy.integrate.simpson(y=self.betat * self.betax * (np.einsum('ik,ik->k',np.conjugate(self.Dvec),self.tauvec)),x=self.yf)        
        self.D = np.real(K + np.conjugate(K))/self.norm
    
    def power_trans1(self):
        '''Calculate the primary rate of energy transfer from the base flow'''
        K = scipy.integrate.simpson(y=(-self.betat * self.betax * self.fprop.rho * self.dUbar_dy * np.conjugate(self.phi_vx) * self.phi_vy),x=self.yf)
        self.K1 = np.real(K + np.conjugate(K))/self.norm

    def power_trans2(self):
        '''Calculate secondary transfer term, arising from tangential solid force effects'''
        K = -self.betat * self.betax * np.conjugate(self.phi_vx[0]) * self.fx[0]
        self.K2 = np.real(K + np.conjugate(K))/self.norm

    def power_wall(self):
        '''Compute energy transfer from moving wall'''
        K = -self.betat * self.betax * np.conjugate(self.phi_vy[0]) * self.fy[0]
        self.Wsf = np.real(K + np.conjugate(K))/self.norm

    def power_adveccion(self):
        '''Compute perturbation energy increase from adveccion fluxes (only affect spatial approach)'''
        K = -2 * np.imag(self.kappa) * self.betat * self.betax * scipy.integrate.simpson(y= 0.5 * self.Ubar * self.fprop.rho * np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.Vvec),x=self.yf)
        self.Ka = np.real(K + np.conjugate(K))/self.norm

    def power_pressure(self):
        '''Compute work contribution from perturbation pressure'''
        # Get pressure spline for the current domain
        p_spline = Akima1DInterpolator(self.yf[::2], self.phi_p)
        K = -2 * np.imag(self.kappa) * self.betat * self.betax * scipy.integrate.simpson(y=np.conjugate(self.phi_vx) * p_spline(self.yf),x=self.yf)
        self.Kp = np.real(K + np.conjugate(K))/self.norm

    def power_adveccion_dissipation(self):
        '''Compute energy dissipated by viscous forces associated by fluxes'''
        K = -2 * np.imag(self.kappa) * self.betat * self.betax * scipy.integrate.simpson(y=np.real(np.einsum('ik,ik->k',np.conjugate(self.Vvec),self.taux)),x=self.yf)
        self.Kv = np.real(K + np.conjugate(K))/self.norm
