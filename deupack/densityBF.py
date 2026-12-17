# densityBF.py
# Created 2026.12.16 by Alan Sosa
#
# This file computes mechanical Breit Frame Densities for spin-1/2 and spin-0 hadrons

import numpy as np
import pandas as pd

from scipy.special import spherical_jn as jn
from scipy.integrate import quad_vec
from scipy.interpolate import CubicSpline

from pathlib import Path

from .constants import mN, hbar
from .emtff.nucleon.chooser import choose_nff

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Density class

class DensityBF:
    ''' A class for the calclation of spin 0 and spin-1/2 particle Breit frame densities.

    This is implemented as a class so that lookup tables for mechanical form
    factors can be cached, and so that the user can create different objects
    with different EMT-FFs in their cache. Additionally, the density functions
    can themselves be cached on a per-object basis to redce computation time
    when creating 3D density plots.
    '''
    def __init__(self,
                 nff='ba',
                 nk=4000,
                 nb=101,
                 bmax=2,    # fm
                 kmin=1e-5, # GeV
                 kmax=100    # GeV
                 ,SpinV=(0.,0.,0.) #spin vector for density matrix parametrization
                 ):
        self.nff  = choose_nff(nff)
        self.nk   = nk
        self.nb   = nb
        self.bmax = bmax
        self.kmin = kmin
        self.kmax = kmax


        # spin vector for spin density matrix
        self.Spin = np.asarray(SpinV)

        self.I = np.array([
        [1, 0],
        [0, 1]
    ], dtype=complex)
        self.sigma_x = np.array([
        [0, 1],
        [1, 0]
    ], dtype=complex)

        self.sigma_y = np.array([
        [0, -1j],
        [1j, 0]
    ], dtype=complex)

        self.sigma_z = np.array([
        [1, 0],
        [0, -1]
    ], dtype=complex)

        # spin density matrix
        self.rho= 0.5*(self.I + self.sigma_x*self.Spin[0] +self.sigma_y*self.Spin[1]+self.sigma_z*self.Spin[2] )
        



        # Internal initializations of spatial variables and Bessel caches
        self._initialize_space()
        self._initialize_bessel()
        # attempt to find a cached lookup table on disk
        path = self._cache_path()
        if(path.is_file()):
            self._load_emtff_table(path)
        else:
            # if not found, make one
            self._init_emtff_table(save_table=True)
        return

    # 3D density methods ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def radial_pressure(self):
        ''' Radial pressure in GeV/fm**3. '''
        U =np.trace(self.rho).real
        sX =np.trace(np.matmul(self.rho,self.sigma_x)).real
        sY =np.trace(np.matmul(self.rho,self.sigma_y)).real #tracing density matrices with pauli matrices (no sigma_z depedence in force density)
        pU = self._pressure_bessel_U() + 2/3*self._shear_bessel_U()


        theta_dep = 3/2*np.cos(self.theta)**2 - 1/2

        return pU*U

    def radial_force(self, pol='U'):
        ''' Radial force density, in GeV/fm**4. '''
        if(pol=='U'):
            return self._force_bessel_0()
        elif(pol=='T'):
            b_dep = self._force_bessel_2() + 3/5*self._force_bessel_3()
            theta_dep = (3*np.cos(self.theta)**2 - 1)
            return b_dep*theta_dep
        elif(pol==0):
            return self.radial_force(pol='U') - 1/3*self.radial_force(pol='T')
        elif(pol==1 or pol==-1):
            return self.radial_force(pol='U') + 1/6*self.radial_force(pol='T')
        else:
            self._pol_error(pol)

    # Principal axes of the symmetric stress tensor ~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def e_plus(self, pol='U'):
        ''' Returns three 3D numpy arrays, with the Cartesian x, y and z
        components of the isoradial principal axis.
        '''
        pr = self.radial_pressure( pol=pol)
        pt = self.polar_pressure(pol=pol)
        s  = self.symmetric_shear( pol=pol)
        sgn = np.sign(s)
        R  = np.sqrt( 0.5*(1 + (pr-pt) / np.sqrt((pr-pt)**2 + 4*s**2)) )
        Th = np.sqrt( 0.5*(1 - (pr-pt) / np.sqrt((pr-pt)**2 + 4*s**2)) )
        Z = R*np.cos(self.theta) - sgn*Th*np.sin(self.theta)
        X = (R*np.sin(self.theta) + sgn*Th*np.cos(self.theta))*np.cos(self.phi)
        Y = (R*np.sin(self.theta) + sgn*Th*np.cos(self.theta))*np.sin(self.phi)
        return X, Y, Z

    def e_minus(self, pol='U'):
        ''' Returns three 3D numpy arrays, with the Cartesian x, y and z
        components of the isopolar principal axis.
        '''
        pr = self.radial_pressure( pol=pol)
        pt = self.polar_pressure(pol=pol)
        s  = self.symmetric_shear( pol=pol)
        sgn = np.sign(s)
        R  = np.sqrt( 0.5*(1 - (pr-pt) / np.sqrt((pr-pt)**2 + 4*s**2)) )
        Th = np.sqrt( 0.5*(1 + (pr-pt) / np.sqrt((pr-pt)**2 + 4*s**2)) )
        Z = R*np.cos(self.theta) + sgn*Th*np.sin(self.theta)
        X = (R*np.sin(self.theta) - sgn*Th*np.cos(self.theta))*np.cos(self.phi)
        Y = (R*np.sin(self.theta) - sgn*Th*np.cos(self.theta))*np.sin(self.phi)
        return X, Y, Z

    # Bessel transforms ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


    def _pressure_bessel_U(self):
        ''' The quantity pU, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('pU', _pressureU_integrand, self.D, self.c)


    def _shear_bessel_U(self):
        ''' The quantity sU, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('sU', _shearU_integrand, self.D)

    def _force_bessel_0(self):
        ''' The quantity f0, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('f0', _f0_integrand, self.c)


    # Internal methods ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def _initialize_space(self):
        ''' Initialize 3D grids of b, theta and phi variables. '''
        b = np.linspace(-self.bmax, self.bmax, self.nb)
        x, y, z = np.meshgrid(b, b, b, indexing='ij')
        self.b = np.sqrt(x**2 + y**2 + z**2)
        self.theta = np.arctan2(np.sqrt(x**2+y**2 + 1e-9), z)
        self.phi = np.arctan2(y, x)
        self.x = b # a 1D array to grab for making plots
        return

    def _initialize_bessel(self):
        ''' Initialize a dict to contain cached Bessel transform arrays. '''
        self.bessel_cache = {}
        return

    def _bessel_array(self, name, integrand, *args):
        ''' A method to retrieve a particlar Bessel transform array,
        or to create it if it doesn't exist.
        '''
        if(name not in self.bessel_cache):
            path = self._cache_path_bessel(name)
            if(path.is_file()):
                self.bessel_cache[name] = np.load(path)
            else:
                self.bessel_cache[name] = quad_vec(integrand, self.kmin, self.kmax,
                                                   args=(self.b, *args),
                                                   workers=8)[0]
                np.save(path, self.bessel_cache[name])
        return self.bessel_cache[name]

    

    def _cache_path(self):
        filename = "Nucleon_emtff_table_{}__{:d}_{:.2e}_{:.2e}".format(
         self.nff.name, self.nk, self.kmin, self.kmax
        )
        path = Path(__file__).parent / 'cache/{}.csv'.format(filename)
        return path
    def _cache_path_bessel(self, name):
        filename = "besselBF_table_{}_{}_{:d}_{:.2e}".format(
                name, self.nff.name, self.nb, self.bmax,
                )
        path = Path(__file__).parent / 'cache/{}.npy'.format(filename)
        return path

    def _init_emtff_table(self, save_table=False):
            k    = np.geomspace(self.kmin, self.kmax, self.nk)
    
            _nff = choose_nff(self.nff)
            A   = _nff.AN(k)
            D   = _nff.DN(k)
            c   = _nff.cN(k)
            J    = _nff.JN(k)
            S    = _nff.SN(k)
            if(save_table):
                df = pd.DataFrame(data={
                    'k'    : k,
                    'A'   : A,
                    'D'   : D,
                    'J'   : J,
                    'c'  : c,
                    'S'  : S
                    })
                path = self._cache_path()
                df.to_csv(path, index=None)
            self.A   = CubicSpline(k, A)
            self.D   = CubicSpline(k, D)
            self.c   = CubicSpline(k, c)
            self.J    = CubicSpline(k, J)
            self.S    = CubicSpline(k, S)
            return
    
    def _load_emtff_table(self, filename):
            df   = pd.read_csv(filename)
            k    = df['k'].to_numpy()
            A   = df['A'].to_numpy()
            D   = df['D'].to_numpy()
            c   = df['c'].to_numpy()
            J  = df['J'].to_numpy()
            S  = df['S'].to_numpy()
            self.A   = CubicSpline(k, A)
            self.D   = CubicSpline(k, D)
            self.c   = CubicSpline(k, c)
            self.J    = CubicSpline(k, J)
            self.S    = CubicSpline(k, S)
            return
    
    def _pol_error(self):
            raise ValueError(
                    "pol={} not recognized; use for unpolarized use '(0,0,0)',and use '(S_x,S_y,S_z)' for general ensembles".format(self.Spin)
                    )
    
 

class DensityBF_1D:
    ''' A class for the calculation of BF densities to make 1D plots. This is good for
     azimuthally symmetric densities/isolating the radial part of a density (spin 1/2 for now).

    This is implemented as a class so that lookup tables for mechanical form
    factors can be cached, and so that the user can create different objects
    with different EMT-FFs in their cache. Additionally, the density functions
    can themselves be cached on a per-object basis to reduce computation time
    when creating 1D density plots.
    '''

    def __init__(self,
                 nff='ba',
                 nk=4000,
                 nb=101,
                 bmax=2,    # fm
                 kmin=1e-6, # GeV
                 kmax=100    # GeV
                 ):
        self.nff  = choose_nff(nff)
        self.nk   = nk
        self.nb   = nb
        self.bmax = bmax
        self.kmin = kmin
        self.kmax = kmax
        # Internal initializations of spatial variables and Bessel caches
        self._initialize_space1()
        self._initialize_bessel()
        # attempt to find a cached lookup table on disk
        path = self._cache_path()
        if(path.is_file()):
            self._load_emtff_table(path)
        else:
            # if not found, make one
            self._init_emtff_table(save_table=True)
        return

    # 2D density methods ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


    def radial_force(self):
        ''' Radial force density, in GeV/fm**3. '''
        
        return self._force_bessel_U()



    def radial_pressure(self):
        ''' Principal stress closest to the radial direction, in GeV/fm**3. '''
        pU = self._pressure_bessel_U() 
        return pU




    # Bessel transforms ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def _pressure_bessel_U(self):
        ''' The quantity pU, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('pU', _pressureU_integrand, self.D, self.c)

    def _shear_bessel_U(self):
        ''' The quantity sU, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('sU', _shearU_integrand, self.D)

    def _shear_bessel_U(self):
        ''' The quantity sU, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('sU', _shearU_integrand, self.D)
    
    def _force_bessel_U(self):
        ''' The quantity f_0, defined as a Bessel transform.
        Uses internal spatial variables.
        '''
        return self._bessel_array('f0', _f0_integrand, self.c)

       # Internal methods ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   

    def _initialize_space1(self):
        ''' Initialize 1D grids of b variables. Useful for things that only depend on radial direction '''
        x = np.linspace(0.0, self.bmax, self.nb)
        self.b = x
        return


    def _initialize_bessel(self):
        ''' Initialize a dict to contain cached Bessel transform arrays. '''
        self.bessel_cache = {}
        return

    def _bessel_array(self, name, integrand, *args):
        ''' A method to retrieve a particlar Bessel transform array,
        or to create it if it doesn't exist.
        '''
        if(name not in self.bessel_cache):
            path = self._cache_path_bessel(name)
            if(path.is_file()):
                self.bessel_cache[name] = np.load(path)
            else:
                self.bessel_cache[name] = quad_vec(integrand, self.kmin, self.kmax,
                                                   args=(self.b, *args),
                                                   workers=8)[0]
                np.save(path, self.bessel_cache[name])
        return self.bessel_cache[name]


    def _cache_path(self):
        filename = "Nucleon_emtff_table_{}__{:d}_{:.2e}_{:.2e}".format(
         self.nff.name, self.nk, self.kmin, self.kmax
        )
        path = Path(__file__).parent / 'cache/{}.csv'.format(filename)
        return path

    def _cache_path_bessel(self, name):
        filename = "besselRegularBF1D_{}_table_{}_{:d}_{:.2e}".format(
                name, self.nff.name, self.nb, self.bmax
                )
        path = Path(__file__).parent / 'cache/{}.npy'.format(filename)
        return path


    def _load_emtff_table(self, filename):
        df   = pd.read_csv(filename)
        k    = df['k'].to_numpy()
        A   = df['A'].to_numpy()
        D   = df['D'].to_numpy()
        c   = df['c'].to_numpy()
        J  = df['J'].to_numpy()
        S  = df['S'].to_numpy()
        self.A   = CubicSpline(k, A)
        self.D   = CubicSpline(k, D)
        self.c   = CubicSpline(k, c)
        self.J    = CubicSpline(k, J)
        self.S    = CubicSpline(k, S)
        return
    def _init_emtff_table(self, save_table=False):
            k    = np.geomspace(self.kmin, self.kmax, self.nk)
    
            _nff = choose_nff(self.nff)
            A   = _nff.AN(k)
            D   = _nff.DN(k)
            c   = _nff.cN(k)
            J    = _nff.JN(k)
            S    = _nff.SN(k)
            if(save_table):
                df = pd.DataFrame(data={
                    'k'    : k,
                    'A'   : A,
                    'D'   : D,
                    'J'   : J,
                    'c'  : c,
                    'S'  : S
                    })
                path = self._cache_path()
                df.to_csv(path, index=None)
            self.A   = CubicSpline(k, A)
            self.D   = CubicSpline(k, D)
            self.c   = CubicSpline(k, c)
            self.J    = CubicSpline(k, J)
            self.S    = CubicSpline(k, S)
            return
    





# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Integrand functions
# Need to make these separate functions to use quad_vec with workers

def _pressureU_integrand(k, b, D, c):
    common = k**2/(2*np.pi**2*hbar**3)
    unique = -1
    bessel = jn(0, k*b/hbar)
    form = k**2/(6*mN)*D(k) + mN*c(k)
    return common * unique * bessel * form

def _shearU_integrand(k, b, D):
    common = k**2/(2*np.pi**2*hbar**3)
    unique = -1
    bessel = jn(2, k*b/hbar)
    form = k**2/(4*mN)*D(k)
    return common * unique * bessel * form

# Integrands for force distributions ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def _f0_integrand(k, b, c):
    common = k**2/(2*np.pi**2*hbar**3)
    unique = mN*k/hbar # aiming for GeV/fm**4
    bessel = jn(1, k*b/hbar)
    form = c(k)
    return common * unique * bessel * form

