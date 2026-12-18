# ba2.py
# Created 2026.08.11 by Alan Sosa

from ...constants import hbar
import numpy as np
from .nff import *

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



''' Nucleon EMT-FFs from the meson dominance model of:
        Masjuan, Ruiz Arriola and Broniowski
        Phys. Rev. D 87 (2013) 014005
        Masjuan:2012sk
    Editted to have separation between quarks and gluons
    quark gluon separated functions by Adam Freese
    For cbar form factor using different D schemes
'''


mN    = 0.970 # mass used for nucleon because of lattice pion mass difference from real mass (GeV)
mf0    = 0.98 # see text above Eq. (51)

mf0p= 1.250  #from PDG


# masses of mesons from set I
mf2    = 1.275 # from set I, see Eq. (51)
mf2p   = 1.517 # from set I, see Eq. (51)
mf2pp  = 1.565 # from set I, see Eq. (51)
mf2ppp = 1.936 # from set I, see Eq. (51)
# msigma = 0.64 # central value for set I, see Eq. (52)


msigma = 0.579 #from my fit!



def AN1(k,A_0,cA,c2):
    ''' See Eq. (49) of Broniowski:2025ctl '''

    t =-k**2
    num = A_0 - cA*t + c2*t**2
    den = (1-t/mf2**2) * (1-t/mf2p**2) * (1-t/mf2pp**2) * (1-t/mf2ppp**2)
    return num/den

def JN1(k,J_0,cJ,c2):
    ''' See Eq. (49) of Broniowski:2025ctl '''
    t =-k**2
    num = 2*J_0 - cJ*t + c2*t**2
    den = 2 * (1-t/mf2**2) * (1-t/mf2p**2) * (1-t/mf2pp**2) * (1-t/mf2ppp**2)
    return num/den



def ThetaP(k,theta_p):
    ''' See Eq. (50) of Broniowski:2025ctl '''
    t = -k**2
    num = mN*theta_p
    den = (1-t/mf0**2) * (1-t/msigma**2)
    return num/den


def cbar(k,c_0):
    ''' See Eq. (50) of Broniowski:2025ctl '''
    t = -k**2
    num = c_0
    den = (1-t/mf0**2) * (1-t/msigma**2)
    return num/den




def DN1(k,A_0,J_0,cA,cJ,c2):
    t = -k**2

    A = AN1(k,A_0,cA,c2)
    B = 2*JN1(k,J_0,cJ,c2) -A
    theta = ThetaP(k,A_0)
    return -1./(3.*t)*( 4*mN**2*(theta/mN-A) -t*B)





A0q= 0.571
cAq=    0.237
c2q=    0.206
cAg = 0.232
c2g = 0.015
J0q =   0.276
cJq=    0.422 
cJg= 0.396





    #sum rules
A0g = 1.0 - A0q

J0g = 0.5 - J0q


    #constraints from BA previous fit for total

C_F = 4./3. #color factor
n_f = 3 #number of flavors (only doing 3 to be consistent with LQCD data and Sigma)
C_A = 3 #equal to number of colors



#coefficients for beta function 
beta_0 = 11./3. *C_A - 2*n_f/3.  #(1 loop)
beta_1 = 34./3.*C_A**2-2.*C_F*n_f-10./3.*C_A*n_f # (2 loops)
beta_2 = 2857.*C_A**3/54.-0.5*n_f*(1415.*C_A**2/27.+205.*C_A*C_F/9.-2.*C_F**2)+1./4.*n_f**2*(158.*C_A/27.+44.*C_F/9.)  # (3 loops)

zeta3 = 1.202056903

#coefficients for anomalous quark mass 
gamma_0 = 6.*C_F; #1 loop
gamma_1 = 3.*C_F**2+97./3.*C_F*C_A-10./3.*C_F*n_f #2loops
gamma_2 = n_f*((-48.*zeta3-556./27.)*C_A*C_F+(48.*zeta3-46.)*C_F**2)-129./2.*C_A*C_F**2+11413./54.*C_A**2*C_F-70/27.*C_F*n_f**2+129.*C_F**3 #3 looops

# from MPR paper (need to make sure number of flavors is 3!!)
alpha_s1 = 0.269 #1 loop at 2GeV^2 
alpha_s2 = 0.299 #2 loop at 2GeV^2 
alpha_s3 = 0.302 #3 loop at 2GeV^2 


gamma_m3 = gamma_0* alpha_s3/(4.*np.pi) + gamma_1* (alpha_s3/(4.*np.pi) )**2. + gamma_2* (alpha_s3/(4.*np.pi) )**3. 
gamma_m2 = gamma_0* alpha_s2/(4.*np.pi) + gamma_1* (alpha_s2/(4.*np.pi) )**2. 

# beta/2g 
beta_2g3 = -beta_0/2.*(alpha_s3/(4.*np.pi))-beta_1/2.*(alpha_s3/(4.*np.pi))**2 - beta_2/2. * (alpha_s3/(4.*np.pi))**3
beta_2g2 = -beta_0/2.*(alpha_s2/(4.*np.pi))-beta_1/2.*(alpha_s2/(4.*np.pi))**2 


#scenario A ChPT
sigma_ChPT = 59.+16. #MeV

#scerio B Lattice (no Charm!)
sigma_LQCD = 41.6+ 39.8  #MeV

# sigma/M
sigma_MA = sigma_ChPT/938.27208943
sigma_MB = sigma_LQCD/938.27208943

#2 loops
x_MS =  (alpha_s2/(4.*np.pi))*(n_f/3.)+ (17.*C_A*n_f/27.+49.*C_F*n_f/54.)*((alpha_s2/(4.*np.pi)))**2
y_MS = 4.*C_F/3.* (alpha_s2/(4.*np.pi))+ (C_F*(61.*C_A/27.-68.*n_f/27.)-4.*(C_F**2)/27.)*(alpha_s2/(4.*np.pi))**2


#(F^2)_R between same momentum state divided by 2M^2 (scenario A and B)
F2p_2M2_A = 1./beta_2g2 * (1-(1+gamma_m2)*sigma_MA)
F2p_2M2_B = 1./beta_2g2 * (1-(1+gamma_m2)*sigma_MB)




class nff_ba2(nff_with_SN):
    ''' 
    BA parametrization of EMT-FFs that were fit to lattice data
    '''

    def __init__(self):
        super().__init__()
        self.name = "ba2"
        self.mN  = 0.970 # mass used for nucleon because of lattice pion mass difference from real mass (GeV)
        return

    # Form factor overrides ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN(self, k):
        ''' Form factor AN. Assumes k is in GeV. '''
        return self.AN_q(k) + self.AN_g(k)

    def JN(self, k):
        ''' Form factor JN. Assumes k is in GeV. '''
        return self.JN_q(k) + self.JN_g(k)

    def DN(self, k):
        ''' Form factor DN. Assumes k is in GeV. '''
        return self.DN_q(k) + self.DN_g(k)

    def cN(self, k):
        ''' Form factor cN. Assumes k is in GeV.
        '''
        return self.cN_q(k) + self.cN_g(k)


    def AN_q(self, k):
        return AN1(k,A0q,cAq,c2q)

    def JN_q(self, k):
        return JN1(k,J0q,cJq,c2q)

    def DN_q(self, k):
        return DN1(k,A0q,J0q,cAq,cJq,c2q)

    def AN_g(self, k):
        return AN1(k,A0g,cAg,c2g)

    def JN_g(self, k):
        return JN1(k,J0g,cJg,c2g)

    def DN_g(self, k):
        return DN1(k,A0g,J0g,cAg,cJg,c2g)

    def cN_q(self, k):
        # forward limit of theta_q(t)/M
        theta_q_M = sigma_MA
        # theta_q = sigma_MB
    
        c_0q = (theta_q_M -A0q)/4.
        # c_0g = -c_0q

        return cbar(k,c_0q)

    def cN_g(self, k):
    
        # forward limit of theta_q(t)/M
        theta_q_M = sigma_MA
        # theta_q = sigma_MB
    
        c_0q = (theta_q_M -A0q)/4.
        c_0g = -c_0q
    
        return cbar(k,c_0g)

    
    # Auxiliary functions ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def ThetaN(self, k):
        ''' See Eq. (50) of Broniowski:2025ctl '''
        mf0    = 0.98 # see text above Eq. (51)
        msigma = 0.64 # central value for set I, see Eq. (52)
        t = -k**2
        mN = self.mN
        num = mN
        den = (1-t/mf0**2) * (1-t/msigma**2)
        return num/den

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_quarkD2(nff_ba2):
    ''' A quark-variation on nff_ba2 using D2 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2q_D2"
        return

    # Overrides to eliminate gluons ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_g(self, k):
        return k*0

    def JN_g(self, k):
        return k*0

    def DN_g(self, k):
        return k*0

    def cN_g(self, k):
        return k*0

        
    def cN_q(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M = sigma_MA
        # theta_q = sigma_MB

        # print("thetaD2 = ",theta_q_M)
        c_0q = (theta_q_M -A0q)/4.
        # c_0g = -c_0q

        return cbar(k,c_0q)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_gluonD2(nff_ba2):
    ''' A gluon-variation on nff_ba2 using D2 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2g_D2"
        return

    # Overrides to eliminate quarks ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_q(self, k):
        return k*0

    def JN_q(self, k):
        return k*0

    def DN_q(self, k):
        return k*0

    def cN_q(self, k):
        return k*0

        
    def cN_g(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M = sigma_MA
        # theta_q = sigma_MB
    
        c_0q = (theta_q_M -A0q)/4.
        c_0g = -c_0q

        return cbar(k,c_0g)

    def SN(self, k):
        # Note that gluons cannot contribute to SN
        return k*0



class nff_ba2_quarkD3(nff_ba2):
    ''' A quark-variation on nff_ba2 using D3 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2q_D3"
        return

    # Overrides to eliminate gluons and change quark contribution ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_g(self, k):
        return k*0

    def JN_g(self, k):
        return k*0

    def DN_g(self, k):
        return k*0

    def cN_g(self, k):
        return k*0

        
    def cN_q(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M = 1.

        # print("thetaD3 = ",theta_q_M)
        c_0q = (theta_q_M -A0q)/4.
        # c_0g = -c_0q


        return cbar(k,c_0q)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_gluonD3(nff_ba2):
    ''' A gluon-variation on nff_ba2 using D3 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2g_D3"
        return

    # Overrides to eliminate quarks and change gluon contribution ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_q(self, k):
        return k*0

    def JN_q(self, k):
        return k*0

    def DN_q(self, k):
        return k*0

    def cN_q(self, k):
        return k*0

        
    def cN_g(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M = 1.
    
        c_0q = (theta_q_M -A0q)/4.
        c_0g = -c_0q

        return cbar(k,c_0g)

    def SN(self, k):
        # Note that gluons cannot contribute to SN
        return k*0



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_quarkMSbar(nff_ba2):
    ''' A quark-variation on nff_ba2 using MSbar scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2q_MSbar"
        return

    # Overrides to eliminate gluons ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_g(self, k):
        return k*0

    def JN_g(self, k):
        return k*0

    def DN_g(self, k):
        return k*0

    def cN_g(self, k):
        return k*0

        
    def cN_q(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M =x_MS*(F2p_2M2_A) +(1+y_MS)*sigma_MA
        # theta_q_M =x_MS*(F2p_2M2_B) +(1+y_MS)*sigma_MB
        # print("thetaMS = ",theta_q_M)
        # print("y = ",y_MS)
        # print("x = ",x_MS) #positive x meaning that quark contribution to trace anomaly is negative!
        # print("F2 = ",F2p_2M2_A)
        # print("b= ", (1+gamma_m2)*sigma_MA) #matches MPR paper
        # print("mass = ",F2p_2M2_B*(0.93827208943)*beta_2g2 + (1+gamma_m2 )* sigma_LQCD/1000.) 
        c_0q = (theta_q_M -A0q)/4.
        # c_0g = -c_0q

        return cbar(k,c_0q)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_gluonMSbar(nff_ba2):
    ''' A gluon-variation on nff_ba2 using MSbar scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2g_MSbar"
        return

    # Overrides to eliminate quarks ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_q(self, k):
        return k*0

    def JN_q(self, k):
        return k*0

    def DN_q(self, k):
        return k*0

    def cN_q(self, k):
        return k*0

        
    def cN_g(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M =x_MS*(F2p_2M2_A) +(1+y_MS)*sigma_MA
        # theta_q_M =x_MS*(F2p_2M2_B) +(1+y_MS)*sigma_MB
    
        c_0q = (theta_q_M -A0q)/4.
        c_0g = -c_0q

        return cbar(k,c_0g)

    def SN(self, k):
        # Note that gluons cannot contribute to SN
        return k*0



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_quarkD1(nff_ba2):
    ''' A quark-variation on nff_ba2 using D1 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2q_D1"
        return

    # Overrides to eliminate gluons ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_g(self, k):
        return k*0

    def JN_g(self, k):
        return k*0

    def DN_g(self, k):
        return k*0

    def cN_g(self, k):
        return k*0

        
    def cN_q(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M =(1+gamma_m2)*sigma_MA
        # theta_q_M =(1+gamma_m2)*sigma_MB

        print("thetaD1 = ",theta_q_M)
        c_0q = (theta_q_M -A0q)/4.
        # c_0g = -c_0q

        return cbar(k,c_0q)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_gluonD1(nff_ba2):
    ''' A gluon-variation on nff_ba2 using D1 scheme at a scale mu=2 GeV^2'''

    def __init__(self):
        super().__init__()
        self.name = "ba2g_D1"
        return

    # Overrides to eliminate quarks ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_q(self, k):
        return k*0

    def JN_q(self, k):
        return k*0

    def DN_q(self, k):
        return k*0

    def cN_q(self, k):
        return k*0

        
    def cN_g(self, k):

        # forward limit of theta_q(t)/M
        theta_q_M =(1+gamma_m2)*sigma_MA
        # theta_q_M =(1+gamma_m2)*sigma_MB


        c_0q = (theta_q_M -A0q)/4.
        c_0g = -c_0q

        return cbar(k,c_0g)

    def SN(self, k):
        # Note that gluons cannot contribute to SN
        return k*0


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_quarkNocbar(nff_ba2):
    ''' A quark-variation on nff_ba2 using MSbar scheme at a scale mu=2 GeV for the conserved FFs and cbar=0 (not physical)'''

    def __init__(self):
        super().__init__()
        self.name = "ba2q_no_c"
        return

    # Overrides to eliminate gluons ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_g(self, k):
        return k*0

    def JN_g(self, k):
        return k*0

    def DN_g(self, k):
        return k*0

    def cN_g(self, k):
        return k*0

        
    def cN_q(self, k):


        return k*0
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class nff_ba2_gluonNocbar(nff_ba2):
    ''' A gluon-variation on nff_ba2 using MSbar scheme at a scale mu=2 GeV for the conserved FFs and cbar=0 (not physical)'''

    def __init__(self):
        super().__init__()
        self.name = "ba2g_no_c"
        return

    # Overrides to eliminate quarks ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    def AN_q(self, k):
        return k*0

    def JN_q(self, k):
        return k*0

    def DN_q(self, k):
        return k*0

    def cN_q(self, k):
        return k*0

        
    def cN_g(self, k):


        return k*0

    def SN(self, k):
        # Note that gluons cannot contribute to SN
        return k*0

