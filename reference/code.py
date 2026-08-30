# class for Transmission calculations
import xraydb
import numpy as np
import pickle
from scipy.constants import h, e, c
from scipy.optimize import minimize
from scipy.integrate import trapezoid

class Transmission():
    '''
    Class to calculate transmission based on planckian distribution
    
    Attributes:
    -----------
    energy_range (KeV): Energy range of interest to calculate distribution
    material:          from available materials from xraydb library
    density (g/cc):    (optional) if different than the default from library
    
    Methods:
    --------
    calculate_transmission: calculates the transmission of instance provided thickness in cm
    planck_distribution: returns planckian distribution given temperature in KeV
    planck_distribution_normalized: returns normalized planckian distribution given temperature in KeV
    calculate_average: static method that calculates the average of a vector given its distribution
    '''
    
    def __init__(self, energy_range, material, density=None):
        self.energy_range = energy_range
        self.material = material
        #self.thickness = thickness
        self.density = density
        
    def calculate_transmission(self, thickness):
        # Initialize transmission array with ones
        transmission = np.ones_like(self.energy_range)
        # Get attenuation coefficient
        mu = np.array([xraydb.material_mu(self.material, energy*1E3, self.density) for energy in self.energy_range])
        # Calculate transmission
        transmission *= np.exp(-mu * thickness)
        return transmission
        
    def planck_distribution(self, Temperature):
        '''
        Temperature and Energy in KeV
        '''
        hc = h*c*1E3/e   # unit conversion to KeV.m
        num = 2*self.energy_range**3
        denum = hc*hc*(np.exp(self.energy_range/Temperature)-1)
        B_T = num/denum
        return B_T
        
    def planck_distribution_normalized(self, Temperature):
        B_T = self.planck_distribution(Temperature)
        delta = self.energy_range[1] - self.energy_range[0]
        den = np.sum(B_T*delta)
        B_T_norm = B_T/den
        return B_T_norm
        
    @staticmethod
    def calculate_average(quantity, distribution, delta, normalized=True):
        if normalized:
            num = np.dot(quantity, distribution*delta)
            avg = num
            return avg
        else:
            den = np.sum(distribution*delta)
            num = np.dot(quantity, distribution*delta)
            avg = num/den
            return avg


class Spectrum(Transmission):
    def __init__(self, energy_range, material, density, measured_transmission=None, thicknesses=None):
        super().__init__(energy_range, material, density)
        self.thicknesses = thicknesses
        
    def SGD(self, Im, So, alpha=0.5, tolerence=5E-05, max_iterations=500):
        '''
        Sepctrum assessment from measured transmission data using Stochastic
        Gradient Decent optimization
        
        Input:
        ------
        Im : (1 x thicknesses) measured or experimental transmission data
        So : (1 x energy_range) Initial guess of spectrum
        alpha : (0, 1] learning rate. default-> 0.3
        tolerence: tolerence for SGD convergence. default-> 1E-05
        max_iterations: maximum iterations to track if the optimization converged
                        within the limit or not. default-> 500
                        
        Output:
        -------
        St: (1 x energy_range) Converged Spectrum guess
        it: (int) number of iterations
        '''
        diff = 999 # to track difference between iterations
        it = 0     # iteration counter
        trans = np.vstack([self.calculate_transmission(thickness) for thickness in self.thicknesses])
        while diff > tolerence:
            it+=1
            delta = self.energy_range[1] - self.energy_range[0]
            Icalc = []
            for thickness in self.thicknesses:
                transmission = self.calculate_transmission(thickness)
                Icalc.append(self.calculate_average(transmission, So, delta, normalized=False))
                
            dEds = np.dot((Im - np.array(Icalc)), trans)
            
            St = So + alpha * dEds
            #St = np.maximum(0, St1) # ensure non-negativity
            diff = np.sum(np.abs(St-So))
            So = St
            if it > max_iterations:
                print('Max iterations exceeded!')
                return St, it, diff
        return St, it, diff
        
    def optimize(self, Im, So):
        delta = self.energy_range[1] - self.energy_range[0]
        def func(So, delta, Im):
            Icalc = []
            for thickness in self.thicknesses:
                transmission = self.calculate_transmission(thickness)
                Icalc.append(self.calculate_average(transmission, So, delta, normalized=False))
                
            diff = np.sum(np.abs(Im - np.array(Icalc)))
            return diff
        bds = tuple([(0, 1)]*len(So))
        res = minimize(func, So, args=(delta, Im), method='SLSQP', bounds=bds)
        return res.x, res


class Yield():
    '''
    Class to calculate Yield of x-rays using following relation
    
    Y =       Qexp . 4 . pi
        -------------------------
              dOmega . Seff
              
    where,
        Qexp   = Total charge generated by the PIN diode as measured by the voltage signal
                 Qexp = integral(V.dt)/R
                 
        R      = Termination resistance typically 50 ohm
        
        dOmega = Solid angle subtended by the detector
                 dOmega = dA/ro^2
                 
        dA     = Exposed area of the detector
        
        ro     = distance from source to detector
        
                 int( N(E). S(E). T(E).dE )
        Seff   = --------------------------
                        int(N(E).dE)
                        
        N(E)   = Spectrum of the source (not Normalized)
        
        T(E)   = Average transmission of the filter
        
        S(E)   = Average sensitivity of the detector
        
        (if Normalized spectrum then denominator may be omitted.)
    '''
    #def __init__(self):

    def point_yield(self, Q, R, ro, dA, SE, TE):
        # Total charge collected given Q in Vs and R in ohm
        Qexp = Q/R # C
        
        # Solid angle subtended by the detector given dA and ro in same units
        dSigma = dA/ro**2 # Sr
        
        # Yield in J given Qexp in C and SE in A/W
        Y = Qexp*4*np.pi/(dSigma*SE*TE) # J
        return Y
        
    def _calculate_omega(self, A, ro):
        return A/ro**2
        
    def _calculate_Qexp(self, file_name="pin_signal.csv", R=50):
        # read using genfromtxt
        data = np.genfromtxt("pin_signal.csv", delimiter=",", skip_header=1)
        
        # integrate the signal
        integral = trapezoid(data[:,1], data[:,0])
        
        # total charge collected given 50 ohm impedance
        Qexp = integral/R
        return Qexp
        
    def _calculate_Seff(self, spectrum, sensitivity, transmission, delta, Normalized=True):
        '''
        Calculates Seff for Yield calculation
        '''
        Seff = np.sum(spectrum*sensitivity*transmission*delta)
        if Normalized:
            return Seff
        else:
            return Seff/np.sum(spectrum*delta)
            
    def _get_sensitivity(self, energy_range, PIN='AXUV100', A=None):
        if PIN == 'AXUV100':
            file_name = 'AXUV100.pkl'
            with open(file_name, 'rb') as file:
                fit = pickle.load(file)
            # Files have energy range in ev
            sensitivity_ns = fit(energy_range*1E3)
            # read sensitivity has units A/MW so convert
            sensitivity = sensitivity_ns/1E6
            
        elif PIN == 'HS1':
            file_name = 'HS1.pkl'
            with open(file_name, 'rb') as file:
                fit = pickle.load(file)
            # Files have energy range in ev
            sensitivity_ns = fit(energy_range*1E3)
            # read sensitivity has units A.cm2/MW so convert
            sensitivity = sensitivity_ns/(1E6*A)
        else:
            print(f'No data for required PIN: {PIN} available!!')
            
        return sensitivity
        
    def get_yield(self, A, ro, spectrum, transmission, energy_range, delta, PIN='AXUV100', Norm=False):
        dOmega = self._calculate_omega(A, ro)
        Qexp = self._calculate_Qexp()
        SE = self._get_sensitivity(energy_range, PIN, A)
        Seff = self._calculate_Seff(spectrum, SE, transmission, delta, Normalized=Norm)
        
        ## Debug
        ## print('domega:', dOmega)
        ## print('Qexp:', Qexp)
        ## print('Sensitivity:', SE)
        ## print('Seff:', Seff)
        
        Y = Qexp*4*np.pi/(dOmega*Seff)
        return Y