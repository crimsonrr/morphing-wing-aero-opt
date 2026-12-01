import numpy as np 
import pandas as pd 
import aerosandbox as asb
import scipy
from scipy import integrate, interpolate

vinf = 50.17 # freestream velocity
c = 0.2 # chord length 
b = 1.312 # span length 
S = c*b # total wing area
Cl = 0.50 # desired lift coefficient; varies depending on the flight regime (0.50 is a benchmark)

def generated_morphed_naca4412(n_points=101):
# establishes span stations with cosine distribution for N = 101 points
    k = np.linspace(0, n_points-1, n_points)

    theta_k = (k*np.pi)/(n_points - 1) # values from 0 to pi
    y_stations = -b/2*np.cos(theta_k) # normalize so that the span stations are in the range [-b/2, b/2], not [-1, 1]

    return theta_k, y_stations

# this function takes the desired 3D Cl, and calculates the 2D section Cl which will then be interpolated for the deflection value 
def calculate_circulation(Cl_target, y_stations, p, vinf, b, S, c): 
    base = np.maximum(0, 1 - (2 * y_stations / b)**2) # naje sure it says in the positive range 
    f_y_stations = base**(1 / p) # shape of the ellipse circulation without the scale factor gamma_0

    # if p = 2, use closed form: 
    if p == 2: 
        gamma_0 = (2*vinf*S*Cl_target) / (np.pi*b)
    else: 
        I = scipy.integrate.simpson(f_y_stations, y_stations) # integral of f(y)dy
        gamma_0 = (0.5*vinf*S*Cl_target) / I # gamma(y) = gamma_0 * f(y) = gamma_0 * I 

# calculate the final 2D circulation distribution and lift coefficient
    gamma_y = gamma_0 * f_y_stations 
    Cl_2d = (2 * gamma_y / (vinf * c))
    
    return gamma_y, Cl_2d
    

def verify_branches(Cl_target, I):
    if np.isclose((0.5*vinf*S*Cl_target) / I, (0.5*vinf*S*Cl_target) / (np.pi * b / 4), rtol=1e-4): 
            print("p = 2 Branches agree")
    else: 
        print("p = 2 Branches DO NOT agree!")

def load_aero_tables(): 
    Cl_matrix = pd.read_csv("data/Cl_2D_RANS_matrix.csv", index_col=0)
    Cd_matrix = pd.read_csv("data/Cd_2D_RANS_matrix.csv", index_col=0)

    Cl_values = Cl_matrix.to_numpy(dtype=float)
    Cd_values = Cd_matrix.to_numpy(dtype=float)

    deltas = Cl_matrix.index.to_numpy(dtype=float) # rows -0.1 to 0.1
    alphas = Cl_matrix.columns.to_numpy(dtype=float) # column headers 0 - 12

# queries the 2D RANS lookup table for the local lift/drag coefficient at a particular (drag, alpha) point
    Cl_interp = interpolate.RegularGridInterpolator((deltas, alphas), Cl_values, method='cubic', bounds_error=False, fill_value=None)
    Cd_interp = interpolate.RegularGridInterpolator((deltas, alphas), Cd_values, method='cubic', bounds_error=False, fill_value=None)

    return Cl_interp, Cd_interp

def compute_llt_from_gamma(gamma_y, theta_k, vinf, b, AR, n_modes=31): 
# project gamma_y into Glauert sine modes An (n = 1,2,...,M):

    An = np.zeros(n_modes)

# Fourier analyzer that reads how much each sine wave is inside gamma_y 
    for n in range(1, n_modes + 1): 
        integrand = (gamma_y / (2 * b * vinf)) * np.sin(n * theta_k)
        An[n - 1] = (2 / np.pi) * np.trapezoid(integrand, x=theta_k)

    n_arr = np.arange(1, n_modes + 1)
    CL = np.pi * AR * An[0] # lift only depends on A1
    CDi = np.pi * AR * np.sum(n_arr * An**2)

# Oswald span efficiency 
    if CDi > 0:
        e = CL**2 / (np.pi * AR * CDi) # Oswald span efficiency
    else: 
        e = 1.0

# compute the induced angle of attack at the span stations
    alpha_i_rad = np.zeros_like(theta_k)
    th = theta_k[1:-1] # skip the endpoints as the lift is zero there

# loop for each span station 
    for n in range(1, n_modes + 1): 
        alpha_i_rad[1:-1] += n * An[n - 1] * np.sin(n * th) / np.sin(th)

    alpha_i_deg = np.degrees(alpha_i_rad) # radians to degrees

    return CL, CDi, e, alpha_i_deg, An

if __name__ == "__main__": 
    Cl_target = 0.5 
    p = 2 
    AR = b/c 

    theta_k, y_stations = generated_morphed_naca4412(n_points=101)
    gamma_y, Cl_2d = calculate_circulation(Cl_target, y_stations, p, vinf, b, S, c)

    Cl_interp, Cd_interp = load_aero_tables()

    CL, CDi, e, alpha_i_deg, An = compute_llt_from_gamma(gamma_y, theta_k, vinf, b, AR, n_modes=31)

    print(np.trapezoid(Cl_2d * c, x=y_stations) / S) # integrates the 101 local 2d lift coefficients to get back to the original 3D target lift coefficient 
    print(y_stations[0], y_stations[50], y_stations[-1]) # verifies that the spanwise positions are correct
    print("min Cl_2d:", Cl_2d.min(), "center Cl_2d:", Cl_2d[50], "max Cl_2d:", Cl_2d.max())

    print(Cl_interp([[-0.05, 4.0]]))
    print(Cd_interp([[0.0, 4.0]]))

    print(CL)
    print(e)
    print(alpha_i_deg[1])
    print(alpha_i_deg[50])
    print(alpha_i_deg[-2])