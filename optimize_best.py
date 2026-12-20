import numpy as np
import math
from scipy.optimize import least_squares, differential_evolution, basinhopping
from scipy.spatial.transform import Rotation as R

# Import from the original module
from Toroidal_Orbits import (
    generateEqAreaEllipse, 
    generateOrbitCrossSection, 
    hull_circle_diff,
    fit_desired_circle
)

def find_best_solution(out_radius, ellipse_divs=100, verbose=False):
    '''
    Find the best solution using a multi-strategy approach.
    
    Strategy:
    1. Original optimizer with physics-based guess (baseline)
    2. Differential evolution with focused search around expected solution region
    
    Returns the best solution found across all methods.
    '''
    
    if verbose:
        print(f"Finding best solution for outer_radius = {out_radius}")
    
    # Physics-based initial guess (same as original)
    start_ang = np.arcsin(out_radius) if out_radius < 1 else np.arcsin(1)
    
    # Method 1: Original optimizer
    original_result = fit_desired_circle(out_radius, start_ang=start_ang, ellipse_divs=ellipse_divs)
    
    original_ellipse = generateEqAreaEllipse(original_result[0], original_result[1], divs=ellipse_divs)
    original_cross_section = generateOrbitCrossSection(original_ellipse, original_result[2])
    original_error = hull_circle_diff(original_cross_section, out_radius)
    
    if verbose:
        print(f"  1. Original optimizer: error = {original_error:.6e}")
    
    # Method 2: Differential evolution with focused search
    # Compute reasonable bounds that scale with outer_radius but stay valid
    
    # Target region is around the physics-based guess
    target_minor = out_radius * 0.95
    target_major = out_radius * 1.05
    
    # Define bounds relative to target, ensuring they're always valid
    minor_range_factor = 0.8
    major_range_factor = 0.9
    
    # Make sure major radius bounds are always valid
    if out_radius < 0.3:
        # For very small outer_radii, use absolute bounds since physics-based guess is near (1,1)
        minor_lower, minor_upper = 0.5, 1.2
        major_lower, major_upper = 1.0, 1.5
    else:
        minor_lower = max(0.5, out_radius * minor_range_factor)
        minor_upper = min(minor_lower + 1.0, 2.0)
        major_lower = max(1.0, out_radius * major_range_factor)
        major_upper = min(major_lower + 1.0, 2.0)
    
    # Angle bounds - ensure upper >= lower and don't exceed pi/4 range
    base_angle = np.arcsin(min(out_radius, 1.0))
    angle_range = min(0.3, abs(base_angle - np.pi/4) + 0.1)  # Don't exceed pi/4 range
    angle_lower = max(0.0, base_angle - angle_range)
    angle_upper = min(np.pi/4, base_angle + angle_range)
    
    bounds = (
        (minor_lower, minor_upper),
        (major_lower, major_upper),
        (angle_lower, angle_upper)
    )
    
    if verbose:
        print(f"  Bounds for DE: {bounds}")
    
    def objective(u):
        min_rad = np.clip(u[0], bounds[0][0], bounds[0][1])
        major_rad = np.clip(u[1], bounds[1][0], bounds[1][1])
        ang = np.clip(u[2], bounds[2][0], bounds[2][1])
        
        # Ensure major >= minor for valid ellipse
        if major_rad < min_rad:
            return float('inf')
        
        gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        return hull_circle_diff(gen_cross_section, out_radius)
    
    # Run DE with focused search
    de_result = differential_evolution(
        objective, 
        bounds, 
        maxiter=500, 
        popsize=15, 
        seed=42,
        polish=True,
        tol=1e-9,
        disp=False,
        updating='deferred'
    )
    
    de_ellipse = generateEqAreaEllipse(de_result.x[0], de_result.x[1], divs=ellipse_divs)
    de_cross_section = generateOrbitCrossSection(de_ellipse, de_result.x[2])
    de_error = hull_circle_diff(de_cross_section, out_radius)
    
    if verbose:
        print(f"  2. Differential evolution: error = {de_error:.6e}")
    
    # Compare and return the best solution
    original_params = original_result
    de_params = de_result.x
    
    if de_error < original_error:
        best_params = de_params
        best_method = 'differential_evolution'
        best_error = de_error
    else:
        best_params = original_params
        best_method = 'original'
        best_error = original_error
    
    return best_params, best_error

def optimize_torus_v3(out_radius, ellipse_divs=100, method='best', verbose=False):
    '''
    Main optimization function with multiple strategies.
    
    Methods:
    - 'best': tries all methods and returns the best (recommended)
    - 'fast': uses only original optimizer
    
    Returns dict with orbit parameters and error metrics
    '''
    
    if method == 'fast':
        result = fit_desired_circle(out_radius, start_ang=np.arcsin(min(out_radius, 1.0)), ellipse_divs=ellipse_divs)
        
        focal_dist = math.sqrt(result[1]**2 - result[0]**2)
        apoapsis = result[1] + focal_dist
        periapsis = result[1] - focal_dist
        eccentricity = math.sqrt(1 - result[0]**2 / result[1]**2)
        
        gen_ellipse = generateEqAreaEllipse(result[0], result[1], divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, result[2])
        error = hull_circle_diff(gen_cross_section, out_radius)
        
        return {
            'minor radius': result[0],
            'major radius': result[1],
            'inclination': result[2],
            'apoapsis': apoapsis,
            'periapsis': periapsis,
            'eccentricity': eccentricity,
            'error': error,
            'method_used': 'original'
        }
    
    elif method == 'best':
        # Use all methods and return the best
        result_params, error = find_best_solution(out_radius, ellipse_divs=ellipse_divs, verbose=verbose)
        
        focal_dist = math.sqrt(result_params[1]**2 - result_params[0]**2)
        apoapsis = result_params[1] + focal_dist
        periapsis = result_params[1] - focal_dist
        eccentricity = math.sqrt(1 - result_params[0]**2 / result_params[1]**2)
        
        return {
            'minor radius': result_params[0],
            'major radius': result_params[1],
            'inclination': result_params[2],
            'apoapsis': apoapsis,
            'periapsis': periapsis,
            'eccentricity': eccentricity,
            'error': error,
            'method_used': 'best'
        }
    
    else:
        raise ValueError(f"Unknown method: {method}")

# Test the improved optimizer
if __name__ == "__main__":
    from Toroidal_Orbits import fit_desired_circle as original_fit
    
    test_radii = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
    
    for r in test_radii:
        print(f"\n{'='*60}")
        print(f"Testing outer_radius = {r}")
        print('='*60)
        
        # Original method
        orig_params = original_fit(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
        orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
        orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
        orig_error = hull_circle_diff(orig_cross_section, r)
        
        # Best method (all strategies)
        best_result = optimize_torus_v3(r, method='best', verbose=True)
        
        print(f"\nComparison:")
        print(f"  Original error: {orig_error:.6e}")
        print(f"  Best method error: {best_result['error']:.6e}")
        
        if best_result['error'] < orig_error:
            improvement = (1 - best_result['error']/orig_error) * 100
            print(f"  IMPROVEMENT: {improvement:.2f}%")
        else:
            print(f"  Note: Original is already good (no improvement)")
        
        print(f"\nBest solution parameters:")
        for k, v in best_result.items():
            if k not in ['error', 'method_used']:
                print(f"  {k}: {v:.6f}")
