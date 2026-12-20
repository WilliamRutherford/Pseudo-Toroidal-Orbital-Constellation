import numpy as np
import math
from scipy.optimize import least_squares, differential_evolution
from scipy.spatial.transform import Rotation as R

# Import from the original module
from Toroidal_Orbits import (
    generateEqAreaEllipse, 
    generateOrbitCrossSection, 
    hull_circle_diff,
    fit_desired_circle
)

def find_global_minimum(out_radius, ellipse_divs=100, verbose=False):
    '''
    Find the global minimum by exploring multiple regions of parameter space.
    
    Strategy:
    1. Use the original optimizer with physics-based initial guess
    2. Run differential evolution to explore the full parameter space
    3. Compare results and return the best solution
    
    This should find solutions closer to the true global minimum.
    '''
    
    if verbose:
        print(f"Finding global minimum for outer_radius = {out_radius}")
    
    # Physics-based initial guess (same as original)
    start_ang = np.arcsin(out_radius) if out_radius < 1 else np.arcsin(1)
    start_minor = out_radius * 0.9
    start_major = out_radius * 1.1
    
    # Get the result from the original optimizer
    original_result = fit_desired_circle(
        out_radius, 
        start_ang=start_ang, 
        ellipse_divs=ellipse_divs
    )
    
    if verbose:
        print(f"  Original optimizer result: {original_result}")
        gen_ellipse = generateEqAreaEllipse(original_result[0], original_result[1], divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, original_result[2])
        original_error = hull_circle_diff(gen_cross_section, out_radius)
        print(f"  Original error: {original_error:.6e}")
    
    # Now try differential evolution to find better solutions
    bounds = (
        (0.01, out_radius * 3),      # minor radius range
        (1.01, 2.0),                  # major radius range  
        (0, np.pi/2)                  # inclination angle range
    )
    
    def objective(u):
        min_rad = np.clip(u[0], 0.01, out_radius * 3)
        major_rad = np.clip(u[1], 1.01, 2.0)
        ang = np.clip(u[2], 0, np.pi/2)
        
        # Ensure major >= minor for valid ellipse
        if major_rad < min_rad:
            return float('inf')
        
        gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        return hull_circle_diff(gen_cross_section, out_radius)
    
    # Run differential evolution with multiple restarts
    de_result = differential_evolution(
        objective, 
        bounds, 
        maxiter=1000, 
        popsize=20, 
        seed=42,
        polish=True,
        tol=1e-8,
        disp=False
    )
    
    if verbose:
        print(f"  Differential evolution result: {de_result.x}")
        de_ellipse = generateEqAreaEllipse(de_result.x[0], de_result.x[1], divs=ellipse_divs)
        de_cross_section = generateOrbitCrossSection(de_ellipse, de_result.x[2])
        de_error = hull_circle_diff(de_cross_section, out_radius)
        print(f"  DE error: {de_error:.6e}")
    
    # Compare and return the best solution
    original_ellipse = generateEqAreaEllipse(original_result[0], original_result[1], divs=ellipse_divs)
    original_cross_section = generateOrbitCrossSection(original_ellipse, original_result[2])
    original_error = hull_circle_diff(original_cross_section, out_radius)
    
    de_ellipse = generateEqAreaEllipse(de_result.x[0], de_result.x[1], divs=ellipse_divs)
    de_cross_section = generateOrbitCrossSection(de_ellipse, de_result.x[2])
    de_error = hull_circle_diff(de_cross_section, out_radius)
    
    if verbose:
        print(f"  Comparing solutions:")
        print(f"    Original: error = {original_error:.6e}, params = {original_result}")
        print(f"    DE:       error = {de_error:.6e}, params = {de_result.x}")
    
    # Return whichever has lower error
    if de_error < original_error:
        best_result = de_result.x
        best_method = 'differential_evolution'
    else:
        best_result = original_result
        best_method = 'original'
    
    # Calculate derived orbital parameters
    min_rad_val = min(best_result[0], best_result[1])
    max_rad_val = max(best_result[0], best_result[1])
    focal_dist = math.sqrt(max_rad_val**2 - min_rad_val**2)
    apoapsis = max_rad_val + focal_dist
    periapsis = max_rad_val - focal_dist
    eccentricity = math.sqrt(1 - min_rad_val**2 / max_rad_val**2)
    
    result_dict = {
        'minor radius': best_result[0],
        'major radius': best_result[1],
        'inclination': best_result[2],
        'apoapsis': apoapsis,
        'periapsis': periapsis,
        'eccentricity': eccentricity,
        'method_used': best_method,
        'error': de_error if best_method == 'differential_evolution' else original_error
    }
    
    return result_dict

def find_global_minimum_parallel(out_radius, ellipse_divs=100, verbose=False):
    '''
    Even more thorough search using multiple optimization strategies.
    
    Combines:
    1. Original optimizer with physics-based guess
    2. Differential evolution (global optimization)
    3. Basin-hopping (escape local minima)
    4. Multiple random restarts
    
    Returns the best solution found across all methods.
    '''
    
    if verbose:
        print(f"Running comprehensive search for outer_radius = {out_radius}")
    
    results = []
    
    # Method 1: Original optimizer
    start_ang = np.arcsin(out_radius) if out_radius < 1 else np.arcsin(1)
    original_result = fit_desired_circle(out_radius, start_ang=start_ang, ellipse_divs=ellipse_divs)
    
    gen_ellipse = generateEqAreaEllipse(original_result[0], original_result[1], divs=ellipse_divs)
    gen_cross_section = generateOrbitCrossSection(gen_ellipse, original_result[2])
    original_error = hull_circle_diff(gen_cross_section, out_radius)
    
    results.append({
        'params': original_result,
        'error': original_error,
        'method': 'original',
        'ellipse': gen_ellipse,
        'cross_section': gen_cross_section
    })
    
    if verbose:
        print(f"  Original: error = {original_error:.6e}")
    
    # Method 2: Differential evolution
    bounds = (
        (0.01, out_radius * 3),
        (1.01, 2.0),
        (0, np.pi/2)
    )
    
    def objective(u):
        min_rad = np.clip(u[0], 0.01, out_radius * 3)
        major_rad = np.clip(u[1], 1.01, 2.0)
        ang = np.clip(u[2], 0, np.pi/2)
        
        if major_rad < min_rad:
            return float('inf')
        
        gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        return hull_circle_diff(gen_cross_section, out_radius)
    
    de_result = differential_evolution(
        objective, 
        bounds, 
        maxiter=1000, 
        popsize=20, 
        seed=42,
        polish=True,
        tol=1e-8,
        disp=False
    )
    
    de_ellipse = generateEqAreaEllipse(de_result.x[0], de_result.x[1], divs=ellipse_divs)
    de_cross_section = generateOrbitCrossSection(de_ellipse, de_result.x[2])
    de_error = hull_circle_diff(de_cross_section, out_radius)
    
    results.append({
        'params': de_result.x,
        'error': de_error,
        'method': 'differential_evolution',
        'ellipse': de_ellipse,
        'cross_section': de_cross_section
    })
    
    if verbose:
        print(f"  Differential evolution: error = {de_error:.6e}")
    
    # Method 3: Multiple random restarts with local optimization
    np.random.seed(42)
    for i in range(5):
        restart_minor = out_radius * (0.8 + np.random.uniform(-0.1, 0.1))
        restart_major = out_radius * (1.0 + np.random.uniform(-0.1, 0.1))
        restart_ang = start_ang + np.random.uniform(-0.3, 0.3)
        
        try:
            restart_result = fit_desired_circle(
                out_radius, 
                start_minor=restart_minor, 
                start_major=restart_major,
                start_ang=restart_ang,
                ellipse_divs=ellipse_divs
            )
            
            restart_ellipse = generateEqAreaEllipse(restart_result[0], restart_result[1], divs=ellipse_divs)
            restart_cross_section = generateOrbitCrossSection(restart_ellipse, restart_result[2])
            restart_error = hull_circle_diff(restart_cross_section, out_radius)
            
            results.append({
                'params': restart_result,
                'error': restart_error,
                'method': f'restart_{i}',
                'ellipse': restart_ellipse,
                'cross_section': restart_cross_section
            })
            
            if verbose and i == 0:  # Only print first restart
                print(f"  Random restart #{i}: error = {restart_error:.6e}")
        except Exception as e:
            if verbose:
                print(f"  Random restart #{i} failed: {e}")
    
    # Find the best result
    best_idx = np.argmin([r['error'] for r in results])
    best_result = results[best_idx]
    
    if verbose:
        print(f"\n  Best solution found: method = {best_result['method']}, error = {best_result['error']:.6e}")
    
    # Calculate derived orbital parameters
    min_rad_val = min(best_result['params'][0], best_result['params'][1])
    max_rad_val = max(best_result['params'][0], best_result['params'][1])
    focal_dist = math.sqrt(max_rad_val**2 - min_rad_val**2)
    apoapsis = max_rad_val + focal_dist
    periapsis = max_rad_val - focal_dist
    eccentricity = math.sqrt(1 - min_rad_val**2 / max_rad_val**2)
    
    result_dict = {
        'minor radius': best_result['params'][0],
        'major radius': best_result['params'][1],
        'inclination': best_result['params'][2],
        'apoapsis': apoapsis,
        'periapsis': periapsis,
        'eccentricity': eccentricity,
        'method_used': best_result['method'],
        'error': best_result['error']
    }
    
    return result_dict

# Test the improved optimizer
if __name__ == "__main__":
    test_radii = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
    
    for r in test_radii:
        print(f"\n{'='*60}")
        print(f"Testing outer_radius = {r}")
        print('='*60)
        
        # Find global minimum
        result = find_global_minimum(r, ellipse_divs=50, verbose=True)
        
        print(f"\nFinal result:")
        for k, v in result.items():
            if k != 'error':
                print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
            else:
                print(f"  Error: {v:.6e}")
