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

def find_global_minimum(out_radius, ellipse_divs=100, verbose=False):
    '''
    Find the global minimum using multiple strategies:
    
    1. Original optimizer with physics-based guess (baseline - usually very good)
    2. Multiple random restarts around different regions
    3. Basin-hopping to escape local minima near promising solutions
    
    Strategy: Try many different starting points and keep the best result.
    '''
    
    if verbose:
        print(f"Finding global minimum for outer_radius = {out_radius}")
    
    # Physics-based initial guess (same as original)
    start_ang = np.arcsin(out_radius) if out_radius < 1 else np.arcsin(1)
    
    results = []
    
    # Method 1: Original optimizer with physics-based guess (baseline)
    try:
        original_result = fit_desired_circle(out_radius, start_ang=start_ang, ellipse_divs=ellipse_divs)
        
        original_ellipse = generateEqAreaEllipse(original_result[0], original_result[1], divs=ellipse_divs)
        original_cross_section = generateOrbitCrossSection(original_ellipse, original_result[2])
        original_error = hull_circle_diff(original_cross_section, out_radius)
        
        results.append({
            'params': original_result,
            'error': original_error,
            'method': 'original',
            'ellipse': original_ellipse,
            'cross_section': original_cross_section
        })
        
        if verbose:
            print(f"  1. Original optimizer: error = {original_error:.6e}")
    except Exception as e:
        if verbose:
            print(f"  1. Original optimizer failed: {e}")
    
    # Method 2: Multiple random restarts around different regions of parameter space
    np.random.seed(42)
    n_restarts = 10
    
    for i in range(n_restarts):
        # Create varied starting points in different regions
        if i < 3:
            # Around the physics-based guess (where original optimizer starts)
            restart_minor = out_radius * (0.9 + np.random.uniform(-0.1, 0.1))
            restart_major = out_radius * (1.05 + np.random.uniform(-0.1, 0.1))
        elif i < 6:
            # Around the expected solution region (near unit circle)
            restart_minor = 0.9 + np.random.uniform(-0.2, 0.2)
            restart_major = 1.1 + np.random.uniform(-0.2, 0.2)
        else:
            # Explore broader regions
            restart_minor = np.random.uniform(0.5, 1.4)
            restart_major = np.random.uniform(1.0, 1.8)
        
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
            
        except Exception as e:
            if verbose and i == 0:  # Only print first failure
                print(f"  Restart #{i} failed: {e}")
    
    if verbose and len(results) > 1:
        print(f"  Completed {len(results)} restart attempts")
    
    # Method 3: Basin-hopping near the best solution found so far (if we have one)
    if results and len(results) > 0:
        best_so_far = min(results, key=lambda x: x['error'])
        
        try:
            bh_result = basinhopping(
                lambda u: _basin_objective(u, out_radius, ellipse_divs),
                [best_so_far['params'][0], best_so_far['params'][1], start_ang],
                n_iter=30,
                min_step=0.05 * out_radius,
                maxiter=15,
                seed=42,
                disp=False
            )
            
            bh_ellipse = generateEqAreaEllipse(bh_result.x[0], bh_result.x[1], divs=ellipse_divs)
            bh_cross_section = generateOrbitCrossSection(bh_ellipse, bh_result.x[2])
            bh_error = hull_circle_diff(bh_cross_section, out_radius)
            
            results.append({
                'params': bh_result.x,
                'error': bh_error,
                'method': 'basin_hopping',
                'ellipse': bh_ellipse,
                'cross_section': bh_cross_section
            })
            
            if verbose:
                print(f"  3. Basin-hopping: error = {bh_error:.6e}")
        except Exception as e:
            if verbose:
                print(f"  Basin-hopping failed: {e}")
    
    # Find the best result (only consider valid non-NaN results)
    valid_results = [r for r in results if not np.isnan(r['error']) and r['error'] > 0]
    
    if not valid_results:
        raise ValueError("Could not find any valid solution")
    
    best_idx = np.argmin([r['error'] for r in valid_results])
    best_result = valid_results[best_idx]
    
    if verbose:
        print(f"\n  Best solution found: {best_result['method']} with error = {best_result['error']:.6e}")
    
    return best_result['params'], best_result['error']

def _basin_objective(u, out_radius, ellipse_divs):
    '''Objective function for basin-hopping (same as original loss)'''
    min_rad = np.clip(u[0], 0.01, 2.0)
    major_rad = np.clip(u[1], 1.01, 2.0)
    ang = np.clip(u[2], 0, np.pi/2)
    
    # Ensure major >= minor for valid ellipse
    if major_rad < min_rad:
        return float('inf')
    
    gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
    gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
    return hull_circle_diff(gen_cross_section, out_radius)

def optimize_torus_final(out_radius, ellipse_divs=100, method='global', verbose=False):
    '''
    Main optimization function - uses multiple strategies to find global minimum.
    
    Methods:
    - 'global': tries all strategies (recommended for best results)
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
    
    elif method == 'global':
        # Use all strategies and return the best
        result_params, error = find_global_minimum(out_radius, ellipse_divs=ellipse_divs, verbose=verbose)
        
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
            'method_used': 'global'
        }
    
    else:
        raise ValueError(f"Unknown method: {method}")

# Test the final optimizer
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
        
        # Global method (all strategies)
        global_result = optimize_torus_final(r, method='global', verbose=True)
        
        print(f"\nComparison:")
        print(f"  Original error: {orig_error:.6e}")
        print(f"  Global method error: {global_result['error']:.6e}")
        
        if global_result['error'] < orig_error:
            improvement = (1 - global_result['error']/orig_error) * 100
            print(f"  IMPROVEMENT: {improvement:.2f}%")
        else:
            print(f"  Note: Original is already good (no improvement)")
        
        print(f"\nBest solution parameters:")
        for k, v in global_result.items():
            if k not in ['error', 'method_used']:
                print(f"  {k}: {v:.6f}")
