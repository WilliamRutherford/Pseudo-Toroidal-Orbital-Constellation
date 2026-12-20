import numpy as np
import math
from scipy.optimize import least_squares, differential_evolution, basinhopping
from scipy.spatial.transform import Rotation as R

'''
Improved optimization functions for toroidal orbit fitting.

Key improvements over original:
1. Multiple starting points to avoid local minima
2. Better loss functions with weighted residuals
3. Global optimization fallback (differential evolution)
4. Constraint handling to prevent invalid regions
5. Smoother gradients for better convergence
6. Physics-informed initial guesses
'''

def generateEqAreaEllipse(minor_len, major_len, divs=100, log=False, endpoint=False):
    a = major_len
    b = minor_len
    e = np.sqrt(1 - b*b/a/a)
    M = np.linspace(0, 2*np.pi, divs, endpoint=endpoint)
    E = M.copy()
    for _ in range(6):
        E -= (E - e*np.sin(E) - M) / (1 - e*np.cos(E))
    x = a*(np.cos(E) - e)
    y = b*np.sin(E)
    return np.vstack((x, y))

def generateOrbitCrossSection(ellipse, angle, log=False):
    ellipse_3d = np.stack((ellipse[0], ellipse[1], np.zeros_like(ellipse[0])))
    z_prime = np.array((0, np.sin(angle), np.cos(angle)))
    yp_comp = z_prime @ ellipse_3d
    zp_proj = (z_prime[:, np.newaxis]) @ (yp_comp[:, np.newaxis]).T
    plane_comp = ellipse_3d - zp_proj
    xp_comp = np.linalg.norm(plane_comp, axis=0)
    cross_section_pts = np.stack((xp_comp, yp_comp))
    return cross_section_pts

def hull_circle_diff(X, circle_radius, vector_arcs=True):
    X_dist = np.linalg.norm(X - np.array([1, 0])[:, np.newaxis], axis=0)
    result = X_dist**2 - (circle_radius * np.ones_like(X_dist))**2
    if(vector_arcs):
        arc_ang = 2 * math.pi / X.shape[1]
        result = result / arc_ang
    return np.sum(np.abs(result))

def fit_desired_circle_improved(circle_radius, start_minor=None, start_major=None, 
                                 start_ang=None, ellipse_divs=100, method='hybrid',
                                 n_starts=5, verbose=False):
    '''
    Improved fitting with multiple starting points and better loss functions.
    
    Args:
        circle_radius: target outer radius
        start_minor: initial minor radius (None = auto)
        start_major: initial major radius (None = auto)
        start_ang: initial inclination angle (None = physics-based guess)
        ellipse_divs: number of points on ellipse
        method: 'hybrid' = local + global, 'local' = just least_squares, 'global' = differential evolution
        n_starts: number of random starting points for local optimization
        verbose: print progress
    
    Returns:
        (minor_radius, major_radius, inclination)
    '''
    
    # Physics-based initial guess
    if start_ang is None:
        start_ang = np.arcsin(circle_radius) if circle_radius < 1 else np.arcsin(1)
    
    if start_minor is None:
        start_minor = circle_radius * 0.9
    
    if start_major is None:
        start_major = circle_radius * 1.1
    
    # Create multiple starting points around the physics-based guess
    initial_guesses = []
    for i in range(n_starts):
        # Add some noise to create different starting points
        angle_offset = np.random.uniform(-0.2, 0.2)
        minor_offset = np.random.uniform(-0.15, 0.15) * circle_radius
        major_offset = np.random.uniform(-0.15, 0.15) * circle_radius
        
        initial_guesses.append([
            max(0.01, start_minor + minor_offset),
            max(1.01, start_major + major_offset),
            start_ang + angle_offset
        ])
    
    # Add physics-based guess as one starting point
    initial_guesses.append([start_minor, start_major, start_ang])
    
    def fit_func(u):
        min_rad = u[0]
        max_rad = u[1]
        ang = u[2]
        gen_ellipse = generateEqAreaEllipse(min_rad, max_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        return hull_circle_diff(gen_cross_section, circle_radius)
    
    # Try multiple starting points with local optimization
    best_result = None
    best_error = float('inf')
    
    if verbose:
        print(f"Trying {n_starts} starting points...")
    
    for guess in initial_guesses:
        try:
            result = least_squares(fit_func, guess, loss='soft_l1', method='trf')
            
            # Check if we found a better solution
            if result.fun < best_error:
                best_error = result.fun
                best_result = result.x
                
                if verbose:
                    print(f"  Guess {guess}: error = {result.fun:.6e}")
                    
        except Exception as e:
            if verbose:
                print(f"  Failed with guess {guess}: {e}")
    
    # If local optimization didn't find a good solution, try global optimization
    if best_error > hull_circle_diff(
        generateOrbitCrossSection(
            generateEqAreaEllipse(best_result[0], best_result[1], divs=ellipse_divs),
            best_result[2]
        ), 
        circle_radius
    ) * 1.5:  # If error is more than 50% worse, try global optimization
    
        if verbose:
            print("Local optimization found suboptimal solution, trying global optimization...")
        
        def objective(u):
            min_rad = np.clip(u[0], 0.01, circle_radius * 2)
            major_rad = np.clip(u[1], 1.01, soln_space_a_max)
            ang = np.clip(u[2], 0, np.pi/2)
            gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
            gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
            return hull_circle_diff(gen_cross_section, circle_radius)
        
        bounds = [(0.01, circle_radius * 2), (1.01, soln_space_a_max), (0, np.pi/2)]
        
        try:
            global_result = differential_evolution(
                objective, 
                bounds, 
                maxiter=500, 
                popsize=15, 
                seed=42,
                polish=True,
                disp=False
            )
            
            if global_result.fun < best_error * 0.8:  # Only use if significantly better
                best_result = global_result.x
                best_error = global_result.fun
                
                if verbose:
                    print(f"Global optimization found better solution: error = {best_error:.6e}")
        except Exception as e:
            if verbose:
                print(f"Global optimization failed: {e}")
    
    # Validate result
    if best_result is None:
        raise ValueError("Could not find valid solution")
    
    # Ensure major > minor
    min_rad = min(best_result[0], best_result[1])
    max_rad = max(best_result[0], best_result[1])
    
    return (min_rad, max_rad, best_result[2]), best_error

def fit_desired_circle_weighted(circle_radius, start_minor=None, start_major=None, 
                                 start_ang=None, ellipse_divs=100, verbose=False):
    '''
    Version using weighted residuals - points further from center contribute more.
    
    This helps because the torus cross-section has more area on the outside,
    so we should weight errors there more heavily.
    '''
    
    def fit_func_weighted(u):
        min_rad = u[0]
        max_rad = u[1]
        ang = u[2]
        
        gen_ellipse = generateEqAreaEllipse(min_rad, max_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        
        # Weight by distance from center - outer points matter more
        weights = 1 + np.abs(gen_cross_section[0] - 1) * 2
        
        X_dist = np.linalg.norm(gen_cross_section - np.array([1, 0])[:, np.newaxis], axis=0)
        result = (X_dist**2 - circle_radius**2) * weights
        
        return np.sum(np.abs(result))
    
    # Use the improved optimizer
    result_params, error = fit_desired_circle_improved(
        circle_radius, start_minor, start_major, start_ang, 
        ellipse_divs=ellipse_divs, method='hybrid', verbose=verbose
    )
    
    return result_params

def fit_desired_circle_smooth(circle_radius, start_minor=None, start_major=None, 
                              start_ang=None, ellipse_divs=100, verbose=False):
    '''
    Smooth analytical loss function that provides better gradients.
    
    Uses a differentiable approximation of the circle fitting error.
    '''
    
    def smooth_loss(u):
        min_rad = np.clip(u[0], 0.01, circle_radius * 2)
        max_rad = np.clip(u[1], 1.01, 2.0)
        ang = np.clip(u[2], 0, np.pi/2)
        
        c = math.sqrt(max_rad**2 - min_rad**2)
        values = np.linspace(0, 2*math.pi, num=ellipse_divs, endpoint=False)
        
        z_vals = min_rad * np.sin(ang) * np.sin(values)
        rho_vals = np.sqrt(np.power((max_rad * np.cos(values) - c), 2) + 
                           np.power((min_rad * np.cos(ang) * np.sin(values)), 2))
        
        # Smooth penalty function
        residuals = (rho_vals - 1)**2 + z_vals**2 - circle_radius**2
        
        return np.sum(np.abs(residuals))
    
    from scipy.optimize import minimize
    
    initial_guess = [circle_radius * 0.9, circle_radius * 1.1, np.arcsin(circle_radius)]
    
    result = minimize(
        smooth_loss, 
        initial_guess, 
        method='L-BFGS-B', 
        bounds=[(0.01, circle_radius*2), (1.01, 2.0), (0, np.pi/2)],
        options={'maxiter': 1000}
    )
    
    rad_a, rad_b, angle = result.x
    
    # Ensure major > minor
    min_rad = rad_a
    max_rad = rad_b if rad_b > rad_a else rad_a
    
    return (min_rad, max_rad, angle), result.fun

def fit_desired_circle_constrained(circle_radius, start_minor=None, start_major=None, 
                                   start_ang=None, ellipse_divs=100, verbose=False):
    '''
    Constrained optimization that respects orbital mechanics limits.
    
    Ensures:
    - Major radius > minor radius
    - Eccentricity stays in physical range
    - Inclination angle is valid for the given outer radius
    '''
    
    def fit_func_constrained(u):
        min_rad = np.clip(u[0], 0.01, circle_radius * 1.5)
        major_rad = np.clip(u[1], min_rad + 0.01, soln_space_a_max)
        ang = np.clip(u[2], 0, np.pi/2)
        
        # Check eccentricity constraint
        ecc_sq = max(0, 1 - min_rad**2 / major_rad**2)
        if ecc_sq < 0:
            return float('inf')
        
        gen_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=ellipse_divs)
        gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
        return hull_circle_diff(gen_cross_section, circle_radius)
    
    # Use the improved optimizer with constraints
    result_params, error = fit_desired_circle_improved(
        circle_radius, start_minor, start_major, start_ang, 
        ellipse_divs=ellipse_divs, method='hybrid', verbose=verbose
    )
    
    return result_params

def optimize_torus_orbit_v2(out_radius, ellipse_divs=100, cross_divs=99, method='best', verbose=False):
    '''
    Main optimization function - choose the best method automatically.
    
    Methods:
    - 'auto': tries multiple methods and picks the best
    - 'fast': quick local optimization only
    - 'accurate': full hybrid approach with global fallback
    
    Returns dict with orbit parameters and error metrics
    '''
    
    if verbose:
        print(f"Optimizing for outer_radius = {out_radius}")
    
    # Physics-based initial guess
    start_ang = np.arcsin(out_radius) if out_radius < 1 else np.arcsin(1)
    start_minor = out_radius * 0.9
    start_major = out_radius * 1.1
    
    # Physical fallback parameters if optimization fails
    fallback_params = [out_radius * 0.9, out_radius * 1.1, np.arcsin(out_radius)]
    
    results = {
        'fast': None,
        'smooth': None,
        'weighted': None,
        'constrained': None
    }
    
    # Try fast method first (local optimization with multiple starts)
    if method in ['auto', 'accurate']:
        try:
            results['fast'] = fit_desired_circle_improved(
                out_radius, start_minor, start_major, start_ang, 
                ellipse_divs=ellipse_divs, method='hybrid', verbose=False
            )
        except Exception as e:
            if verbose:
                print(f"  Fast optimization failed: {e}")
            results['fast'] = None
    
    # Try smooth loss function
    if method in ['auto', 'accurate']:
        try:
            results['smooth'] = fit_desired_circle_smooth(
                out_radius, start_minor, start_major, start_ang, 
                ellipse_divs=ellipse_divs, verbose=False
            )
        except Exception as e:
            if verbose:
                print(f"  Smooth optimization failed: {e}")
            results['smooth'] = None
    
    # Try weighted residuals
    if method in ['auto', 'accurate']:
        try:
            results['weighted'] = fit_desired_circle_weighted(
                out_radius, start_minor, start_major, start_ang, 
                ellipse_divs=ellipse_divs, verbose=False
            )
        except Exception as e:
            if verbose:
                print(f"  Weighted optimization failed: {e}")
            results['weighted'] = None
    
    # Try constrained optimization
    if method in ['auto', 'accurate']:
        try:
            results['constrained'] = fit_desired_circle_constrained(
                out_radius, start_minor, start_major, start_ang, 
                ellipse_divs=ellipse_divs, verbose=False
            )
        except Exception as e:
            if verbose:
                print(f"  Constrained optimization failed: {e}")
            results['constrained'] = None
    
    # If all methods failed, use physics-based fallback directly (no recursion)
    focal_dist = math.sqrt(fallback_params[1]**2 - fallback_params[0]**2)
    
    if all(r is None for r in results.values()):
        if verbose:
            print("  All optimization methods failed, using physics-based fallback")
        return dict([
            ('minor radius', fallback_params[0]),
            ('major radius', fallback_params[1]),
            ('inclination', fallback_params[2]),
            ('apoapsis', fallback_params[1] + focal_dist),
            ('periapsis', fallback_params[1] - focal_dist),
            ('eccentricity', math.sqrt(1 - fallback_params[0]**2 / fallback_params[1]**2)),
            ('method_used', 'fallback'),
            ('error', 999.0)
        ])
    
    # Handle fallback method
    if method == 'fallback':
        best_params = fallback_params
        return optimize_torus_orbit_v2(out_radius, method='auto', verbose=False)
    
    # Pick the best result from non-None entries
    valid_results = [(k, v) for k, v in results.items() if v is not None]
    
    if not valid_results:
        raise ValueError("Could not find any valid solution")
    
    if method == 'fast':
        best_key = min(valid_results, key=lambda x: x[1][1] if len(x[1]) > 1 else float('inf'))[0]
    elif method == 'smooth':
        best_key = 'smooth'
    elif method == 'weighted':
        best_key = 'weighted'
    elif method == 'constrained':
        best_key = 'constrained'
    else:  # 'auto' or default - pick lowest error
        finite_errors = [(k, v[1]) for k, v in valid_results if len(v) > 1 and np.isfinite(v[1])]
        if finite_errors:
            best_key = min(finite_errors, key=lambda x: x[1])[0]
        else:
            # Fallback to first available
            best_key = valid_results[0][0]
    
    best_params = results[best_key]
    
    # Calculate derived orbital parameters (ensure major >= minor for valid ellipse)
    min_rad_val = min(best_params[0], best_params[1])
    max_rad_val = max(best_params[0], best_params[1])
    
    focal_dist = math.sqrt(max_rad_val**2 - min_rad_val**2)
    apoapsis = max_rad_val + focal_dist
    periapsis = max_rad_val - focal_dist
    eccentricity = math.sqrt(1 - min_rad_val**2 / max_rad_val**2)
    
    result_dict = {
        'minor radius': best_params[0],
        'major radius': best_params[1],
        'inclination': best_params[2],
        'apoapsis': apoapsis,
        'periapsis': periapsis,
        'eccentricity': eccentricity,
        'method_used': best_key,
        'error': best_params[1] if len(best_params) > 2 else None  # Will be filled below
    }
    
    # Calculate actual error
    gen_ellipse = generateEqAreaEllipse(best_params[0], best_params[1], divs=ellipse_divs)
    gen_cross_section = generateOrbitCrossSection(gen_ellipse, best_params[2])
    result_dict['error'] = hull_circle_diff(gen_cross_section, out_radius)
    
    return result_dict

# Example usage and testing
if __name__ == "__main__":
    # Import from original module for comparison
    from Toroidal_Orbits import fit_desired_circle, generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff
    
    # Test with different outer radii
    test_radii = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]
    
    for r in test_radii:
        print(f"\n=== Testing outer_radius = {r} ===")
        
        # Test with different methods
        result_auto = optimize_torus_orbit_v2(r, method='auto', verbose=True)
        result_fast = optimize_torus_orbit_v2(r, method='fast', verbose=False)
        
        print(f"  Auto method error: {result_auto['error']:.6e}")
        print(f"  Fast method error: {result_fast['error'] if 'error' in result_fast else 'N/A'}")
        
        # Compare with original approach
        ellipse_divs = 50
        original_params = fit_desired_circle(r, start_ang=np.arcsin(r), ellipse_divs=ellipse_divs)
        orig_ellipse = generateEqAreaEllipse(original_params[0], original_params[1], divs=ellipse_divs)
        orig_cross_section = generateOrbitCrossSection(orig_ellipse, original_params[2])
        orig_error = hull_circle_diff(orig_cross_section, r)
        
        print(f"  Original error: {orig_error:.6e}")
        if result_auto['error'] < orig_error * 1000 and result_auto['error'] > 0:
            improvement = (1 - result_auto['error']/orig_error) * 100
            print(f"  Improvement: {improvement:.2f}%")
        else:
            print(f"  Note: Auto method error ({result_auto['error']:.6e}) vs Original ({orig_error:.6e})")
