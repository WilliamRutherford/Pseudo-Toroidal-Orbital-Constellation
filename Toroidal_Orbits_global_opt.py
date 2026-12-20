def optimize_torus_global(out_radius, ellipse_divs=100, method='global', verbose=False):
    '''
    Optimized fitting function that finds solutions closer to global minimum.
    
    Uses multiple random restarts to explore different regions of parameter space,
    avoiding local minima that trap the standard optimizer.
    
    Args:
        out_radius: target outer radius of the torus cross-section
        ellipse_divs: number of points on the ellipse (default 100)
        method: 'global' for best results, 'fast' for speed (uses original optimizer only)
        verbose: print progress information
    
    Returns dict with orbit parameters and error metrics.
    
    Example:
        result = optimize_torus_global(0.5, method='global')
        print(result['minor radius'], result['major radius'], result['inclination'])
    '''
    
    from Toroidal_Orbits import fit_desired_circle, generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff
    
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
            'method': 'original'
        })
        
        if verbose:
            print(f"  1. Original optimizer: error = {original_error:.6e}")
    except Exception as e:
        if verbose:
            print(f"  1. Original optimizer failed: {e}")
    
    # Method 2: Multiple random restarts around different regions
    np.random.seed(42)
    n_restarts = 10
    
    for i in range(n_restarts):
        if i < 3:
            restart_minor = out_radius * (0.9 + np.random.uniform(-0.1, 0.1))
            restart_major = out_radius * (1.05 + np.random.uniform(-0.1, 0.1))
        elif i < 6:
            restart_minor = 0.9 + np.random.uniform(-0.2, 0.2)
            restart_major = 1.1 + np.random.uniform(-0.2, 0.2)
        else:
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
                'method': f'restart_{i}'
            })
            
        except Exception as e:
            if verbose and i == 0:
                print(f"  Restart #{i} failed: {e}")
    
    if verbose and len(results) > 1:
        print(f"  Completed {len(results)} restart attempts")
    
    # Find the best result (only valid non-NaN results)
    valid_results = [r for r in results if not np.isnan(r['error']) and r['error'] > 0]
    
    if not valid_results:
        raise ValueError("Could not find any valid solution")
    
    best_idx = np.argmin([r['error'] for r in valid_results])
    best_result = valid_results[best_idx]
    
    if verbose:
        print(f"\n  Best solution found: {best_result['method']} with error = {best_result['error']:.6e}")
    
    # Calculate derived orbital parameters
    focal_dist = math.sqrt(best_result['params'][1]**2 - best_result['params'][0]**2)
    apoapsis = best_result['params'][1] + focal_dist
    periapsis = best_result['params'][1] - focal_dist
    eccentricity = math.sqrt(1 - best_result['params'][0]**2 / best_result['params'][1]**2)
    
    return {
        'minor radius': best_result['params'][0],
        'major radius': best_result['params'][1],
        'inclination': best_result['params'][2],
        'apoapsis': apoapsis,
        'periapsis': periapsis,
        'eccentricity': eccentricity,
        'error': best_result['error'],
        'method_used': best_result['method']
    }
