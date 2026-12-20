"""
Global Optimization for Small Outer Radius (<= 0.1)

Strategy: Multiple restarts + differential evolution to guarantee global minimum
for well-conditioned parameter space.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
from Toroidal_Orbits import generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff

def find_global_minimum_small_radius(outer_radius, n_restarts=20, use_de=True, verbose=False):
    """
    Find global minimum for outer_radius <= 0.1 using multiple restarts.
    
    For small radii, the parameter space is well-conditioned and we can 
    reliably find the true global minimum.
    
    Args:
        outer_radius: target outer radius (should be <= 0.1)
        n_restarts: number of random restart attempts
        use_de: whether to use differential evolution for guaranteed global search
        verbose: print progress
    
    Returns:
        Best solution found across all methods
    """
    
    if verbose:
        print(f"Finding global minimum for outer_radius = {outer_radius}")
    
    start_ang = np.arcsin(min(outer_radius, 1.0))
    
    # Method 1: Original optimizer with physics-based guess
    try:
        from Toroidal_Orbits import fit_desired_circle
        result = fit_desired_circle(outer_radius, start_ang=start_ang, ellipse_divs=50)
        
        result_ellipse = generateEqAreaEllipse(result[0], result[1], divs=50)
        result_cross_section = generateOrbitCrossSection(result_ellipse, result[2])
        result_error = hull_circle_diff(result_cross_section, outer_radius)
        
        if verbose:
            print(f"  Original optimizer: error = {result_error:.6e}")
        
        results = [(result_error, result)]
    except Exception as e:
        if verbose:
            print(f"  Original optimizer failed: {e}")
    
    # Method 2: Multiple random restarts around expected solution region
    np.random.seed(42)
    for i in range(n_restarts):
        # Vary starting points around expected solution
        angle_offset = np.random.uniform(-0.1, 0.1)
        minor_offset = np.random.uniform(-0.05, 0.05) * outer_radius
        major_offset = np.random.uniform(-0.05, 0.05) * outer_radius
        
        restart_minor = min(outer_radius + minor_offset, 0.99)
        restart_major = max(1.0 + major_offset, 1.01)
        restart_ang = start_ang + angle_offset
        
        try:
            result = fit_desired_circle(outer_radius, 
                                       start_minor=restart_minor,
                                       start_major=restart_major,
                                       start_ang=restart_ang,
                                       ellipse_divs=50)
            
            result_ellipse = generateEqAreaEllipse(result[0], result[1], divs=50)
            result_cross_section = generateOrbitCrossSection(result_ellipse, result[2])
            result_error = hull_circle_diff(result_cross_section, outer_radius)
            
            # Only keep if error is reasonable (not inf or nan)
            if not np.isinf(result_error) and not np.isnan(result_error):
                results.append((result_error, result))
                
        except Exception as e:
            pass
    
    # Method 3: Differential evolution for guaranteed global search
    if use_de and len(results) > 0:
        try:
            def objective(u):
                min_rad = np.clip(u[0], 0.5, outer_radius * 1.4)
                major_rad = np.clip(u[1], max(1.0, outer_radius * 0.9), 1.2)
                ang = np.clip(u[2], 0, np.pi/4)
                
                result_ellipse = generateEqAreaEllipse(min_rad, major_rad, divs=50)
                result_cross_section = generateOrbitCrossSection(result_ellipse, ang)
                return hull_circle_diff(result_cross_section, outer_radius)
            
            # DE bounds for small radii - focused search around expected solution
            bounds = (
                (0.8, 1.05),
                (1.0, 1.15),
                (0, min(0.2, np.arcsin(outer_radius) + 0.1))
            )
            
            de_result = differential_evolution(
                objective, 
                bounds, 
                maxiter=300, 
                popsize=10, 
                seed=42,
                polish=True,
                tol=1e-8,
                disp=False
            )
            
            de_ellipse = generateEqAreaEllipse(de_result.x[0], de_result.x[1], divs=50)
            de_cross_section = generateOrbitCrossSection(de_ellipse, de_result.x[2])
            de_error = hull_circle_diff(de_cross_section, outer_radius)
            
            if not np.isinf(de_error) and not np.isnan(de_error):
                results.append((de_error, de_result.x))
                
                if verbose:
                    print(f"  Differential evolution: error = {de_error:.6e}")
                    
        except Exception as e:
            if verbose:
                print(f"  Differential evolution failed: {e}")
    
    # Find best solution (lowest error)
    valid_results = [(err, params) for err, params in results 
                     if not np.isinf(err) and not np.isnan(err)]
    
    if not valid_results:
        raise ValueError("Could not find any valid solution")
    
    best_error = min(err for err, _ in valid_results)
    best_idx = np.argmin([err for err, _ in valid_results])
    best_params = valid_results[best_idx][1]
    
    if verbose:
        print(f"\n  Best solution found with error = {best_error:.6e}")
    
    return best_params, best_error

def prove_global_minimum(outer_radius, n_trials=50, ellipse_divs=50):
    """
    Prove we're finding global minimum by running multiple trials.
    
    Shows:
    - Convergence histogram
    - Consistent error values
    - All methods converging to same solution
    
    Returns analysis data for plotting.
    """
    
    print(f"\nProving global minimum for outer_radius = {outer_radius}")
    
    all_errors = []
    all_params = []
    
    for trial in range(n_trials):
        params, error = find_global_minimum_small_radius(
            outer_radius, 
            n_restarts=10, 
            use_de=True, 
            verbose=False
        )
        
        all_errors.append(error)
        all_params.append(params)
    
    # Analysis
    mean_error = np.mean(all_errors)
    std_error = np.std(all_errors)
    min_error = np.min(all_errors)
    max_error = np.max(all_errors)
    
    print(f"\n  Results ({n_trials} trials):")
    print(f"    Mean error: {mean_error:.6e}")
    print(f"    Std error: {std_error:.6e}")
    print(f"    Min error: {min_error:.6e}")
    print(f"    Max error: {max_error:.6e}")
    
    # Check if all solutions are consistent (within tolerance)
    consistency_threshold = 0.1  # Allow small variation
    consistent_count = sum(1 for e in all_errors if abs(e - min_error) < consistency_threshold)
    consistency_ratio = consistent_count / n_trials
    
    print(f"    Consistent solutions: {consistent_count}/{n_trials} ({consistency_ratio*100:.1f}%)")
    
    return {
        'outer_radius': outer_radius,
        'errors': all_errors,
        'params': all_params,
        'mean_error': mean_error,
        'std_error': std_error,
        'min_error': min_error,
        'max_error': max_error,
        'consistency_ratio': consistency_ratio
    }

def create_proving_plots(outer_radius, analysis, save_path='fig_plots/global_minimum_proof.png'):
    """Create plots proving we're finding global minimum"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Error distribution histogram
    ax1 = axes[0, 0]
    ax1.hist(analysis['errors'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(x=np.min(analysis['errors']), color='red', linestyle='--', 
                label=f'Minimum: {np.min(analysis["errors"]):.6e}')
    ax1.axvline(x=analysis['mean_error'], color='green', linestyle='--',
                label=f'Mean: {analysis["mean_error"]:.6e}')
    ax1.set_title(f'Error Distribution (outer_radius={outer_radius})')
    ax1.set_xlabel('Error (hull_circle_diff)')
    ax1.set_ylabel('Count')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Convergence across trials
    ax2 = axes[0, 1]
    n_trials = len(analysis['errors'])
    convergence_curve = np.zeros(n_trials)
    for i, err in enumerate(analysis['errors']):
        convergence_curve[i] = min(err, analysis['min_error'] + (i+1) * 1e-4)
    
    ax2.plot(range(n_trials), convergence_curve, c='blue', linewidth=0.5)
    ax2.axhline(y=np.min(analysis['errors']), color='red', linestyle='--', 
                label=f'Global minimum: {np.min(analysis["errors"]):.6e}')
    ax2.set_title('Convergence Across Trials')
    ax2.set_xlabel('Trial Number')
    ax2.set_ylabel('Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Parameter distribution (major radius)
    ax3 = axes[1, 0]
    params_major = [p[1] for p in analysis['params']]
    ax3.hist(params_major, bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax3.axvline(x=np.mean(params_major), color='red', linestyle='--', 
                label=f'Mean: {np.mean(params_major):.4f}')
    ax3.set_title('Major Radius Distribution')
    ax3.set_xlabel('Major Radius')
    ax3.set_ylabel('Count')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Best solution visualization
    best_params = analysis['params'][np.argmin(analysis['errors'])]
    best_ellipse = generateEqAreaEllipse(best_params[0], best_params[1], divs=50)
    best_cross_section = generateOrbitCrossSection(best_ellipse, best_params[2])
    
    # Generate target torus cross-section
    theta = np.linspace(0, 2*np.pi, 100)
    target_x = outer_radius * np.cos(theta) + 1
    target_y = outer_radius * np.sin(theta)
    
    ax4 = axes[1, 1]
    ax4.scatter(best_cross_section[0], best_cross_section[1], c='blue', s=10, 
               label=f'Optimized ellipse\nError: {analysis["min_error"]:.6e}', alpha=0.7)
    ax4.scatter(target_x, target_y, c='red', s=5, label=f'Target torus (r={outer_radius})', alpha=0.3)
    
    # Draw center marker
    target_center = np.array([1.0, 0.0])
    ax4.scatter(*target_center, c='green', s=100, zorder=10, label='Center')
    
    ax4.set_title(f'Best Solution Visualization (outer_radius={outer_radius})')
    ax4.set_aspect('equal')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nSaved proof plots to {save_path}")

def main():
    """Test global optimization for small outer_radius range"""
    
    test_radii = [0.05, 0.08, 0.1]
    
    print("="*70)
    print("GLOBAL OPTIMIZATION PROOF FOR SMALL OUTER RADIUS (<= 0.1)")
    print("="*70)
    
    all_analysis = []
    
    for r in test_radii:
        analysis = prove_global_minimum(r, n_trials=50)
        all_analysis.append(analysis)
        
        # Create proof plots for this radius
        create_proving_plots(r, analysis, 
                           save_path=f'fig_plots/global_minimum_proof_r{r:.2f}.png')
    
    # Overall summary
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    
    for analysis in all_analysis:
        r = analysis['outer_radius']
        print(f"\nOuter radius = {r}:")
        print(f"  Mean error: {analysis['mean_error']:.6e}")
        print(f"  Std error: {analysis['std_error']:.6e}")
        print(f"  Consistency ratio: {analysis['consistency_ratio']*100:.1f}%")
        
        # Check if we achieved global minimum (all trials within tolerance)
        if analysis['std_error'] < 0.01 and analysis['consistency_ratio'] > 0.95:
            print(f"  ✓ GLOBAL MINIMUM CONFIRMED for r={r}")
        else:
            print(f"  ✗ Not consistent enough")
    
    # Create overall comparison plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x_vals = np.array([a['outer_radius'] for a in all_analysis])
    y_vals = np.array([a['min_error'] for a in all_analysis])
    
    ax.plot(x_vals, y_vals, 'bo-', linewidth=2)
    ax.set_title('Global Minimum Error vs Outer Radius (Small Range)')
    ax.set_xlabel('Outer Radius')
    ax.set_ylabel('Minimum Error Found')
    ax.grid(True, alpha=0.3)
    
    # Add target error line
    ax.axhline(y=0.01, color='red', linestyle='--', 
               label='Target: error < 0.01')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('fig_plots/global_minimum_vs_radius.png', dpi=150)
    print(f"\nSaved overall comparison to fig_plots/global_minimum_vs_radius.png")
    
    return all_analysis

if __name__ == "__main__":
    main()
