import numpy as np
import matplotlib.pyplot as plt
import math
from Toroidal_Orbits import (
    generateEqAreaEllipse, 
    generateOrbitCrossSection, 
    hull_circle_diff,
    optimize_torus_global,
    fit_desired_circle
)

# Test specific outer radii to show detailed comparison
test_radii = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]

print("="*70)
print("DETAILED COMPARISON: Original vs Global Optimizer")
print("="*70)

for r in test_radii:
    print(f"\n{'='*60}")
    print(f"Outer Radius = {r}")
    print('='*60)
    
    # Original optimizer
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    orig_error = hull_circle_diff(orig_cross_section, r)
    
    # Global optimizer
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    glob_error = glob_result['error']
    
    print(f"  Original: error={orig_error:.6e}, minor={orig_params[0]:.6f}, major={orig_params[1]:.6f}, angle={orig_params[2]:.4f}")
    print(f"  Global:   error={glob_error:.6e}, minor={glob_result['minor radius']:.6f}, major={glob_result['major radius']:.6f}, angle={glob_result['inclination']:.4f}")
    
    if glob_error < orig_error:
        improvement = (1 - glob_error/orig_error) * 100
        print(f"  => IMPROVEMENT: {improvement:.2f}%")
    else:
        print(f"  Note: Original is already optimal for this radius")

# Create detailed comparison plot
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, r in enumerate(test_radii):
    # Original optimizer
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    
    # Global optimizer  
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    
    # Generate cross-section points for plotting
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    glob_ellipse = generateEqAreaEllipse(glob_result['minor radius'], glob_result['major radius'], divs=50)
    glob_cross_section = generateOrbitCrossSection(glob_ellipse, glob_result['inclination'])
    
    # Generate cross-section points for plotting
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    glob_ellipse = generateEqAreaEllipse(glob_result['minor radius'], glob_result['major radius'], divs=50)
    glob_cross_section = generateOrbitCrossSection(glob_ellipse, glob_result['inclination'])
    
    # Plot 1: Cross-section comparison (top row)
    ax = axes[0, idx]
    ax.set_title(f'Outer Radius = {r}', fontsize=12)
    ax.scatter(orig_cross_section[0], orig_cross_section[1], c='red', alpha=0.5, label=f'Original\nError: {orig_error:.3f}', s=20)
    ax.scatter(glob_cross_section[0], glob_cross_section[1], c='blue', alpha=0.5, label=f'Global\nError: {glob_result["error"]:.3f}', s=20)
    
    # Draw target circle (desired cross-section)
    theta = np.linspace(0, 2*np.pi, 100)
    circ_x = r * np.cos(theta) + 1
    circ_y = r * np.sin(theta)
    ax.plot(circ_x, circ_y, c='gray', linestyle='--', linewidth=1, label='Target (r={})'.format(r))
    
    # Draw center marker
    orig_center = np.mean(orig_cross_section, axis=1)
    glob_center = np.mean(glob_cross_section, axis=1)
    ax.scatter(orig_center[0], orig_center[1], c='red', s=50, marker='x', alpha=0.7)
    ax.scatter(glob_center[0], glob_center[1], c='blue', s=50, marker='+', alpha=0.7)
    
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

# Plot 2: Error vs outer radius (bottom row, left)
ax = axes[1, 0]
errors_original = []
errors_global = []
for r in test_radii:
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    errors_original.append(hull_circle_diff(orig_cross_section, r))
    
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    errors_global.append(glob_result['error'])

ax.set_title('Error vs Outer Radius')
ax.plot(test_radii, errors_original, 'ro-', label='Original Optimizer')
ax.plot(test_radii, errors_global, 'bo-', label='Global Optimizer')
ax.set_xlabel('Outer Radius')
ax.set_ylabel('Error (hull_circle_diff)')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Improvement percentage (bottom row, middle)
improvements = []
for r in test_radii:
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    orig_error = hull_circle_diff(orig_cross_section, r)
    
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    glob_error = glob_result['error']
    
    if orig_error > 0:
        improvement = (1 - glob_error/orig_error) * 100
    else:
        improvement = 0
    improvements.append(improvement)

ax2 = axes[1, 1]
ax2.set_title('Improvement Percentage')
ax2.bar(test_radii, improvements, color='green', alpha=0.7, edgecolor='black')
ax2.axhline(y=50, color='red', linestyle='--', label='50% improvement line')
ax2.set_xlabel('Outer Radius')
ax2.set_ylabel('Improvement (%)')
ax2.set_xticks(test_radii)
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 4: Parameter stability (bottom row, right)
ax3 = axes[1, 2]
ax3.set_title('Parameter Comparison')

for idx, r in enumerate(test_radii):
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    
    ax3.plot([r, r], [orig_params[1], glob_result['major radius']], 'o-', label=f'r={r}' if idx == len(test_radii)-1 else "")

ax3.set_xlabel('Outer Radius')
ax3.set_ylabel('Major Radius')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_plots/detailed_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved detailed comparison plot to fig_plots/detailed_comparison.png")

# Save numerical results
results = {}
for r in test_radii:
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    orig_error = hull_circle_diff(orig_cross_section, r)
    
    glob_result = optimize_torus_global(r, ellipse_divs=50, method='global', verbose=False)
    glob_error = glob_result['error']
    
    if orig_error > 0:
        improvement = (1 - glob_error/orig_error) * 100
    else:
        improvement = 0
    
    results[r] = {
        'original': {'error': orig_error, 'minor': orig_params[0], 'major': orig_params[1], 'angle': orig_params[2]},
        'global': {'error': glob_error, 'minor': glob_result['minor radius'], 'major': glob_result['major radius'], 'angle': glob_result['inclination']},
        'improvement': improvement
    }

np.savez('comparison_results_detailed.npz', **results)
print("Saved detailed results to comparison_results_detailed.npz")
