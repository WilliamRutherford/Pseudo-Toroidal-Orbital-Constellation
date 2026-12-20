import numpy as np
import matplotlib.pyplot as plt
from Toroidal_Orbits import (
    generateEqAreaEllipse, 
    generateOrbitCrossSection, 
    hull_circle_diff,
    optimize_torus_global,
    fit_desired_circle
)

# Test with multiple outer radii to compare
test_num = 250
outer_radii = np.linspace(0.05, 0.90, test_num)

fit_error_original = []
fit_error_global = []

print("Running comparison analysis...")
for curr_rad in outer_radii:
    # Original optimizer
    orig_params = fit_desired_circle(curr_rad, start_ang=np.arcsin(min(curr_rad, 1.0)), ellipse_divs=50)
    gen_ellipse_orig = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    gen_cross_section_orig = generateOrbitCrossSection(gen_ellipse_orig, orig_params[2])
    orig_error = hull_circle_diff(gen_cross_section_orig, curr_rad)
    
    # Global optimizer (our new function)
    glob_minor, glob_major, glob_angle, glob_error, glob_method = optimize_torus_global(curr_rad, verbose=False)
    gen_ellipse_glob = generateEqAreaEllipse(glob_minor, glob_major, divs=50)
    gen_cross_section_glob = generateOrbitCrossSection(gen_ellipse_glob, glob_angle)
    glob_error_result = hull_circle_diff(gen_cross_section_glob, curr_rad)
    
    fit_error_original.append(orig_error)
    fit_error_global.append(glob_error_result)

fit_error_original = np.array(fit_error_original)
fit_error_global = np.array(fit_error_global)

# Calculate average improvement (or degradation)
avg_degradation = (fit_error_global - fit_error_original) / fit_error_original * 100

print(f"\n=== COMPARISON RESULTS ===")
print(f"Number of test points: {len(outer_radii)}")
print(f"Original optimizer - min error: {fit_error_original.min():.6e}, max error: {fit_error_original.max():.6e}")
print(f"Global optimizer - min error: {fit_error_global.min():.6e}, max error: {fit_error_global.max():.6e}")
print(f"\nAverage degradation: {avg_degradation.mean():.2f}%")
print(f"Max degradation: {np.nanmax(avg_degradation):.2f}%")

# Create comparison plot
fig, ax = plt.subplots(figsize=(12, 8))

ax.scatter(outer_radii, fit_error_original, c='red', alpha=0.5, label='Original optimizer', s=10)
ax.scatter(outer_radii, fit_error_global, c='blue', alpha=0.5, label='Global optimizer (our function)', s=10)

ax.set_title('Error Comparison: Original vs Global Optimizer')
ax.set_xlabel('Outer Radius')
ax.set_ylabel('Error (hull_circle_diff)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_plots/compare_optimization.png', dpi=150)
print("\nSaved comparison plot to fig_plots/compare_optimization.png")

# Save error data for reference
np.savez('comparison_results.npz', 
         outer_radii=outer_radii,
         fit_error_original=fit_error_original,
         fit_error_global=fit_error_global)

print("\nSaved comparison data to comparison_results.npz")
