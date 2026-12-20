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

# Test with multiple outer radii to compare original vs global optimization
test_num = 250
outer_radii = np.linspace(0.05, 0.90, test_num)

fit_error_original = []
fit_error_global = []
major_radii_original = []
major_radii_global = []
minor_radii_original = []
minor_radii_global = []
angles_original = []
angles_global = []

print("Running comparison analysis...")
for curr_rad in outer_radii:
    # Original optimizer
    orig_params = fit_desired_circle(curr_rad, start_ang=np.arcsin(min(curr_rad, 1.0)), ellipse_divs=50)
    gen_ellipse_orig = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    gen_cross_section_orig = generateOrbitCrossSection(gen_ellipse_orig, orig_params[2])
    orig_error = hull_circle_diff(gen_cross_section_orig, curr_rad)
    
    # Global optimizer
    global_result = optimize_torus_global(curr_rad, ellipse_divs=50, method='global', verbose=False)
    global_error = global_result['error']
    
    fit_error_original.append(orig_error)
    fit_error_global.append(global_error)
    major_radii_original.append(orig_params[1])
    minor_radii_original.append(orig_params[0])
    angles_original.append(orig_params[2])
    
    major_radii_global.append(global_result['major radius'])
    minor_radii_global.append(global_result['minor radius'])
    angles_global.append(global_result['inclination'])

major_radii_original = np.array(major_radii_original)
minor_radii_original = np.array(minor_radii_original)
angles_original = np.array(angles_original)

major_radii_global = np.array(major_radii_global)
minor_radii_global = np.array(minor_radii_global)
angles_global = np.array(angles_global)

fit_error_original = np.array(fit_error_original)
fit_error_global = np.array(fit_error_global)

# Calculate average improvement
avg_improvement = (1 - fit_error_global / fit_error_original) * 100
avg_improvement = avg_improvement[~np.isnan(avg_improvement)]

print(f"\n=== COMPARISON RESULTS ===")
print(f"Number of test points: {len(outer_radii)}")
print(f"Original optimizer - min error: {fit_error_original.min():.6e}, max error: {fit_error_original.max():.6e}")
print(f"Global optimizer - min error: {fit_error_global.min():.6e}, max error: {fit_error_global.max():.6e}")
print(f"\nAverage improvement: {avg_improvement.mean():.2f}%")
print(f"Max improvement: {np.nanmax(avg_improvement):.2f}%")
print(f"Min improvement (where global is worse): {np.min(avg_improvement):.2f}%")

# Create comparison plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Error comparison
ax1.set_title('Error Comparison: Original vs Global Optimizer')
ax1.scatter(outer_radii, fit_error_original, c='red', alpha=0.5, label='Original optimizer', s=10)
ax1.scatter(outer_radii, fit_error_global, c='blue', alpha=0.5, label='Global optimizer', s=10)

# Add trend lines
major_fit_orig, _ = np.polynomial.Polynomial.fit(outer_radii, major_radii_original, 3, full=True)
major_fit_glob, _ = np.polynomial.Polynomial.fit(outer_radii, major_radii_global, 3, full=True)

fit_x, fit_y = major_fit_orig.linspace(test_num, (np.min(outer_radii), np.max(outer_radii)))
ax1.plot(fit_x, fit_y, c='gray', alpha=0.5, label='Original trend')

fit_x2, fit_y2 = major_fit_glob.linspace(test_num, (np.min(outer_radii), np.max(outer_radii)))
ax1.plot(fit_x2, fit_y2, c='cyan', alpha=0.5, label='Global trend')

# Add error bar showing improvement
improvement = (fit_error_original - fit_error_global) / fit_error_original * 100
ax1.errorbar(outer_radii, improvement, yerr=0.1, fmt='o', color='green', alpha=0.3, label=f'Improvement: {avg_improvement.mean():.1f}%')

ax1.set_xlabel('Outer Radius')
ax1.set_ylabel('Error (hull_circle_diff)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Major radius comparison
ax2.set_title(f'Major Radius Comparison (Avg Improvement: {avg_improvement.mean():.1f}%)')
ax2.scatter(outer_radii, major_radii_original, c='red', alpha=0.5, label='Original optimizer', s=10)
ax2.scatter(outer_radii, major_radii_global, c='blue', alpha=0.5, label='Global optimizer', s=10)

major_fit_orig, _ = np.polynomial.Polynomial.fit(outer_radii, major_radii_original, 3, full=True)
major_fit_glob, _ = np.polynomial.Polynomial.fit(outer_radii, major_radii_global, 3, full=True)

fit_x, fit_y = major_fit_orig.linspace(test_num, (np.min(outer_radii), np.max(outer_radii)))
ax2.plot(fit_x, fit_y, c='gray', alpha=0.5, label='Original trend')

fit_x2, fit_y2 = major_fit_glob.linspace(test_num, (np.min(outer_radii), np.max(outer_radii)))
ax2.plot(fit_x2, fit_y2, c='cyan', alpha=0.5, label='Global trend')

ax2.set_xlabel('Outer Radius')
ax2.set_ylabel('Major Radius')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_plots/compare_optimization.png', dpi=150)
print("\nSaved comparison plot to fig_plots/compare_optimization.png")

# Save error data for reference
np.savez('comparison_results.npz', 
         outer_radii=outer_radii,
         fit_error_original=fit_error_original,
         fit_error_global=fit_error_global,
         major_radii_original=major_radii_original,
         major_radii_global=major_radii_global,
         angles_original=angles_original,
         angles_global=angles_global)

print("\nSaved comparison data to comparison_results.npz")
