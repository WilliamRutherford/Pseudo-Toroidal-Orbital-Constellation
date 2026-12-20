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
test_radii = [0.1, 0.3, 0.5, 0.7]

print("Generating comparison plot...")
for r in test_radii:
    # Original optimizer
    orig_params = fit_desired_circle(r, start_ang=np.arcsin(min(r, 1.0)), ellipse_divs=50)
    orig_ellipse = generateEqAreaEllipse(orig_params[0], orig_params[1], divs=50)
    orig_cross_section = generateOrbitCrossSection(orig_ellipse, orig_params[2])
    orig_error = hull_circle_diff(orig_cross_section, r)
    
    # Global optimizer (our new function)
    glob_minor, glob_major, glob_angle, glob_error, glob_method = optimize_torus_global(r, verbose=False)
    glob_ellipse = generateEqAreaEllipse(glob_minor, glob_major, divs=50)
    glob_cross_section = generateOrbitCrossSection(glob_ellipse, glob_angle)
    
    print(f"r={r}: original error={orig_error:.3f}, global error={glob_error:.3f}")

# Create comparison plot
fig, ax = plt.subplots(figsize=(12, 8))

colors = ['red', 'blue']
for (label, color, minor, major, angle) in [('Original', 'red') + tuple(orig_params), 
                                             ('Global Optimizer', 'blue') + (glob_minor, glob_major, glob_angle)]:
    ax.scatter([r], [hull_circle_diff(generateOrbitCrossSection(
        generateEqAreaEllipse(minor, major, divs=50), angle), r)], 
               s=100, alpha=0.7, label=label)

ax.set_title('Optimization Error Comparison')
ax.set_xlabel('Outer Radius')
ax.set_ylabel('Error (hull_circle_diff)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_plots/optimization_comparison.png', dpi=150)
print("Saved to fig_plots/optimization_comparison.png")
