import math
import numpy as np
from Toroidal_Orbits import generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff, fit_desired_circle

outer_radius = 0.5
ellipse_divs = 50
soln_space_divs = 20
soln_space_a_max = 1.5
soln_space_i_max = math.pi / 2

soln_space_a = np.linspace(0, soln_space_a_max, soln_space_divs)
soln_space_b = np.linspace(0, soln_space_a_max, soln_space_divs)
soln_space_i = np.linspace(0, soln_space_i_max, soln_space_divs)
soln_space_list = []
for i in range(soln_space_divs):
    for j in range(soln_space_divs):
        for k in range(soln_space_divs):
            if soln_space_a[i] > soln_space_b[j]:
                soln_space_list.append(np.array([soln_space_a[i], soln_space_b[j], soln_space_i[k]]))
soln_space = np.column_stack(soln_space_list)
soln_space_error = np.zeros((1, soln_space.shape[1]))

for idx in range(soln_space.shape[1]):
    curr_params = soln_space[:, idx]
    max_rad, min_rad, ang = curr_params
    gen_ellipse = generateEqAreaEllipse(min_rad, max_rad, divs=ellipse_divs)
    gen_cross_section = generateOrbitCrossSection(gen_ellipse, ang)
    fit_error = hull_circle_diff(gen_cross_section, outer_radius)
    soln_space_error[0, idx] = fit_error

# top solutions
order = np.argsort(soln_space_error[0])[:10]
print('top errors', soln_space_error[0, order])
print('top params', soln_space[:, order])

black_box_params = fit_desired_circle(outer_radius, start_ang=math.asin(outer_radius), ellipse_divs=ellipse_divs)
print('black_box_params', black_box_params)
black_box_ellipse = generateEqAreaEllipse(black_box_params[0], black_box_params[1], divs=ellipse_divs)
print('ellipse nan', np.isnan(black_box_ellipse).any())
black_box_error = hull_circle_diff(generateOrbitCrossSection(black_box_ellipse, black_box_params[2]), outer_radius)
print('black_box_error', black_box_error)
