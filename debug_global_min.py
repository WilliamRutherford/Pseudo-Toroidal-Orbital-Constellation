import math
from Toroidal_Orbits import fit_desired_circle, generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff

outer_radius = 0.5
ellipse_divs = 50
black_box_params = fit_desired_circle(outer_radius, start_ang=math.asin(outer_radius), ellipse_divs=ellipse_divs)
print('black_box_params', black_box_params)
black_box_ellipse = generateEqAreaEllipse(black_box_params[0], black_box_params[1], divs=ellipse_divs)
print('ellipse nan', black_box_ellipse.shape, black_box_ellipse.dtype, (black_box_ellipse != black_box_ellipse).any())
cs = generateOrbitCrossSection(black_box_ellipse, black_box_params[2])
print('cs nan', cs.shape, cs.dtype, (cs != cs).any())
print('black_box_error', hull_circle_diff(cs, outer_radius))
