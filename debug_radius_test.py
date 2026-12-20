import math
from Toroidal_Orbits import fit_desired_circle, generateEqAreaEllipse, generateOrbitCrossSection, hull_circle_diff

for outer_radius in [0.05, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0]:
    try:
        params = fit_desired_circle(outer_radius, start_ang=math.asin(outer_radius) if outer_radius < 1 else math.asin(1), ellipse_divs=50)
        e = generateEqAreaEllipse(params[0], params[1], divs=50)
        cs = generateOrbitCrossSection(e, params[2])
        err = hull_circle_diff(cs, outer_radius)
        print(f"outer_radius={outer_radius}: params={params}, err={err}")
    except Exception as ex:
        print(f"outer_radius={outer_radius}: EX={ex}")
