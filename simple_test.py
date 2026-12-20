from Toroidal_Orbits import optimize_torus_global

for r in [0.5, 0.7, 0.9]:
    minor, major, angle, error, method = optimize_torus_global(r, verbose=True)
    ecc = ((major**2 - minor**2)**0.5)
    print('r=', r, 'eccentricity=', ecc, 'error=', error)
