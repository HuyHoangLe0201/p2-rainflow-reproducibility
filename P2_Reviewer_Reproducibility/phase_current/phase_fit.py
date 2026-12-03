"""Fit the first half of measured phase A and compare held samples and phase B."""

import numpy as np
from scipy.optimize import minimize_scalar


def fit(path):
    t,a,b = np.loadtxt(path,skiprows=1,delimiter=",").T
    first = t < .2

    def harmonic(frequency):
        phase = 2*np.pi*frequency*t[first]
        basis = np.column_stack((np.sin(phase),np.cos(phase),np.ones_like(phase)))
        coefficients = np.linalg.lstsq(basis,a[first],rcond=None)[0]
        residual = basis @ coefficients - a[first]
        return coefficients,np.mean(residual**2)

    grid = np.linspace(10,24,141)
    centre = grid[np.argmin([harmonic(f)[1] for f in grid])]
    frequency = minimize_scalar(lambda f:harmonic(f)[1],bounds=(centre-.12,centre+.12),
                                method="bounded",options={"xatol":1e-10}).x
    (sine,cosine,offset),_ = harmonic(frequency)
    amplitude = np.hypot(sine,cosine)
    angle = np.arctan2(cosine,sine)
    phase = 2*np.pi*frequency*t+angle
    pred_a = amplitude*np.sin(phase)
    pred_b = amplitude*np.sin(phase-2*np.pi/3)
    norm = lambda measured,predicted: float(np.linalg.norm(measured-predicted)/np.linalg.norm(measured))
    return dict(frequency_Hz=float(frequency), amplitude_A=float(amplitude), input_offset_A=float(offset),
                phase_a_held_rmse_fraction=norm(a[~first],pred_a[~first]),
                phase_b_rmse_fraction=norm(b,pred_b), observed_samples=len(t),fit_samples=int(first.sum()))
