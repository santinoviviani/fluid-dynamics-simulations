"""Campos de velocidad adimensionalizados del Problema 1 de la Guía 1.

En todos los casos hay una fuente lineal de caudal Q; las longitudes se miden en
una escala L y las velocidades en Q / L, y el tiempo con la escala de cada caso.
"""
import numpy as np


def campo_fuente(X):
    """Fuente lineal: u' = (x, y) / (2 pi r^2)."""
    x, y = X
    r2 = x**2 + y**2
    return np.array([x, y]) / (2 * np.pi * r2)


def u_i(X, t):
    """(i) Fuente + corriente uniforme que acelera: u' = fuente + t' x."""
    return campo_fuente(X) + np.array([t, 0.0])


def u_ii(X, t, eps):
    """(ii) Fuente + torbellino que se apaga: u' = fuente + eps exp(-t') torbellino."""
    x, y = X
    r2 = x**2 + y**2
    torbellino = eps * np.exp(-t) * np.array([-y, x]) / (2 * np.pi * r2)
    return campo_fuente(X) + torbellino


def u_iii(X, t, Omega):
    """(iii) Fuente + corriente oscilante: u' = fuente + cos(Omega t') x."""
    return campo_fuente(X) + np.array([np.cos(Omega * t), 0.0])
