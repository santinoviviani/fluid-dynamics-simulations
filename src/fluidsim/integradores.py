"""Integración temporal con Runge-Kutta de orden 4.

`trayectoria` y `linea_de_corriente` siguen la estructura que dio la cátedra;
los esquemas RK4 son nuestros.
"""
import numpy as np


def esquema(X, u, t, dt):
    """RK4: X(t+dt) a partir de X(t) y el campo de velocidades u(X, t)."""
    k1 = u(X, t)
    k2 = u(X + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = u(X + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = u(X + dt * k3, t + dt)
    return X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def trayectoria(X0, u, N, dt):
    """Resuelve dX/dt = u(X, t) con X(0) = X0. Devuelve tiempos y posiciones."""
    d = X0.shape[0]
    ts = np.arange(0, N + 1) * dt
    Xs = np.zeros((N + 1, d))
    Xs[0] = X0
    for j in range(N):
        Xs[j + 1] = esquema(Xs[j], u, ts[j], dt)
    return ts, Xs


def linea_de_corriente(l0, u, t, N, ds):
    """Resuelve dl/ds = u(l, t) con t fijo y l(0) = l0."""
    d = l0.shape[0]
    s = np.arange(0, N + 1) * ds
    ls = np.zeros((N + 1, d))
    ls[0] = l0
    u_lc = lambda x, _: u(x, t)  # t queda fijo, s es mudo
    for j in range(N):
        ls[j + 1] = esquema(ls[j], u_lc, t, ds)
    return s, ls


def corona_inicial(r0, n_ang):
    """n_ang puntos equiespaciados sobre una circunferencia de radio r0."""
    thetas = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    return np.column_stack([r0 * np.cos(thetas), r0 * np.sin(thetas)])


def rk4_step(u_hat, dt, func, **kwargs):
    """RK4 para un sistema autónomo du/dt = func(u, **kwargs).

    Se usa con los coeficientes de Fourier u_hat de los métodos pseudoespectrales.
    """
    k1 = func(u_hat, **kwargs)
    k2 = func(u_hat + 0.5 * dt * k1, **kwargs)
    k3 = func(u_hat + 0.5 * dt * k2, **kwargs)
    k4 = func(u_hat + dt * k3, **kwargs)
    return u_hat + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
