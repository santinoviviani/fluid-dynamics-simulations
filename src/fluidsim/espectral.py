"""Métodos pseudoespectrales de Fourier con RK4 (Guía 5, entrega 2).

Las derivadas espaciales se calculan multiplicando por (i k) en el espacio de
Fourier; los términos no lineales se calculan en el espacio real y se filtran con
la regla de los dos tercios (dealiasing).
"""
import numpy as np
from numpy.fft import fft, ifft, fftfreq

from .integradores import rk4_step


def numeros_de_onda(n, L=2 * np.pi):
    """Números de onda de una grilla periódica de n puntos en [0, L)."""
    return 2 * np.pi * fftfreq(n, d=L / n)


# ----------------------------------------------------------------------------
# Ginzburg-Landau real: du/dt = mu u - beta u^3 + D d2u/dx2
# ----------------------------------------------------------------------------
def gl(u_hat, mu=1, beta=1, D=1, L=2 * np.pi):
    """Derivada temporal de u_hat según la ecuación de Ginzburg-Landau."""
    k = numeros_de_onda(u_hat.size, L)
    u = np.real(ifft(u_hat))
    nonlinear_hat = fft(-beta * u**3)          # término cúbico, en espacio real
    linear_hat = (mu - D * k**2) * u_hat       # mu u + D u_xx
    return linear_hat + nonlinear_hat


def integrar_gl(u0, dt, tmax, mu=1, beta=1, D=0, cada=20, umax=1e3):
    """Integra Ginzburg-Landau guardando la solución cada `cada` pasos.

    Se detiene si la solución diverge (|u| > umax o valores no finitos).
    """
    u_hat = fft(u0)
    tiempos, U = [0.0], [np.array(u0, dtype=float)]
    for n in range(1, int(round(tmax / dt)) + 1):
        u_hat = rk4_step(u_hat, dt, gl, mu=mu, beta=beta, D=D)
        if n % cada == 0:
            u = np.real(ifft(u_hat))
            if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > umax:
                break
            tiempos.append(n * dt)
            U.append(u)
    return np.array(tiempos), np.array(U)


def u_exacta_D0(u0, t, mu, beta):
    """Solución analítica de du/dt = mu u - beta u^3 (vale mientras no explote)."""
    with np.errstate(all="ignore"):
        if mu == 0:
            return u0 / np.sqrt(1 + 2 * beta * u0**2 * t)
        return u0 * np.exp(mu * t) / np.sqrt(1 + beta * u0**2 / mu * (np.exp(2 * mu * t) - 1))


# ----------------------------------------------------------------------------
# Burgers: du/dt + u du/dx = nu d2u/dx2
# ----------------------------------------------------------------------------
def dealias(f_fft, k2, k2max):
    """Regla de los dos tercios: anula los modos con k^2 > k2max."""
    df_fft = f_fft.copy()
    df_fft[k2 > k2max] = 0
    return df_fft


def _grilla(nx, dx):
    k = 2 * np.pi * fftfreq(nx, d=dx)
    k2 = k**2
    k2max = (2 / 3 * np.max(np.abs(k))) ** 2
    return k, k2, k2max


def rhs_burgers(u_hat, k, k2, k2max, nu):
    """Lado derecho de Burgers en Fourier: -u u_x (con dealiasing) - nu k^2 u_hat."""
    u = np.real(ifft(u_hat))
    Dx = np.real(ifft(1j * k * u_hat))
    nonlinear_hat = dealias(fft(-u * Dx), k2, k2max)
    return -nu * k2 * u_hat + nonlinear_hat


def integrate_burgers(C0, dx, dt, tf, nu):
    """Integra Burgers con RK4; devuelve u(x, t) para cada paso, de t = 0 a tf."""
    k, k2, k2max = _grilla(C0.size, dx)
    pasos = int(round(tf / dt))
    f = np.zeros((pasos + 1, C0.size))
    f[0] = C0
    u_hat = fft(C0)
    for n in range(pasos):
        u_hat = rk4_step(u_hat, dt, rhs_burgers, k=k, k2=k2, k2max=k2max, nu=nu)
        f[n + 1] = np.real(ifft(u_hat))
    return f


def balance(u, dx, dt):
    """Términos del balance de energía de Burgers, E = int u^2/2 dx.

    Devuelve dE/dt y la integral de (du/dx)^2; el balance es dE/dt = -nu * difus.
    """
    k = 2 * np.pi * fftfreq(u.shape[1], d=dx)
    E = 0.5 * np.sum(u**2, axis=1) * dx
    dEdt = np.gradient(E, dt)
    ux = np.real(ifft(1j * k * fft(u, axis=1), axis=1))
    difus = np.sum(ux**2, axis=1) * dx
    return dEdt, difus


# ----------------------------------------------------------------------------
# Korteweg-de Vries: du/dt + 6 u du/dx + d3u/dx3 = 0
# ----------------------------------------------------------------------------
def rhs_kdv(u_hat, k, k2, k2max):
    """Lado derecho de KdV en Fourier: -6 u u_x (con dealiasing) + i k^3 u_hat."""
    u = np.real(ifft(u_hat))
    Dx = np.real(ifft(1j * k * u_hat))
    nonlinear_hat = dealias(fft(-6 * u * Dx), k2, k2max)
    return 1j * k**3 * u_hat + nonlinear_hat


def integrate_kdv(C0, dx, dt, tf):
    """Integra KdV con RK4; devuelve u(x, t) para cada paso, de t = 0 a tf."""
    k, k2, k2max = _grilla(C0.size, dx)
    pasos = int(round(tf / dt))
    f = np.zeros((pasos + 1, C0.size))
    f[0] = C0
    u_hat = fft(C0)
    for n in range(pasos):
        u_hat = rk4_step(u_hat, dt, rhs_kdv, k=k, k2=k2, k2max=k2max)
        f[n + 1] = np.real(ifft(u_hat))
    return f


def soliton(x, t, c, x0, L):
    """Solitón exacto de KdV de velocidad c, periodizado en un dominio de largo L."""
    xi = (x - c * t - x0 + L / 2) % L - L / 2
    return c / 2 / np.cosh(np.sqrt(c) / 2 * xi) ** 2
