"""Tests del módulo fluidsim contra soluciones exactas. Correr con: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fluidsim.integradores import esquema, trayectoria, linea_de_corriente, corona_inicial  # noqa: E402
from fluidsim.flujos import campo_fuente, u_ii  # noqa: E402
from fluidsim.espectral import (integrar_gl, u_exacta_D0, dealias, integrate_burgers,  # noqa: E402
                                balance, integrate_kdv, soliton)


def test_rk4_es_de_cuarto_orden():
    """Oscilador armónico: al reducir dt a la mitad, el error baja unas 16 veces."""
    u = lambda X, t: np.array([X[1], -X[0]])
    errores = []
    for dt in (0.1, 0.05):
        ts, Xs = trayectoria(np.array([1.0, 0.0]), u, int(round(10 / dt)), dt)
        errores.append(abs(Xs[-1, 0] - np.cos(ts[-1])))
    assert errores[0] / errores[1] == pytest.approx(16, rel=0.15)


def test_trayectoria_de_la_fuente():
    """Con la fuente sola, dr/dt = 1/(2 pi r), así que r^2 = r0^2 + t/pi."""
    X0 = np.array([0.3, 0.0])
    ts, Xs = trayectoria(X0, lambda X, t: campo_fuente(X), 2000, 1e-3)
    r2 = (Xs ** 2).sum(axis=1)
    assert np.allclose(r2, 0.09 + ts / np.pi, rtol=1e-8)


def test_linea_de_corriente_en_flujo_estacionario_coincide_con_trayectoria():
    u = lambda X, t: campo_fuente(X)
    _, Xs = trayectoria(np.array([0.2, 0.1]), u, 500, 1e-3)
    _, ls = linea_de_corriente(np.array([0.2, 0.1]), u, 0.0, 500, 1e-3)
    assert np.allclose(Xs, ls)


def test_torbellino_no_cambia_el_radio():
    """La parte del torbellino es tangencial: r^2 sigue siendo r0^2 + t/pi."""
    ts, Xs = trayectoria(np.array([0.5, 0.0]), lambda X, t: u_ii(X, t, 5.0), 4000, 1e-3)
    assert np.allclose((Xs ** 2).sum(axis=1), 0.25 + ts / np.pi, rtol=1e-6)


def test_corona_inicial():
    X = corona_inicial(0.3, 31)
    assert X.shape == (31, 2)
    assert np.allclose(np.hypot(X[:, 0], X[:, 1]), 0.3)


def test_ginzburg_landau_sin_difusion_sigue_la_solucion_exacta():
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    u0 = 0.1 * np.cos(x)
    t, U = integrar_gl(u0, 1e-3, 8, mu=1, beta=1, D=0, cada=10)
    assert np.allclose(U, u_exacta_D0(u0[None, :], t[:, None], 1, 1), atol=1e-8)


def test_dealias_anula_los_modos_altos():
    k2 = np.arange(10.0) ** 2
    f = np.ones(10, dtype=complex)
    assert np.all(dealias(f, k2, 16)[k2 > 16] == 0)
    assert np.all(dealias(f, k2, 16)[k2 <= 16] == 1)


def test_burgers_no_viscoso_sigue_las_caracteristicas():
    """El gradiente máximo en x = 4 pi crece como (1/4) / (1 - t/4) hasta el choque en t = 4."""
    L, Nx, dt = 8 * np.pi, 512, 1e-3
    x, dx = np.linspace(0, L, Nx, retstep=True, endpoint=False)
    u = integrate_burgers(np.sin(x / 4), dx, dt, 2.0, 0.0)
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ux = np.real(np.fft.ifft(1j * k * np.fft.fft(u[-1])))
    assert -ux.min() == pytest.approx(0.25 / (1 - 2.0 / 4), rel=1e-3)


def test_balance_de_energia_de_burgers():
    L, Nx, dt, nu = 8 * np.pi, 512, 1e-3, 0.5
    x, dx = np.linspace(0, L, Nx, retstep=True, endpoint=False)
    u = integrate_burgers(np.sin(x / 4), dx, dt, 2.0, nu)
    dEdt, difus = balance(u, dx, dt)
    residuo = np.abs(dEdt + nu * difus)[1:-1] / np.abs(dEdt).max()
    assert residuo.max() < 1e-6


def test_soliton_de_kdv_conserva_forma_y_velocidad():
    L, Nx, dt, c = 50, 256, 5e-4, 2
    x, dx = np.linspace(0, L, Nx, retstep=True, endpoint=False)
    u = integrate_kdv(soliton(x, 0, c, 10, L), dx, dt, 2.0)
    assert np.max(np.abs(u[-1] - soliton(x, 2.0, c, 10, L))) < 1e-6
