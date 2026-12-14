"""Gráficos: mapas espacio-temporales, perfiles y animaciones guardadas como GIF."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .integradores import linea_de_corriente


def espaciotemporal(ax, x, t, U, titulo="", vmax=None, cmap="RdBu_r"):
    """Mapa de u(x, t) con x horizontal y t vertical."""
    vmax = np.max(np.abs(U)) if vmax is None else vmax
    dxg = x[1] - x[0]
    im = ax.imshow(U, extent=[x[0], x[-1] + dxg, t[0], t[-1]], aspect="auto",
                   origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.set_title(titulo)
    return im


def perfiles(ax, x, t, U, tiempos_plot, titulo=""):
    """Perfiles u(x) en algunos tiempos."""
    cmap = plt.cm.viridis
    for j, tp in enumerate(tiempos_plot):
        i = np.argmin(np.abs(t - tp))
        ax.plot(x, U[i], ".-", c=cmap(j / max(len(tiempos_plot) - 1, 1)), label=fr"$t={t[i]:.1f}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u$")
    ax.set_title(titulo)
    ax.grid(alpha=0.3)


def gif_lineas_de_corriente(path, l0s, ts, u, N, ds, ext, titulo="", fps=6, dpi=80):
    """Calcula las líneas de corriente para cada tiempo de `ts` y las guarda como GIF."""
    lineas = [[linea_de_corriente(l0, u, t, N, ds)[1] for l0 in l0s] for t in ts]
    fig, ax = plt.subplots(figsize=(6, 6 * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 0.6),
                           constrained_layout=True)
    curvas = [ax.plot([], [], "-", color="#257de0", lw=1)[0] for _ in l0s]
    ax.plot(l0s[:, 0], l0s[:, 1], ".", color="#191919", ms=3)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xlabel("$x'$")
    ax.set_ylabel("$y'$")

    def frame(i):
        for c, l in zip(curvas, lineas[i]):
            c.set_data(l[:, 0], l[:, 1])
        ax.set_title(f"{titulo}   $t'={ts[i]:.2f}$", loc="left")
        return curvas

    FuncAnimation(fig, frame, frames=len(ts)).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


def gif_1d(path, x, U, t, titulo="", ylim=None, fps=15, dpi=80, xlabel="$x$", ylabel="$u$"):
    """Guarda la evolución de un campo 1D u(x, t) como GIF (una fila de U por cuadro)."""
    fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
    linea, = ax.plot(x, U[0], color="#257de0", lw=2)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(*(ylim or (U.min() - 0.1, U.max() + 0.1)))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

    def frame(i):
        linea.set_ydata(U[i])
        ax.set_title(f"{titulo}   $t={t[i]:.2f}$", loc="left")
        return (linea,)

    FuncAnimation(fig, frame, frames=len(t)).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
