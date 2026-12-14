# Fluid dynamics simulations

[Versión en español](README.es.md)

Two assignments from *Estructura de la Materia 1* (Fluid Physics), B.Sc. in Physics, Universidad de Buenos Aires, 2026, done in a group with Candela Gallo and Francisco Maresca. The first follows fluid particles in flows that change in time and then asks a neural network to learn one of those paths. The second solves three classic nonlinear wave equations with spectral methods. Everything is written in Python with NumPy and Matplotlib, plus PyTorch for the neural network.

![Streamlines of a source plus a decaying vortex](figures/lineas_de_corriente_ii.gif)

## Pathlines and streamlines in unsteady flows

When a flow changes in time, the path a particle actually follows (its pathline) is not the same as the streamlines you see in a snapshot. We studied three 2D flows, each a line source plus something that varies in time, written in dimensionless form:

- (i) a uniform stream that accelerates, $U(t) = \gamma_0 t$;
- (ii) a vortex whose circulation decays as $e^{-t/\tau}$, which leaves one free parameter $\varepsilon$, the vortex strength relative to the source;
- (iii) a uniform stream that oscillates, $U(t) = U_0 \cos(\omega t)$, with free parameter $\Omega$.

Pathlines and streamlines are both integrated with a fourth-order Runge–Kutta scheme from a ring of starting points around the source. In the animations the streamlines are drawn in blue and the starting points in black. In (ii), for example, the lines start as a tight spiral and straighten out as the vortex dies, until only the source is left. In (iii) the parameter $\Omega$ compares how fast the stream turns around with how fast the fluid responds: a slow oscillation produces two tidy fan shapes, one per direction, while a fast one averages out and looks almost like the source alone.

| (i) accelerating stream | (iii) oscillating stream, $\Omega = 1$ |
|---|---|
| ![](figures/lineas_de_corriente_i.gif) | ![](figures/lineas_de_corriente_iii.gif) |

## A physics-informed neural network

A physics-informed neural network (PINN) learns a function from a handful of data points, and is also penalized whenever it breaks the equation it should satisfy. Here the network takes $t$ and returns the position $(x, y)$ of one particle in flow (ii), with $\varepsilon = 5$, starting at $(0.5, 0)$, up to $T = 4$. The loss is

$$\mathcal{L} = \frac{1}{N_d}\sum_{i=1}^{N_d} \left|\mathbf{X}_\theta(t_i) - \mathbf{X}_i\right|^2 + \frac{\lambda}{N_f}\sum_{j=1}^{N_f} \left|\frac{d\mathbf{X}_\theta}{dt}(t_j) - \mathbf{u}\big(\mathbf{X}_\theta(t_j), t_j\big)\right|^2$$

where the first term fits $N_d$ points of the Runge–Kutta trajectory and the second asks the velocity of the network, obtained with automatic differentiation, to match the flow at $N_f$ collocation points. The base case is a tanh network with two hidden layers of 32 neurons, trained with Adam for 20,000 epochs, with $N_d = 10$, $N_f = 20$ and $\lambda = 10^{-4}$.

The data loss drops to about $10^{-7}$, and after 6,000 to 8,000 epochs extra training barely helps. Inside $[0, T]$ the error has minima right at the training points. Beyond $T$ nothing holds the network in place and the error grows steadily, reaching about 0.4 at $t = 12$. We then measured the mean extrapolation error $\varepsilon_M$ while changing one thing at a time:

![Mean extrapolation error vs. number of data points, physics weight and architecture](figures/pinn_sweeps.png)

- More data only helps up to $N_d \approx 6$: extra points inside $[0, T]$ say nothing about what happens after $T$.
- The number of collocation points barely matters at $\lambda = 10^{-4}$, because the physics term is too light to have an effect.
- Giving the physics more weight does help, and the best value was $\lambda = 10^{-2}$.
- With so few data points the architecture matters a lot. A single layer of 32 neurons extrapolated best, while a single layer of 16 was the worst, so depth by itself doesn't explain the result.

This notebook was run on Google Colab and keeps the outputs of that run; each training took about a minute.

## Nonlinear waves with spectral methods

The second assignment solves three 1D equations with periodic boundaries. Spatial derivatives are computed in Fourier space, where $\partial_x$ becomes a multiplication by $ik$, the nonlinear terms are evaluated on the grid with the 2/3 rule to avoid aliasing, and the Fourier coefficients are advanced in time with Runge–Kutta 4.

**Ginzburg–Landau**, $\partial_t u = \mu u - \beta u^3 + D\ \partial_x^2 u$, describes a system close to a phase transition. Without diffusion, each point relaxes to $\pm\sqrt{\mu/\beta}$ on its own and the numerical result matches the exact solution. With diffusion, each Fourier mode grows at a rate $\sigma(k) = \mu - D k^2$, so only long wavelengths survive. Diffusion also makes the problem stiff: the largest stable time step is set by the smallest scale on the grid, $\Delta t_{max} \approx 2.785/(D k_{max}^2 - \mu)$, which we confirmed by bisection ($1.1 \times 10^{-2}$ for $D = 1$ and $2.2 \times 10^{-3}$ for $D = 5$).

**Burgers**, $\partial_t u + u\ \partial_x u = \nu\ \partial_x^2 u$, is the simplest model where nonlinearity competes with viscosity. Starting from $u = \sin(x/4)$ without viscosity, the profile steepens and forms a shock at $t_b = 4$. The maximum slope follows the exact result $-1/(4-t)$ until the front becomes narrower than the grid. With viscosity the shock has a width of about $4\nu/\Delta u$. When that is smaller than the grid spacing ($\nu = 0.01$), Gibbs oscillations appear. The energy balance $dE/dt = -\nu \int (\partial_x u)^2 dx$ holds to a relative residual of $10^{-7}$.

![Inviscid Burgers: the profile steepens into a shock](figures/burgers_no_viscoso.gif)

**Korteweg–de Vries**, $\partial_t u + 6u\ \partial_x u + \partial_x^3 u = 0$, describes long waves in shallow water. Here dispersion balances the steepening, and the result is the soliton, a pulse that travels without changing shape. After travelling 20 units, the simulated soliton differs from the exact one by about $10^{-9}$. When a tall soliton catches up with a short one, they pass through each other and come out with the same shape and speed, only shifted in position. Theory predicts shifts of $+1.099$ and $-2.197$, and the simulation reproduces both to three significant figures. Energy is conserved to $10^{-12}$.

![Two KdV solitons: the tall one overtakes the short one](figures/kdv_dos_solitones.gif)

## Who did what

The problem statements, the skeleton of the integration functions, the network class with an example training loop, the dealiasing function and the animation helpers were provided by the course. The rest is ours: the Runge–Kutta scheme, the flows, the PINN training function and the sweeps, the spectral solvers and all the analysis.

## Revisiting the project

In 2026 I reorganized the two assignments for this repository. The code that was repeated across notebooks now lives in [`src/fluidsim`](src/fluidsim), and the notebooks call it while keeping the original analysis ([trajectories](notebooks/01_trayectorias_y_lineas_de_corriente.ipynb), [PINN](notebooks/02_pinn.ipynb), [spectral methods](notebooks/03_edps_pseudoespectrales.ipynb)). After the refactor I re-ran the notebooks and checked that every printed result matched the original ones. I also added the animations, the [tests](tests/test_fluidsim.py), which compare the solvers with exact solutions (Runge–Kutta order, Burgers before the shock, the energy balance, the soliton), and the English version of the sweep figure. The notebooks and comments are in Spanish, as we wrote them; the submissions as we handed them in are in [`original/`](original).

## Running it

```bash
pip install -r requirements.txt
python -m pytest
jupyter notebook notebooks/
```

The PINN notebook needs PyTorch and is easiest to run on Colab with the badge at its top.
