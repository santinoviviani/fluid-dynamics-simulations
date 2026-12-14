# Simulaciones de dinámica de fluidos

[English version](README.md)

Dos entregas de *Estructura de la Materia 1* (Física de Fluidos), Licenciatura en Ciencias Físicas, Universidad de Buenos Aires, 2026, hechas en grupo con Candela Gallo y Francisco Maresca. En la primera seguimos partículas de fluido en flujos que cambian con el tiempo y después le pedimos a una red neuronal que aprenda una de esas trayectorias. En la segunda resolvemos tres ecuaciones clásicas de ondas no lineales con métodos espectrales. Todo está escrito en Python con NumPy y Matplotlib, y PyTorch para la red neuronal.

![Líneas de corriente de una fuente más un torbellino que se apaga](figures/lineas_de_corriente_ii.gif)

## Trayectorias y líneas de corriente en flujos no estacionarios

Cuando un flujo cambia con el tiempo, el camino que sigue de verdad una partícula (su trayectoria) no coincide con las líneas de corriente que se ven en una foto instantánea. Estudiamos tres flujos en 2D, cada uno formado por una fuente lineal más algo que varía en el tiempo, escritos en forma adimensional:

- (i) una corriente uniforme que acelera, $U(t) = \gamma_0 t$;
- (ii) un torbellino cuya circulación decae como $e^{-t/\tau}$, que deja un parámetro libre $\varepsilon$, la intensidad del torbellino respecto de la fuente;
- (iii) una corriente uniforme que oscila, $U(t) = U_0 \cos(\omega t)$, con parámetro libre $\Omega$.

Las trayectorias y las líneas de corriente se integran con un Runge–Kutta de orden 4 desde una corona de puntos alrededor de la fuente. En las animaciones las líneas de corriente están en azul y los puntos de partida en negro. En (ii), por ejemplo, las líneas arrancan como una espiral cerrada y se van enderezando a medida que el torbellino se apaga, hasta que solo queda la fuente. En (iii) el parámetro $\Omega$ compara qué tan rápido se da vuelta la corriente con qué tan rápido responde el fluido: una oscilación lenta da dos abanicos prolijos, uno para cada sentido, y una rápida se promedia y se parece mucho a la fuente sola.

| (i) corriente acelerada | (iii) corriente oscilante, $\Omega = 1$ |
|---|---|
| ![](figures/lineas_de_corriente_i.gif) | ![](figures/lineas_de_corriente_iii.gif) |

## Una red neuronal informada por la física

Una red neuronal informada por la física (PINN) aprende una función a partir de pocos datos y, además, se la penaliza cada vez que no cumple la ecuación que debería cumplir. Acá la red recibe $t$ y devuelve la posición $(x, y)$ de una partícula en el flujo (ii), con $\varepsilon = 5$, partiendo de $(0.5, 0)$, hasta $T = 4$. La pérdida es

$$\mathcal{L} = \frac{1}{N_d}\sum_{i=1}^{N_d} \left|\mathbf{X}_\theta(t_i) - \mathbf{X}_i\right|^2 + \frac{\lambda}{N_f}\sum_{j=1}^{N_f} \left|\frac{d\mathbf{X}_\theta}{dt}(t_j) - \mathbf{u}\big(\mathbf{X}_\theta(t_j), t_j\big)\right|^2$$

donde el primer término ajusta $N_d$ puntos de la trayectoria de Runge–Kutta y el segundo le pide a la velocidad de la red, calculada con diferenciación automática, que coincida con el flujo en $N_f$ puntos de colocación. El caso base es una red con activación tanh y dos capas ocultas de 32 neuronas, entrenada con Adam durante 20000 épocas, con $N_d = 10$, $N_f = 20$ y $\lambda = 10^{-4}$.

| Convergencia | Extrapolación |
|---|---|
| ![Pérdida de datos y de física en función de la época](figures/pinn_convergencia.png) | ![Error de la red en función del tiempo](figures/pinn_extrapolacion.png) |

La pérdida de datos (azul) baja hasta unos $10^{-7}$ y la de física (naranja) sigue bajando más despacio; a partir de las 6000 a 8000 épocas seguir entrenando casi no aporta. Dentro de $[0, T]$ el error tiene mínimos justo en los puntos de entrenamiento. Pasado $T$ no queda nada que sostenga a la red y el error crece sin parar, hasta unos 0.4 en $t = 12$. Extender los puntos de física hasta $2T$ (naranja) da prácticamente lo mismo que dejarlos en $[0, T]$ (azul). Después medimos el error medio de extrapolación $\varepsilon_M$ cambiando una cosa por vez:

![Error medio de extrapolación según la cantidad de datos, el peso de la física y la arquitectura](figures/pinn_barridos.png)

- Más datos ayudan solo hasta $N_d \approx 6$: los puntos extra dentro de $[0, T]$ no dicen nada sobre lo que pasa después de $T$.
- La cantidad de puntos de colocación casi no importa con $\lambda = 10^{-4}$, porque el término de física pesa demasiado poco como para influir.
- Darle más peso a la física sí ayuda, y el mejor valor fue $\lambda = 10^{-2}$.
- Con tan pocos datos la arquitectura importa mucho. Una sola capa de 32 neuronas fue la que mejor extrapoló y una sola capa de 16 la peor, así que la profundidad por sí sola no explica el resultado.

Este notebook se corrió en Google Colab y conserva las salidas de esa ejecución; cada entrenamiento tardó alrededor de un minuto.

## Ondas no lineales con métodos espectrales

La segunda entrega resuelve tres ecuaciones en 1D con condiciones de contorno periódicas. Las derivadas espaciales se calculan en el espacio de Fourier, donde $\partial_x$ pasa a ser una multiplicación por $ik$, los términos no lineales se evalúan en la grilla con la regla de 2/3 para evitar el aliasing, y los coeficientes de Fourier avanzan en el tiempo con Runge–Kutta 4.

**Ginzburg–Landau**, $\partial_t u = \mu u - \beta u^3 + D\ \partial_x^2 u$, describe un sistema cerca de una transición de fase. Sin difusión, cada punto relaja por su cuenta a $\pm\sqrt{\mu/\beta}$ y el resultado numérico coincide con la solución exacta. Con difusión, cada modo de Fourier crece con tasa $\sigma(k) = \mu - D k^2$, así que solo sobreviven las longitudes de onda largas. La difusión también vuelve rígido el problema: el paso temporal máximo estable lo fija la escala más chica de la grilla, $\Delta t_{max} \approx 2.785/(D k_{max}^2 - \mu)$, cosa que confirmamos por bisección ($1.1 \times 10^{-2}$ para $D = 1$ y $2.2 \times 10^{-3}$ para $D = 5$).

**Burgers**, $\partial_t u + u\ \partial_x u = \nu\ \partial_x^2 u$, es el modelo más simple donde la no linealidad compite con la viscosidad. Partiendo de $u = \sin(x/4)$ y sin viscosidad, el perfil se empina y forma un choque en $t_b = 4$. La pendiente máxima sigue el resultado exacto $-1/(4-t)$ hasta que el frente se vuelve más angosto que la grilla. Con viscosidad el choque tiene un ancho de unos $4\nu/\Delta u$. Cuando ese ancho es menor que el paso de la grilla ($\nu = 0.01$) aparecen oscilaciones de Gibbs. El balance de energía $dE/dt = -\nu \int (\partial_x u)^2 dx$ se cumple con un residuo relativo de $10^{-7}$.

![Burgers sin viscosidad: el perfil se empina hasta formar un choque](figures/burgers_no_viscoso.gif)

**Korteweg–de Vries**, $\partial_t u + 6u\ \partial_x u + \partial_x^3 u = 0$, describe ondas largas en aguas poco profundas. Acá la dispersión compensa el empinamiento y el resultado es el solitón, un pulso que viaja sin cambiar de forma. Después de recorrer 20 unidades, el solitón simulado difiere del exacto en unos $10^{-9}$. Cuando un solitón alto alcanza a uno bajo, se atraviesan y salen con la misma forma y velocidad, solo corridos en posición. La teoría predice corrimientos de $+1.099$ y $-2.197$, y la simulación reproduce los dos con tres cifras. La energía se conserva al nivel de $10^{-12}$.

![Dos solitones de KdV: el alto pasa al bajo](figures/kdv_dos_solitones.gif)

## Quién hizo qué

Los enunciados, la estructura de las funciones de integración, la clase de la red con un ejemplo de bucle de entrenamiento, la función de dealiasing y las funciones de animación eran de la cátedra. El resto es nuestro: el esquema de Runge–Kutta, los flujos, la función de entrenamiento de la PINN y los barridos, los métodos espectrales y todo el análisis.

## Retomando el proyecto

En 2026 reorganicé las dos entregas para este repositorio. El código que se repetía entre notebooks ahora está en [`src/fluidsim`](src/fluidsim), y los notebooks lo usan manteniendo el análisis original ([trayectorias](notebooks/01_trayectorias_y_lineas_de_corriente.ipynb), [PINN](notebooks/02_pinn.ipynb), [métodos espectrales](notebooks/03_edps_pseudoespectrales.ipynb)). Después de reorganizarlo volví a correr los notebooks y verifiqué que todos los resultados impresos coincidieran con los originales. También agregué las animaciones y los [tests](tests/test_fluidsim.py), que comparan los métodos con soluciones exactas (orden de Runge–Kutta, Burgers antes del choque, el balance de energía, el solitón). Las entregas tal como las presentamos están en [`original/`](original).

## Cómo correrlo

```bash
pip install -r requirements.txt
python -m pytest
jupyter notebook notebooks/
```

El notebook de la PINN necesita PyTorch y lo más fácil es abrirlo en Colab con el botón que tiene arriba.
