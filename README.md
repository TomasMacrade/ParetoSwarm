# ParetoSwarm

Detección automática de valores extremos en series temporales. Responde a la pregunta: **¿a partir de qué valor un dato es tan raro que solo se supera con probabilidad p?**

Implementa en Python el algoritmo de mi tesis de licenciatura, [*Detección automática de valores meteorológicos extremos en la cuenca Matanza-Riachuelo*](docs/tesis.pdf) (Universidad Nacional Guillermo Brown, 2023. Director: Dr. Juan Domingo González).

## Instalación

Requiere Python 3.10 o posterior.

```bash
pip install git+https://github.com/TomasMacrade/ParetoSwarm.git
```

## Uso

```python
import numpy as np
from paretoswarm import AjustadorPSO, DetectorExtremos

# Serie inventada: 2000 días de temperaturas
rng = np.random.default_rng(0)
temperaturas = rng.normal(25, 4, size=2000)
fechas = np.datetime64("2018-01-01") + np.arange(2000)

detector = DetectorExtremos(
    probabilidad=0.001,                  # se supera 1 de cada 1000 días
    distancia=4,                         # días que separan dos eventos
    cuantil_inicial=0.9,                 # dónde empieza a buscar el umbral
    agrupar="tests",                     # recomendado; ver «Cómo funciona»
    ajustador=AjustadorPSO(semilla=0),   # resultados reproducibles
)
detector.ajustar(temperaturas, tiempos=fechas)

detector.umbral_extremo_                 # valor a partir del cual es extremo
detector.predecir(temperaturas)          # True en cada dato extremo
detector.probabilidad_extremo([36, 37])  # probabilidad de superar cada valor
detector.resultado_umbral_               # umbral u, parámetros y tests
```

Para valores inusualmente bajos, usá `cola="inferior"`.

El modelo supone que la distribución no cambia en el tiempo. Si hay estacionalidad, conviene ajustar un detector por mes, como en la tesis.

## Cómo funciona

La idea es encontrar el umbral a partir del cual los datos se comportan como una cola, modelar esa cola y usarla para estimar valores extremos.

**1. Elegir el umbral**

- Empieza en un cuantil de los datos: el 90 %, salvo que se indique otro en `cuantil_inicial`.
- Toma los datos que superan el umbral. Según `agrupar`, usa todos o solo el máximo de cada grupo de datos cercanos en el tiempo.
- Les ajusta una distribución generalizada de Pareto (GPD), con optimización por enjambre de partículas (PSO) en su variante *local best*.
- Evalúa el ajuste con los tests de Anderson-Darling y Cramér-von Mises. Si alguno lo rechaza, sube un poco el umbral y repite.
- Se detiene en el primer umbral que pasa los tests. Si para seguir subiendo tuviera que quedarse con menos de `min_excesos` datos, vuelve al umbral inicial y muestra una advertencia. `resultado_umbral_.convergio` indica si se superaron los tests.

**2. Ajustar la cola**

- Con `agrupar="tests"`, vuelve a ajustar la GPD con todos los datos que superan el umbral elegido, sin agrupar.
- Con las otras opciones, conserva el ajuste de la etapa anterior.

**3. Estimar el valor extremo**

- Busca el valor que se supera con la `probabilidad` pedida.

### Qué se puede configurar

| Parámetro | Por defecto | Para qué sirve |
|---|---|---|
| `probabilidad` | `0.001` | Qué tan raro debe ser un valor para considerarse extremo |
| `cuantil_inicial` | `0.9` | Dónde empieza la búsqueda del umbral |
| `agrupar` | `"siempre"` | En qué pasos se agrupan los datos cercanos |
| `distancia` | `4` | Separación mínima entre grupos, en días si se indican fechas |
| `separacion` | igual a `distancia` | Cada cuántos datos se toman muestras para estimar la probabilidad del umbral |
| `significacion` | `0.25` | Exigencia de los tests: cuanto mayor, más fácil es que rechacen un umbral |
| `min_excesos` | `20` | Cantidad mínima de datos que debe conservar el umbral al subir |
| `cola` | `"superior"` | Buscar valores altos (`"superior"`) o bajos (`"inferior"`) |
| `ajustador` | PSO | Método para ajustar la GPD |

### ¿Dónde empezar a buscar?

El umbral puede subir, pero nunca baja de `cuantil_inicial`. Por eso conviene elegirlo según los datos:

- **Si la cola puede empezar antes del 90 %**, bajalo, por ejemplo a `0.8` o `0.5`. Así se aprovechan más datos.
- **Si lo bajás demasiado**, los tests pueden aceptar un umbral que todavía no es cola, sobre todo con pocos datos.

Ante la duda, probá con más de un valor y compará los resultados.

### ¿Agrupar los datos cercanos?

Los días de una ola de calor no son independientes. Agruparlos significa quedarse solo con el más extremo de cada ola. El parámetro `agrupar` define en qué pasos se hace:

| Opción | Al elegir el umbral | En el ajuste final |
|---|---|---|
| `"siempre"` | máximo de cada grupo | máximo de cada grupo |
| `"tests"` | máximo de cada grupo | todos los datos sobre el umbral |
| `"nunca"` | todos los datos sobre el umbral | todos los datos sobre el umbral |

- **`"siempre"` es el método de la tesis**, y el valor por defecto para reproducirla.
- **`"tests"` es la opción recomendada.** Fawcett y Walshaw (2007) muestran que usar solo los máximos puede sesgar las estimaciones, y proponen ajustar con todos los excesos. No conocía ese trabajo cuando escribí la tesis.
- **`"nunca"` es para datos independientes.** Los tests suponen independencia: si los datos dependen entre sí, tienden a rechazar de más (Gleser y Moore, 1983).

### Módulos

| Módulo | Contenido | Tesis |
|---|---|---|
| `paretoswarm.detector` | Algoritmo completo | 5.1 |
| `paretoswarm.dependencia` | Independencia y probabilidad del umbral | 2.3 y 2.4 |
| `paretoswarm.distribuciones` | GPD y verosimilitud | 2.2 y 3 |
| `paretoswarm.ajuste` | PSO *local best* | 3.3 |
| `paretoswarm.bondad` | Tests de bondad de ajuste | 4 |
| `paretoswarm.umbral` | Elección automática del umbral | 4 |

Cada módulo se puede usar por separado. Para reemplazar PSO por otro método, pasá en `ajustador` cualquier objeto con un método `ajustar` compatible con `AjustadorGPD`.

## Diferencias con la tesis

Este código es una reimplementación, no el original de 2023. Donde el texto y el pseudocódigo no coinciden, o faltaba un detalle:

- El umbral inicial es el cuantil 90 % (capítulo 5) y no el 80 % (capítulo 4). Es configurable.
- La opción `agrupar="tests"` no estaba en la tesis.
- Los excesos se normalizan antes de aplicar PSO, para que el resultado no dependa de la unidad de medida.
- PSO comprueba las restricciones sobre la posición nueva de cada partícula, como dice el texto.
- Los factores aleatorios de PSO se sortean en cada iteración, para cada partícula y parámetro.
- Los valores críticos se calculan con la teoría asintótica, en lugar de leerse de la tabla de Choulakian y Stephens.
- El umbral deja de subir si quedarían menos de 20 excesos independientes (`min_excesos`). Si no se superaron los tests, se usa el inicial.

## ¿Cuándo conviene usarlo?

**Cuando hay muchos datos y no se sabe dónde empieza la cola.** Lo habitual es fijar el umbral con una regla, como el cuantil 90 %. Si la cola empieza más arriba, esa regla puede fallar mucho; ParetoSwarm sube el umbral hasta encontrarla.

### Si la regla es mala, buscar el umbral evita errores grandes

![Error en cuatro casos simulados](experimentos/resultados/umbral_casos.png)

El gráfico usa el método de la tesis (`agrupar="siempre"`). En tres casos diseñados para que la cola empiece por encima del cuantil 90 %, ParetoSwarm se equivoca entre 3 % y 10 %, y el umbral fijo del 90 %, entre 7 % y 133 %. En el caso de control, donde la regla ya es adecuada, rinden parecido.

Con `agrupar="tests"` la conclusión es la misma: ParetoSwarm se equivoca entre 2 % y 4 %, y el umbral fijo del 90 %, entre 4 % y 121 %.

Detalle: [`experimentos/umbral.ipynb`](experimentos/umbral.ipynb).

### Ajustar con todos los excesos reduce el error casi a la mitad

Probé las opciones en 46 series diarias reales de ríos, lluvia, temperatura, viento, nivel del mar y finanzas. Para el valor que se supera 1 de cada 1000 días, `agrupar="tests"` tiene en promedio 43 % menos de error absoluto que el método de la tesis, y mejora en 40 de las 46 series. Con la pérdida de cuantil, que incluye el azar propio de los datos, la mejora es menor: 6 % en promedio, y menos de 1 % en la serie mediana.

![Error según el umbral y los datos del ajuste](experimentos/resultados/agrupamiento_umbral.png)

La tabla muestra el cambio medio del error de ParetoSwarm respecto de cada alternativa, y en cuántas series se equivoca menos. En cada columna, todos los métodos usan los mismos datos para el ajuste final:

| Alternativa | Con los máximos de cada grupo (tesis) | Con todos los excesos |
|---|---|---|
| Umbral fijo en el cuantil 80 % | -54 % (42 de 46) | -23 % (28 de 46) |
| Umbral fijo en el cuantil 90 % | -21 % (37 de 46) | -3 % (23 de 46) |
| Umbral fijo en el cuantil 95 % | +13 % (18 de 46) | +5 % (19 de 46) |
| Bader et al. (2018), desde el 90 % | -2 % (26 de 46) | -2 % (22 de 46) |
| Murphy et al. (2025), desde el 90 % | +7 % (19 de 46) | +3 % (18 de 46) |

- **Con el método de la tesis**, ParetoSwarm supera a las reglas de 80 % y 90 %.
- **Con todos los excesos, casi todos los métodos empatan en estas series.** Buena parte de la ventaja anterior venía del sesgo de los máximos, que es menor con umbrales altos. Buscar el umbral sirve sobre todo como protección para cuando la regla es mala, como en las simulaciones.
- **Agrupar en los tests casi no cambia la precisión.** Corrige el exceso de rechazos con datos dependientes, que en las simulaciones fue chico: cerca de 8 % en lugar de 5 %.

Detalle: [`experimentos/agrupamiento.ipynb`](experimentos/agrupamiento.ipynb).

### En contexto

La tesis es de 2023. Frente a un método automático disponible en ese momento, el de Bader et al. (2018), ParetoSwarm es competitivo en estas pruebas: empatan cuando ambos buscan desde el cuantil 90 %.

Después se publicó el de [Murphy, Tawn y Varty (2025)](https://doi.org/10.1080/00401706.2024.2421744), cuyo preprint es de octubre de 2023. En los casos simulados de esos autores, con datos independientes, su método estima mejor. La mayor parte de la diferencia se debe a que ahí la cola suele empezar mucho antes del cuantil 90 %, donde ParetoSwarm empieza a buscar: su error es 56 % mayor desde el 90 %, y 12 % mayor desde el 5 %. En las 46 series reales rinden parecido cuando ambos buscan desde el 90 %, con una leve ventaja para el de ellos.

Detalle: [`experimentos/murphy.ipynb`](experimentos/murphy.ipynb).

### Series cortas: equivale a una regla fija

Estas pruebas usan el método de la tesis. Con pocos datos el umbral no tiene margen para subir. Con temperaturas de siete ciudades, un modelo por mes y 9 años de ajuste, unos 279 datos, ParetoSwarm empata con el umbral fijo:

| Método | Error absoluto mediano (°C) | Error mediano (°C) | Errores de más de 10 °C |
|---|---|---|---|
| **ParetoSwarm** | 1,10 | -0,55 | 7 |
| Umbral automático + SciPy en lugar de PSO | 1,10 | -0,55 | 7 |
| POT con umbral en el cuantil 80 % + SciPy | 1,10 | -0,48 | 2 |
| POT con umbral en el cuantil 90 % + SciPy | 1,11 | -0,56 | 7 |
| POT con umbral en el cuantil 90 % + momentos ponderados | 1,33 | 0,18 | 9 |
| Máximos por bloque (GEV) | 1,18 | -0,45 | 65 |
| Distribución normal | 1,48 | 0,30 | 0 |
| Cuantil empírico | 1,06 | -0,90 | 0 |

En muestras chicas, PSO tiene una ventaja sobre SciPy: respeta siempre ξ ≥ -1. Con 15 excesos, SciPy no lo hace en entre el 8 % y el 42 % de las muestras simuladas, según ξ. Eso no cambió la precisión final, y PSO es entre 3 y 6 veces más lento.

Detalle: [`experimentos/comparacion.ipynb`](experimentos/comparacion.ipynb).

### Repetir las pruebas

Tardan unas tres horas en total.

```bash
git clone https://github.com/TomasMacrade/ParetoSwarm.git
cd ParetoSwarm
pip install -e ".[experimentos]"
python experimentos/umbral.py
python experimentos/murphy.py
python experimentos/agrupamiento.py
python experimentos/comparacion.py
```

Los datos se descargan al ejecutar las pruebas; no están incluidos en el repositorio. Provienen de la Oficina de Meteorología de Australia, recopilados por [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-07), y de la serie de The Battery, Nueva York, de los ejemplos de [`pyextremes`](https://github.com/georgebv/pyextremes-notebooks). Las demás series reales vienen de paquetes de R: `airGR`, `extRemes`, `FlowScreen`, `hydroTSM`, `hydrostats`, `ismev`, `lfstat`, `mev` y `qrmdata`. Los casos simulados de Murphy et al. son de [su repositorio](https://github.com/conor-murphy4/automated_threshold_selection).

## Tests

```bash
pip install -e ".[tests]"
pytest
```

También se ejecutan en GitHub en cada cambio.

## Limitaciones

- Con pocos excesos no mejora a un umbral fijo.
- Nunca baja del umbral inicial. Si la cola empieza antes del cuantil 90 %, desperdicia datos y puede estimar bastante peor que otros métodos automáticos. En ese caso conviene bajar `cuantil_inicial`.
- Se detiene en el primer umbral que pasa los tests, sin corregir por haber probado varios.
- No calcula intervalos de confianza. Con pocos excesos, la incertidumbre puede ser grande.
- Que los tests no rechacen el ajuste no demuestra que sea bueno, sobre todo con pocos datos.
- No incluye los datos de ACUMAR ni reproduce los resultados de la tesis.

## Antecedentes

El método combina técnicas ya publicadas:

- Choulakian, V. y Stephens, M. A. (2001). Goodness-of-fit tests for the generalized Pareto distribution. *Technometrics*, 43(4). Elección del umbral con tests de ajuste.
- Huang, Y. et al. (2019). [Generalized Pareto Model Based on Particle Swarm Optimization for Anomaly Detection](https://doi.org/10.1109/ACCESS.2019.2957806). *IEEE Access*, 7. Ajuste de la GPD con PSO.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer. Teoría general y tratamiento de la dependencia.

Trabajo relacionado, no citado en el texto de la tesis:

- Bader, B., Yan, J. y Zhang, X. (2018). [Automated threshold selection for extreme value analysis via ordered goodness-of-fit tests](https://doi.org/10.1214/17-AOAS1092). *Annals of Applied Statistics*, 12(1). Consultado para la tesis. Corrige además por hacer varios tests seguidos.
- Fawcett, L. y Walshaw, D. (2007). [Improved estimation for temporally clustered extremes](https://eprints.ncl.ac.uk/74527). *Environmetrics*, 18(2). Propone ajustar con todos los excesos. No lo conocía al escribir la tesis.
- Gleser, L. J. y Moore, D. S. (1983). [The Effect of Dependence on Chi-Squared and Empiric Distribution Tests of Fit](https://doi.org/10.1214/aos/1176346324). *Annals of Statistics*, 11(4). Muestra que estos tests rechazan de más con datos dependientes.
- Murphy, C., Tawn, J. A. y Varty, Z. (2025). [Automated threshold selection and associated inference uncertainty for univariate extremes](https://doi.org/10.1080/00401706.2024.2421744). *Technometrics*, 67(2). Posterior a la tesis. Elige el umbral con remuestreo, sin tests.

La búsqueda de vecinos y la actualización de velocidades de PSO usan [`pyswarms`](https://github.com/ljvmiranda921/pyswarms).

## Licencia

El código se distribuye con la [licencia MIT](LICENSE). La licencia no incluye la tesis ([`docs/tesis.pdf`](docs/tesis.pdf)): © 2023 Tomás Macrade, todos los derechos reservados. Se puede leer y citar, pero no modificar ni redistribuir sin permiso.

## Uso de IA

El desarrollo del código y las pruebas se hizo con ayuda de Claude, de Anthropic.
