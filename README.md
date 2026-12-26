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

1. Toma como umbral inicial el cuantil 90 % de los datos.
2. Agrupa los datos cercanos en el tiempo que superan el umbral y conserva el máximo de cada grupo.
3. Ajusta una distribución generalizada de Pareto (GPD) a los excesos, con optimización por enjambre de partículas (PSO) en su variante *local best*.
4. Evalúa el ajuste con los tests de Anderson-Darling y Cramér-von Mises. Si alguno lo rechaza, sube el umbral y vuelve al paso 2.
5. Si subir más dejaría menos de 20 excesos independientes, vuelve al umbral inicial y avisa con una advertencia. `resultado_umbral_.convergio` indica si se superaron los tests.
6. Con el umbral elegido, busca el valor que se supera con la probabilidad pedida.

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
- PSO comprueba las restricciones sobre la posición nueva de cada partícula, como dice el texto.
- Los factores aleatorios de PSO se sortean en cada iteración, para cada partícula y parámetro.
- Los valores críticos se calculan con la teoría asintótica, en lugar de leerse de la tabla de Choulakian y Stephens.
- El umbral deja de subir si quedarían menos de 20 excesos independientes (`min_excesos`). Si no se superaron los tests, se usa el inicial.

## Comparación con otros métodos

**En las pruebas hechas, ParetoSwarm rinde prácticamente igual que el POT clásico con umbral fijo; no mejor.**

Probé los métodos con temperaturas diarias de siete ciudades de Australia, casi todas desde 1910. Cada modelo mensual se ajusta con 9 años al azar y se evalúa con todos los demás: 1680 pruebas por método.

![Error de cada método](experimentos/resultados/error_temperaturas.png)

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

- **Umbral automático:** no mejoró la estimación. Con 9 años casi nunca llega a subir; con 30 años sube en el 36 % de los casos, pero el error no baja.
- **Umbral inicial:** empezar en el cuantil 80 % en lugar del 90 % tampoco mejoró los resultados de forma consistente.
- **PSO:** respeta siempre ξ ≥ -1. Con 15 excesos, SciPy no lo hace en entre el 8 % y el 42 % de las muestras simuladas, según ξ. A cambio, PSO es entre 3 y 6 veces más lento.
- **Convergencia:** superar los tests no garantiza una buena estimación.

El detalle, las series simuladas y las limitaciones están en [`experimentos/comparacion.ipynb`](experimentos/comparacion.ipynb). Para repetir las pruebas, que tardan unos 15 minutos:

```bash
git clone https://github.com/TomasMacrade/ParetoSwarm.git
cd ParetoSwarm
pip install -e ".[experimentos]"
python experimentos/comparacion.py
```

Datos: Oficina de Meteorología de Australia (BoM), recopilados por [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-07). Se descargan al ejecutar las pruebas; no están incluidos en el repositorio.

## Limitaciones

- No mostró ventajas de precisión sobre un POT con umbral fijo, y no se comparó con el método de Bader et al.
- No calcula intervalos de confianza. Con pocos excesos, la incertidumbre puede ser grande.
- Que los tests no rechacen el ajuste no demuestra que sea bueno, sobre todo con pocos datos.
- No incluye los datos de ACUMAR ni reproduce los resultados de la tesis.

## Antecedentes

El método combina técnicas ya publicadas:

- Choulakian, V. y Stephens, M. A. (2001). Goodness-of-fit tests for the generalized Pareto distribution. *Technometrics*, 43(4). Elección del umbral con tests de ajuste.
- Huang, Y. et al. (2019). [Generalized Pareto Model Based on Particle Swarm Optimization for Anomaly Detection](https://doi.org/10.1109/ACCESS.2019.2957806). *IEEE Access*, 7. Ajuste de la GPD con PSO.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer. Teoría general y tratamiento de la dependencia.

Trabajo relacionado, no citado en la tesis:

- Bader, B., Yan, J. y Zhang, X. (2018). [Automated threshold selection for extreme value analysis via ordered goodness-of-fit tests](https://doi.org/10.1214/17-AOAS1092). *Annals of Applied Statistics*, 12(1). Corrige además por hacer varios tests seguidos.

La búsqueda de vecinos y la actualización de velocidades de PSO usan [`pyswarms`](https://github.com/ljvmiranda921/pyswarms).
