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

## ¿Cuándo conviene usarlo?

**Cuando hay muchos datos y no se sabe dónde empieza la cola.** Lo habitual es fijar el umbral con una regla, como el cuantil 90 %. Si la cola empieza más arriba, esa regla puede fallar mucho; ParetoSwarm sube el umbral hasta encontrarla.

### Series largas: buscar el umbral ayuda

![Error en cuatro casos simulados](experimentos/resultados/umbral_casos.png)

**Simulaciones.** En tres casos diseñados para que la cola empiece por encima del cuantil 90 %, ParetoSwarm se equivoca entre 3 % y 10 %, y el umbral fijo del 90 %, entre 7 % y 133 %. En el caso de control, donde la regla ya es adecuada, rinden parecido.

**Datos reales.** Son 18 series diarias de lluvia, temperatura y nivel del mar, de al menos 50 años. Cada método ajusta con 30 años y se evalúa con los demás. La tabla compara el error absoluto de ParetoSwarm con el de cada alternativa al estimar el valor que se supera 1 de cada 1000 días:

| Alternativa | Series donde ParetoSwarm se equivoca menos | Cambio medio del error |
|---|---|---|
| Umbral fijo en el cuantil 80 % | 18 de 18 | -53 % |
| Umbral fijo en el cuantil 90 % | 18 de 18 | -29 % |
| Umbral fijo en el cuantil 95 % | 8 de 18 | +2 % |
| Bader et al. (2018), desde el 75 % | 12 de 18 | -15 % |
| Bader et al. (2018), desde el 90 % | 10 de 18 | +3 % |
| Murphy et al. (2025), desde el 0 % | 15 de 18 | -22 % |
| Murphy et al. (2025), desde el 90 % | 9 de 18 | +2 % |

- **Mejora a las reglas de 80 % y 90 % en todas las series.** Con el 95 % empata, pero no hizo falta saber de antemano que ese era un buen valor.
- **Empata con otros métodos automáticos si todos empiezan en el cuantil 90 %.** En estas series importa más dónde se empieza a buscar que la regla exacta.
- **La mejora depende de cómo se mida.** Con la pérdida de cuantil, la ventaja sobre el umbral fijo del 90 % es de 1,2 %.

### Si la cola empieza antes del umbral inicial, rinde peor

ParetoSwarm solo sube el umbral, así que conviene elegir bien dónde empezar. En los casos simulados que publicaron Murphy et al. (2025), la cola suele empezar mucho antes del cuantil 90 %:

| Método | Error respecto del de Murphy et al. |
|---|---|
| Murphy et al. (2025) | — |
| **ParetoSwarm desde el 5 %** | +12 % |
| Wadsworth (2016) | +14 % |
| Bader et al. (2018) | +28 % |
| **ParetoSwarm desde el 80 %** | +36 % |
| Umbral fijo en el cuantil 90 % | +49 % |
| Northrop et al. (2017) | +51 % |
| **ParetoSwarm desde el 90 %**, por defecto | +56 % |

El método de Murphy et al. es el mejor en estos casos. Para Murphy, Wadsworth y Northrop se usan los resultados de sus códigos originales. Si sospechás que la cola empieza antes, bajá `cuantil_inicial`.

Detalle: [`experimentos/umbral.ipynb`](experimentos/umbral.ipynb).

### Series cortas: equivale a una regla fija

Con pocos datos el umbral no tiene margen para subir. Con temperaturas de siete ciudades, un modelo por mes y 9 años de ajuste, unos 279 datos, ParetoSwarm empata con el umbral fijo:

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

Tardan unas dos horas en total.

```bash
git clone https://github.com/TomasMacrade/ParetoSwarm.git
cd ParetoSwarm
pip install -e ".[experimentos]"
python experimentos/umbral.py
python experimentos/casos_murphy.py
python experimentos/comparacion.py
```

Los datos se descargan al ejecutar las pruebas; no están incluidos en el repositorio. Provienen de la Oficina de Meteorología de Australia, recopilados por [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-07), y de la serie de The Battery, Nueva York, de los ejemplos de [`pyextremes`](https://github.com/georgebv/pyextremes-notebooks). Los casos simulados son del [repositorio de Murphy et al.](https://github.com/conor-murphy4/automated_threshold_selection)

## Tests

```bash
pip install -e ".[tests]"
pytest
```

También se ejecutan en GitHub en cada cambio.

## Limitaciones

- Con pocos excesos no mejora a un umbral fijo.
- Nunca baja del umbral inicial. Si la cola empieza antes, desperdicia datos.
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
- Murphy, C., Tawn, J. A. y Varty, Z. (2025). [Automated threshold selection and associated inference uncertainty for univariate extremes](https://doi.org/10.1080/00401706.2024.2421744). *Technometrics*, 67(2). Posterior a la tesis. Elige el umbral con remuestreo, sin tests.

La búsqueda de vecinos y la actualización de velocidades de PSO usan [`pyswarms`](https://github.com/ljvmiranda921/pyswarms).
