# ParetoSwarm

[English](README.md) | **Español**

![Días de enero extremadamente calurosos en Sídney, detectados con ParetoSwarm](docs/portada.png)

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

Por ejemplo, los días de una ola de calor no son independientes. Agruparlos significa quedarse solo con el más extremo de cada ola. El parámetro `agrupar` define en qué pasos se hace:

| Opción | Al elegir el umbral | En el ajuste final |
|---|---|---|
| `"siempre"` | máximo de cada grupo | máximo de cada grupo |
| `"tests"` | máximo de cada grupo | todos los datos sobre el umbral |
| `"nunca"` | todos los datos sobre el umbral | todos los datos sobre el umbral |

- **`"siempre"` es el método de la tesis**, y el valor por defecto para reproducirla.
- **`"tests"` es la opción recomendada.** Fawcett y Walshaw (2007) muestran que usar solo los máximos puede sesgar las estimaciones, y proponen ajustar con todos los excesos. No conocía ese trabajo cuando escribí la tesis, pero lo incluí en esta implementación.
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

Este código es una reimplementación, no el original de 2023. Esto implica que hay cambios:

- La opción `agrupar="tests"` no estaba en la tesis.
- Los excesos se normalizan antes de aplicar PSO, para que el resultado no dependa de la unidad de medida.
- Los factores aleatorios de PSO se sortean en cada iteración, para cada partícula y parámetro.
- Los valores críticos se calculan con la teoría asintótica, en lugar de leerse de la tabla de Choulakian y Stephens.
- El umbral deja de subir si quedarían menos de 20 excesos independientes (`min_excesos`). Si no se superaron los tests, se usa el inicial.

## ¿Cuándo conviene usarlo?

**Cuando hay muchos datos y no se sabe dónde empieza la cola.** Lo habitual es fijar el umbral con una regla, como el cuantil 90 %. Si la cola empieza más arriba, esa regla puede fallar mucho; ParetoSwarm sube el umbral hasta encontrarla.

### Si la regla es mala, buscar el umbral evita errores grandes

![Error en cuatro casos simulados](experimentos/resultados/umbral_casos_todos.png)

El gráfico usa la opción recomendada, `agrupar="tests"`. En los tres casos diseñados para que la cola empiece por encima del cuantil 90 %, ParetoSwarm desde el 90 % se equivoca entre 2 % y 5 %, y el umbral fijo del 90 %, entre 4 % y 121 %. En el caso de control, donde la regla ya es adecuada, rinden parecido.

Con el método de la tesis, `agrupar="siempre"`, el error de ParetoSwarm es mayor, entre 3 % y 10 %, pero la conclusión es la misma: el umbral fijo del 90 % se equivoca entre 7 % y 133 %.

Detalle: [`experimentos/umbral.ipynb`](experimentos/umbral.ipynb).

### Da resultados parecidos a los del estado del arte

Hay otros métodos que eligen el umbral automáticamente. Comparé ParetoSwarm con dos que representan bien el estado del arte:

- **[Bader et al. (2018)](https://doi.org/10.1214/17-AOAS1092)** también usa tests de bondad de ajuste, pero prueba muchos umbrales y corrige por hacer varios tests seguidos. Ya existía cuando escribí la tesis, de 2023.
- **[Murphy et al. (2025)](https://doi.org/10.1080/00401706.2024.2421744)** no usa tests: elige el umbral donde los cuantiles del modelo quedan más cerca de los datos. Es posterior a la tesis; el preprint es de octubre de 2023.

La prueba usa 46 series diarias reales de ríos, lluvia, temperatura, viento, nivel del mar y finanzas. Cada método se ajusta con una parte de los años y estima el valor que se supera 1 de cada 1000 días. El error es la diferencia con el valor observado en los años restantes, como porcentaje de ese valor.

| Método | Error típico (mediana) | Series en que ParetoSwarm se equivoca menos |
|---|---|---|
| **ParetoSwarm** | **10,1 %** | – |
| Bader et al. (2018) | 11,5 % | 22 de 46 |
| Murphy et al. (2025) | 11,4 % | 20 de 46 |

Los tres buscan desde el cuantil 90 % y ajustan la cola con todos los excesos. ParetoSwarm es la librería tal cual, con `agrupar="tests"` y PSO en todos los ajustes. Los otros dos ajustan la cola por máxima verosimilitud.

- **Rinden parecido.** El error típico de ParetoSwarm es algo menor, pero serie por serie Bader se equivoca menos en 24 de 46 y Murphy, en 26.

- **Murphy es mejor cuando la cola empieza antes del cuantil 90 %**, como en la mayoría de los casos simulados por sus autores, con datos independientes. Ahí el error de ParetoSwarm es 56 % mayor si busca desde el 90 %, y 12 % mayor si busca desde el 5 %.

Detalle: [`experimentos/agrupamiento.ipynb`](experimentos/agrupamiento.ipynb) y [`experimentos/murphy.ipynb`](experimentos/murphy.ipynb).

### Ajustar con todos los excesos reduce el error casi a la mitad

En las mismas 46 series, `agrupar="tests"` tiene en promedio 43 % menos de error absoluto que el método de la tesis, `agrupar="siempre"`, y mejora en 40. El error típico de ParetoSwarm baja de 17,1 % a 10,1 %. Con la pérdida de cuantil, que incluye el azar propio de los datos, la mejora es menor: 6 % en promedio, y menos de 1 % en la serie mediana.

![Error según el umbral y los datos del ajuste](experimentos/resultados/agrupamiento_umbral.png)

- **La mejora no es exclusiva de ParetoSwarm.** Los demás métodos también se equivocan menos al ajustar con todos los excesos.
- **Agrupar en los tests casi no cambia la precisión.** Corrige el exceso de rechazos con datos dependientes, que en las simulaciones fue chico: cerca de 8 % en lugar de 5 %.

Detalle: [`experimentos/agrupamiento.ipynb`](experimentos/agrupamiento.ipynb).

### Repetir las pruebas

Pueden tardar unas horas.

```bash
git clone https://github.com/TomasMacrade/ParetoSwarm.git
cd ParetoSwarm
pip install -e ".[experimentos]"
python experimentos/umbral.py
python experimentos/murphy.py
python experimentos/agrupamiento.py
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
- Se detiene en el primer umbral que pasa los tests, sin corregir por haber probado varios.
- Que los tests no rechacen el ajuste no demuestra que sea bueno, sobre todo con pocos datos.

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
