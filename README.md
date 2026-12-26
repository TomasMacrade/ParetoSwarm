# ParetoSwarm

**English** | [Español](https://github.com/TomasMacrade/ParetoSwarm/blob/master/README.es.md)

![Extremely hot January days in Sydney, detected with ParetoSwarm](https://raw.githubusercontent.com/TomasMacrade/ParetoSwarm/master/docs/portada_en.png)

Automatic detection of extreme values in time series. It answers the question: **above what value is a data point so rare that it is only exceeded with probability p?**

It is a Python implementation of the algorithm from my undergraduate thesis (*tesis de licenciatura*), [*Detección automática de valores meteorológicos extremos en la cuenca Matanza-Riachuelo*](https://github.com/TomasMacrade/ParetoSwarm/blob/master/docs/tesis.pdf) (Universidad Nacional Guillermo Brown, Argentina, 2023. Advisor: Dr. Juan Domingo González).

> The library is in English. The thesis, the notebooks and the charts are in Spanish.

## Installation

Requires Python 3.10 or later.

```bash
pip install git+https://github.com/TomasMacrade/ParetoSwarm.git
```

## Usage

```python
import numpy as np
from paretoswarm import ExtremeDetector, PSOFitter

# Made-up series: 2000 days of temperatures
rng = np.random.default_rng(0)
temperatures = rng.normal(25, 4, size=2000)
dates = np.datetime64("2018-01-01") + np.arange(2000)

detector = ExtremeDetector(
    probability=0.001,          # exceeded on 1 in 1000 days
    distance=4,                 # days separating two events
    initial_quantile=0.9,       # where the threshold search starts
    fitter=PSOFitter(seed=0),   # reproducible results
)
detector.fit(temperatures, times=dates)

detector.extreme_threshold_                # value above which a point is extreme
detector.predict(temperatures)             # True for each extreme point
detector.exceedance_probability([36, 37])  # probability of exceeding each value
detector.threshold_result_                 # threshold u, parameters and tests
```

For unusually low values, use `tail="lower"`.

The model assumes that the distribution does not change over time. If there is seasonality, it is better to fit one detector per month, as in the thesis.

## How it works

The idea is to find the threshold above which the data behave like a tail, model that tail, and use it to estimate extreme values.

**1. Choose the threshold**

- It starts at a quantile of the data: 90%, unless another one is given in `initial_quantile`.
- It takes the data above the threshold. Depending on `decluster`, it uses all of them or only the maximum of each cluster of points close in time.
- It fits a generalized Pareto distribution (GPD) to them, using the *local best* variant of particle swarm optimization (PSO).
- It checks the fit with the Anderson-Darling and Cramér-von Mises tests. If either rejects it, it raises the threshold slightly and tries again.
- It stops at the first threshold that passes the tests. If going higher would leave fewer than `min_excesses` points, it goes back to the initial threshold and shows a warning. `threshold_result_.converged` tells you whether the tests were passed.

**2. Fit the tail**

- With `decluster="tests"`, it fits the GPD again using all the data above the chosen threshold, without clustering.
- With the other options, it keeps the fit from the previous step.

**3. Estimate the extreme value**

- It finds the value that is exceeded with the requested `probability`.

### What you can configure

| Parameter | Default | What it does |
|---|---|---|
| `probability` | `0.001` | How rare a value must be to count as extreme |
| `initial_quantile` | `0.9` | Where the threshold search starts |
| `decluster` | `"tests"` | In which steps nearby points are clustered |
| `distance` | `4` | Minimum separation between clusters, in days if dates are given |
| `spacing` | same as `distance` | How many points apart to sample when estimating the probability of the threshold |
| `significance` | `0.25` | How strict the tests are: the higher it is, the more easily they reject a threshold |
| `min_excesses` | `20` | Minimum number of points the threshold must keep as it rises |
| `tail` | `"upper"` | Look for high (`"upper"`) or low (`"lower"`) values |
| `fitter` | PSO | Method used to fit the GPD |

### Where should the search start?

The threshold can rise, but it never goes below `initial_quantile`. So it is best to choose it based on your data:

- **If the tail may start below the 90% quantile**, lower it, for example to `0.8` or `0.5`. This makes use of more data.
- **If you lower it too much**, the tests may accept a threshold that is not in the tail yet, especially with little data.

When in doubt, try more than one value and compare the results.

### Should nearby points be clustered?

The days of a heat wave, for example, are not independent. Clustering them means keeping only the most extreme day of each wave. The `decluster` parameter sets the steps in which this is done:

| Option | When choosing the threshold | In the final fit |
|---|---|---|
| `"always"` | maximum of each cluster | maximum of each cluster |
| `"tests"` | maximum of each cluster | all the data above the threshold |
| `"never"` | all the data above the threshold | all the data above the threshold |

- **`"always"` is the method from the thesis.** Use it to reproduce the thesis.
- **`"tests"` is the recommended option, and the default.** Fawcett and Walshaw (2007) show that using only the maxima can bias the estimates, and propose fitting all the excesses. I did not know that paper when I wrote the thesis, but I included the idea in this implementation.
- **`"never"` is for independent data.** The tests assume independence: if the data are dependent, they tend to reject too often (Gleser and Moore, 1983).

### Modules

| Module | Contents | Thesis section |
|---|---|---|
| `paretoswarm.detector` | Full algorithm | 5.1 |
| `paretoswarm.dependence` | Independence and probability of the threshold | 2.3 and 2.4 |
| `paretoswarm.distributions` | GPD and likelihood | 2.2 and 3 |
| `paretoswarm.fitting` | *Local best* PSO | 3.3 |
| `paretoswarm.goodness_of_fit` | Goodness-of-fit tests | 4 |
| `paretoswarm.threshold` | Automatic threshold selection | 4 |

Each module can be used on its own. To replace PSO with another method, pass as `fitter` any object with a `fit` method compatible with `GPDFitter`.

## Differences from the thesis

This code is a reimplementation, not the original from 2023, so there are some changes:

- The default option, `decluster="tests"`, was not in the thesis.
- Excesses are normalized before applying PSO, so that the result does not depend on the unit of measurement.
- The random factors in PSO are drawn at every iteration, for each particle and parameter.
- Critical values are computed from asymptotic theory instead of being read from the table by Choulakian and Stephens.
- The threshold stops rising if fewer than 20 independent excesses would remain (`min_excesses`). If the tests were not passed, the initial threshold is used.

## When is it useful?

**When there is plenty of data and you do not know where the tail starts.** The usual approach is to set the threshold with a rule, such as the 90% quantile. If the tail starts higher up, that rule can fail badly; ParetoSwarm raises the threshold until it finds the tail.

### If the rule is wrong, searching for the threshold avoids large errors

![Error in four simulated cases](https://raw.githubusercontent.com/TomasMacrade/ParetoSwarm/master/experimentos/resultados/umbral_casos_todos.png)

*Median error when estimating the value exceeded 1 in 1000 times, in 60 simulated series of 10,000 points. From left to right: control (exponential), different tail above the 95% quantile, mixture with 5% from another population, and mixture with 2%. "Desde" means "starting at"; "umbral fijo" means "fixed threshold".*

The chart uses the recommended option, `decluster="tests"`. In the three cases designed so that the tail starts above the 90% quantile, ParetoSwarm starting at 90% has an error of 2% to 5%, while the fixed 90% threshold has an error of 4% to 121%. In the control case, where the rule is already adequate, they perform similarly.

With the method from the thesis, `decluster="always"`, the error of ParetoSwarm is larger, from 3% to 10%, but the conclusion is the same: the error of the fixed 90% threshold ranges from 7% to 133%.

Details: [`experimentos/umbral.ipynb`](https://github.com/TomasMacrade/ParetoSwarm/blob/master/experimentos/umbral.ipynb).

### Its results are similar to the state of the art

There are other methods that choose the threshold automatically. I compared ParetoSwarm with two that represent the state of the art well:

- **[Bader et al. (2018)](https://doi.org/10.1214/17-AOAS1092)** also uses goodness-of-fit tests, but tries many thresholds and corrects for running several tests in a row. It already existed when I wrote the thesis, in 2023.
- **[Murphy et al. (2025)](https://doi.org/10.1080/00401706.2024.2421744)** does not use tests: it chooses the threshold at which the quantiles of the model are closest to the data. It came after the thesis; the preprint is from October 2023.

The comparison uses 46 real daily series of rivers, rainfall, temperature, wind, sea level and finance. Each method is fitted on some of the years and estimates the value exceeded on 1 in 1000 days. The error is the difference from the value observed in the remaining years, as a percentage of that value.

| Method | Typical error (median) | Series where ParetoSwarm has a smaller error |
|---|---|---|
| **ParetoSwarm** | **10.1%** | – |
| Bader et al. (2018) | 11.5% | 22 of 46 |
| Murphy et al. (2025) | 11.4% | 20 of 46 |

All three start searching at the 90% quantile and fit the tail with all the excesses. ParetoSwarm is the library as is, with `decluster="tests"` and PSO in every fit. The other two fit the tail by maximum likelihood.

- **They perform similarly.** The typical error of ParetoSwarm is slightly smaller, but series by series Bader has a smaller error in 24 of 46, and Murphy in 26.
- **Murphy is better when the tail starts below the 90% quantile**, as in most of the cases simulated by its authors, with independent data. There, the error of ParetoSwarm is 56% larger if it starts at 90%, and 12% larger if it starts at 5%.

Details: [`experimentos/agrupamiento.ipynb`](https://github.com/TomasMacrade/ParetoSwarm/blob/master/experimentos/agrupamiento.ipynb) and [`experimentos/murphy.ipynb`](https://github.com/TomasMacrade/ParetoSwarm/blob/master/experimentos/murphy.ipynb).

### Fitting all the excesses cuts the error almost in half

On the same 46 series, the absolute error with `decluster="tests"` is on average 43% smaller than with the method from the thesis, `decluster="always"`, and it improves in 40 of them. The typical error of ParetoSwarm drops from 17.1% to 10.1%. With the quantile loss, which includes the randomness of the data themselves, the improvement is smaller: 6% on average, and less than 1% in the median series.

![Error by threshold and by the data used in the fit](https://raw.githubusercontent.com/TomasMacrade/ParetoSwarm/master/experimentos/resultados/agrupamiento_umbral.png)

*Median absolute error (%) by the quantile used as threshold, in 46 real series, for the value exceeded on 1 in 1000 days. Gray: fit with the maximum of each cluster. Blue: fit with all the excesses.*

- **The improvement is not exclusive to ParetoSwarm.** The other methods also have smaller errors when fitting all the excesses.
- **Clustering in the tests barely changes the accuracy.** It corrects the excess of rejections with dependent data, which was small in the simulations: about 8% instead of 5%.

Details: [`experimentos/agrupamiento.ipynb`](https://github.com/TomasMacrade/ParetoSwarm/blob/master/experimentos/agrupamiento.ipynb).

### Reproducing the experiments

They may take a few hours.

```bash
git clone https://github.com/TomasMacrade/ParetoSwarm.git
cd ParetoSwarm
pip install -e ".[experimentos]"
python experimentos/umbral.py
python experimentos/murphy.py
python experimentos/agrupamiento.py
```

The data are downloaded when the experiments run; they are not included in the repository. They come from the Australian Bureau of Meteorology, compiled by [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-07), and from the series for The Battery, New York, in the [`pyextremes`](https://github.com/georgebv/pyextremes-notebooks) examples. The other real series come from R packages: `airGR`, `extRemes`, `FlowScreen`, `hydroTSM`, `hydrostats`, `ismev`, `lfstat`, `mev` and `qrmdata`. The simulated cases of Murphy et al. are from [their repository](https://github.com/conor-murphy4/automated_threshold_selection).

## Tests

```bash
pip install -e ".[tests]"
pytest
```

They also run on GitHub on every change.

## Limitations

- With few excesses, it does not improve on a fixed threshold.
- It stops at the first threshold that passes the tests, without correcting for having tried several.
- The fact that the tests do not reject the fit does not prove that it is good, especially with little data.

## Background

The method combines published techniques:

- Choulakian, V. and Stephens, M. A. (2001). Goodness-of-fit tests for the generalized Pareto distribution. *Technometrics*, 43(4). Choosing the threshold with goodness-of-fit tests.
- Huang, Y. et al. (2019). [Generalized Pareto Model Based on Particle Swarm Optimization for Anomaly Detection](https://doi.org/10.1109/ACCESS.2019.2957806). *IEEE Access*, 7. Fitting the GPD with PSO.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer. General theory and treatment of dependence.

Related work, not cited in the text of the thesis:

- Bader, B., Yan, J. and Zhang, X. (2018). [Automated threshold selection for extreme value analysis via ordered goodness-of-fit tests](https://doi.org/10.1214/17-AOAS1092). *Annals of Applied Statistics*, 12(1). Consulted for the thesis. It also corrects for running several tests in a row.
- Fawcett, L. and Walshaw, D. (2007). [Improved estimation for temporally clustered extremes](https://eprints.ncl.ac.uk/74527). *Environmetrics*, 18(2). Proposes fitting all the excesses. I did not know it when I wrote the thesis.
- Gleser, L. J. and Moore, D. S. (1983). [The Effect of Dependence on Chi-Squared and Empiric Distribution Tests of Fit](https://doi.org/10.1214/aos/1176346324). *Annals of Statistics*, 11(4). Shows that these tests reject too often with dependent data.
- Murphy, C., Tawn, J. A. and Varty, Z. (2025). [Automated threshold selection and associated inference uncertainty for univariate extremes](https://doi.org/10.1080/00401706.2024.2421744). *Technometrics*, 67(2). Published after the thesis. It chooses the threshold by resampling, without tests.

The neighbor search and the velocity updates in PSO use [`pyswarms`](https://github.com/ljvmiranda921/pyswarms).

## License

The code is distributed under the [MIT license](https://github.com/TomasMacrade/ParetoSwarm/blob/master/LICENSE). The license does not cover the thesis ([`docs/tesis.pdf`](https://github.com/TomasMacrade/ParetoSwarm/blob/master/docs/tesis.pdf)): © 2023 Tomás Macrade, all rights reserved. It may be read and cited, but not modified or redistributed without permission.

## Use of AI

The code and the experiments were developed with the help of Claude, by Anthropic.
