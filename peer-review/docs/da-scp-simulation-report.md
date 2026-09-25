# Simulation study DA-SCP

## Дизайн

Зафиксированное исследование использует \(\alpha=0.1\), четыре seeds и 400
репликаций на seed (1600 независимых новых доменов на сценарий). Call-score —
абсолютный остаток; calls одного образца имеют общий Gaussian random effect.
Primary coverage считается как средняя доля образцов нового домена, для которых
покрыты все calls, то есть точно для meta-marginal estimand «равный домен →
равный образец». Per-domain coverage описывается распределением этой доли по
новым доменам. Efficiency — ширина симметричного prediction interval \(2q\);
она усредняется только для конечных порогов, а доля \(q=+\infty\) дана отдельно.

Сравниваются:

1. **DA-SCP** — equal-domain weighted CDF sample maxima плюс внешний infinity
   atom;
2. **HCP equal-domain** — независимо реализованное стандартное HCP-правило.
   Оно алгебраически совпадает с DA-SCP для sample maxima, поэтому не является
   более слабым конкурентом;
3. **one-per-domain split** — корректный `Subsampling Once` comparator с одним
   случайным образцом от каждого домена;
4. **pooled flat split** — обычный split conformal по объединённым sample
   maxima. Его стандартная гарантия требует обменности плоского массива
   образцов и не даёт заявленную здесь equal-domain meta-marginal гарантию.

## Основные результаты

`Cov` — primary meta-marginal coverage; в скобках для DA-SCP дана 95% Monte
Carlo CI. `Dom q10` — 10-й процентиль реализованного per-domain coverage.
`Inf` — threshold infinity rate; `Width` — средняя конечная ширина.

| Сценарий | DA Cov (95% MC CI) | Dom q10 | Inf | DA Width | One/domain Cov | Pooled Cov | Pooled Width |
|---|---:|---:|---:|---:|---:|---:|---:|
| balanced, D=20, N=12, M=4, ρ=.5 | .940 (.935–.946) | .750 | .000 | 6.73 | .910 | .900 | 5.83 |
| small D=8 | 1.000 (1.000–1.000) | 1.000 | 1.000 | — | 1.000 | .898 | 5.96 |
| D=40, unequal N and M | .917 (.910–.923) | .700 | .000 | 6.51 | .897 | .894 | 6.09 |
| M=12, ρ=0 | .939 (.933–.945) | .750 | .000 | 8.46 | .911 | .897 | 7.60 |
| M=12, ρ=.9 | .935 (.929–.941) | .750 | .000 | 6.47 | .901 | .889 | 5.56 |
| informative N and M | .935 (.928–.942) | .750 | .000 | 12.13 | .899 | .754 | 6.84 |
| target scale shift ×1.8 | .657 (.644–.670) | .250 | .000 | 6.70 | .601 | .551 | 5.80 |

Во всех 11 200 scenario-replicates пороги DA-SCP и equal-domain HCP совпали
точно, поэтому все их метрики одинаковы. Во всех обменных сценариях DA-SCP,
HCP и one-per-domain comparator прошли автоматическую проверку
`coverage + 3 × MC SE >= .9`. Это simulation check, а не замена теоремы.

## Интерпретация

- При информативных размерах hard-домены имеют \(N=4\), easy-домены \(N=30\);
  трудные образцы также имеют больше calls. DA-SCP сохранил meta-marginal
  coverage .935. Pooled flat split получил .754, поскольку большие easy-домены
  доминируют в его ином, sample-weighted estimand. Hard/easy coverage DA-SCP
  составили .871/.999 против .561/.949 у pooled.
- При \(D=8\), \(1/(D+1)=.111>\alpha\), поэтому DA-SCP, HCP и one-per-domain
  split обязаны всегда вернуть \(+\infty\). Coverage 1.0 здесь достигается
  нулевой практической efficiency, а не является преимуществом.
- При \(M=12\) слабая внутрикластерная зависимость дала более крупный максимум
  и ширину 8.46; при \(\rho=.9\) ширина снизилась до 6.47. Независимость calls
  для гарантии не использовалась.
- Реализованный per-domain coverage существенно неоднороден: например,
  balanced-сценарий имеет meta-marginal .940, но `q10=.750` и hard-domain
  coverage .807. Это ожидаемо: метод не заявляет domain-conditional coverage.
- При nonexchangeable target shift DA-SCP coverage упал до .657. Это не
  опровержение гарантии: новый домен не обменен с calibration domains. Результат
  следует маркировать только как empirical stress test.

## Воспроизводимость и проверки

Конфигурация: [`da-scp-reference/simulation_config.json`](da-scp-reference/simulation_config.json).
Запуск из каталога reference implementation:

```bash
python3 -m pytest -q -p no:cacheprovider
python3 simulation.py
```

Получено **103 passed**. Полный прогон дополнительно проверяет тождество
DA-SCP/HCP в каждой репликации, номинальный-minus-3-MC-SE criterion только для
методов с применимой гарантией в обменных сценариях и точную infinity rate 1
при \(D=8\). Машиночитаемые результаты:

- [`simulation_summary.csv`](da-scp-reference/results/simulation_summary.csv);
- [`simulation_results.json`](da-scp-reference/results/simulation_results.json).

Seeds, DGP, определения метрик и все проверки находятся в
[`simulation.py`](da-scp-reference/simulation.py). Результаты не поддерживают
domain-conditional или shift-robust гарантию и не интерпретируют flat pooled
baseline как некорректный в его собственной flat-exchangeability модели.
