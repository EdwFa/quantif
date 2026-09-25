# DA-SCP reference implementation

Проверяемая реализация спецификации
[`formal-domain-aware-conformal-method.md`](../formal-domain-aware-conformal-method.md)
на чистом Python. Модуль не имеет runtime-зависимостей: веса и сравнения
накопленной массы выполняются точно через `fractions.Fraction`.

## Что реализовано

- одинаковая общая масса каждого домена;
- явный атом `+infinity` массы `1 / (D + 1)`;
- левый weighted quantile без предварительного округления;
- closed boundary (`score <= threshold`) и корректные ties;
- отдельные primary и path API с разными metadata;
- primary maximum по calls для simultaneous-call event;
- decimal-stable преобразование `alpha` (`0.1` становится ровно `1/10`).

Calibration scores обязаны быть конечными. `+infinity` создаётся только самим
алгоритмом как внешний conformal-атом.

## API

```python
from da_scp import (
    calibrate_primary,         # domain -> sample -> call scores
    calibrate_primary_scores,  # domain -> precomputed sample maxima
    calibrate_path,            # domain -> sample -> call path estimand
    covered,                   # score <= threshold
    sample_covered,            # all calls <= threshold
    prediction_set,            # materialized C_q(x)
)
```

Каждая calibration-функция возвращает immutable `CalibrationResult`:

- `threshold`: конечный score либо `math.inf`;
- `alpha`: точный `Fraction`;
- `atoms`: отсортированные `WeightedAtom`, включая последний infinity atom;
- `target_unit`, `coverage_event`, `aggregation_within_sample`: явная
  идентификация estimand;
- `quantile="left_weighted_with_outer_infinity_atom"`;
- `ties="include_boundary"`.

Рекомендуется передавать `alpha` как `Fraction`, строку или обычный десятичный
`float`. Для `float` используется его краткая десятичная запись, а не двоичное
приближение.

## Запуск

Из этого каталога:

```bash
python3 example.py
python3 -m pip install --user pytest
python3 -m pytest -q -p no:cacheprovider
```

`pytest` нужен только для тестов. Минимальный пример находится в
[`example.py`](example.py).

## Проверяемые invariants

Тесты покрывают все 16 пунктов раздела 11 спецификации: точную массу и
domain balancing, infinity cutoff, equal-size ceiling index и split-conformal
эквивалентность, boundary/ties, перестановки всех уровней, duplication calls,
монотонности, sample-event equivalence, детерминированную leave-one-domain-out
лемму на перечислимых массивах, отсутствие target leakage и разделение primary
от path API. Дополнительно проверяются malformed inputs и конечность scores.

Последний зафиксированный прогон: **97 passed in 2.69s**. Полный короткий
протокол находится в [`VERIFICATION.md`](VERIFICATION.md).
