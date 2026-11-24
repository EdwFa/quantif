# Квантификация неопределённости результатов медицинских диагностических систем с искусственным интеллектом

Метод приёмки квантификации неопределённости диагностического результата системы, которая использует технологии искусственного интеллекта. Это следующая ступень испытания после точечной оценки показателя качества и его доверительного интервала.

Метод не заменяет чувствительность, специфичность, прогностичность, точность или AUROC. Набор этих показателей задаёт клиническая задача. Здесь решается другой вопрос: можно ли доверять квантификации неопределённости уже выданного и заблокированного диагностического результата.

Итог \(\Delta_U\) — один из трёх:

- **соответствует** — каждый обязательный 95% интервал целиком лежит по допустимую сторону порога;
- **не соответствует** — хотя бы один обязательный компонент доказанно хуже порога;
- **неопределённо** — провала нет, но интервал пересекает порог, знаменатель мал или обязательный выход недоступен.

Проверка выполнена на одном бинарном паспорте и имитационном генераторе. На другие клинические задачи и на клиническую пользу результат не переносится.

## Рукопись

Текущая версия: [`peer-review/manuscript/uncertainty-method-ver5.md`](peer-review/manuscript/uncertainty-method-ver5.md) (PDF собирается командой `python3 peer-review/manuscript/build_pdf_ver5.py`).

## Воспроизведение имитации

Нужны Python 3.10 или новее, NumPy и Matplotlib.

```bash
python3 -m pip install "numpy>=1.26" "matplotlib>=3.8"
PYTHONPATH=soft python3 -m unittest soft/tests/test_decision.py
PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode smoke
```

Полный прогон, 1000 имитаций, seed 20260925:

```bash
PYTHONPATH=soft python3 soft/experiment_uncertainty_article.py --mode full
```

Спецификация проверки: [`soft/uncertainty_article_protocol.json`](soft/uncertainty_article_protocol.json).  
Код метода: [`soft/uncertainty_method/`](soft/uncertainty_method/).  
Таблицы и рисунки: [`soft/article_uncertainty_results/`](soft/article_uncertainty_results/).

Режим `smoke` нужен для короткой проверки запуска. Числа в рукописи получены режимом `full`.

## Скрининг, паспорт v2 (поправка к протоколу)

Протокол: [`soft/screening_protocol_v2.json`](soft/screening_protocol_v2.json). Результаты: [`soft/article_uncertainty_results/screening_v2/`](soft/article_uncertainty_results/screening_v2/).

```bash
PYTHONPATH=soft python3 -m unittest soft/tests/test_screening_v2.py
PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode illustration   # seed 20260930
PYTHONPATH=soft python3 soft/experiment_screening_v2.py --mode full --workers 2  # 500 имитаций, seed 20261110
PYTHONPATH=soft python3 soft/experiment_screening_v2_power.py                   # расчёт объёма, seed 20261111
```

## Приложение оценки

В каталоге [`soft/`](soft/) есть отдельное приложение для интервальной оценки заблокированной диагностической модели. Его описание и запуск — в [`soft/README.md`](soft/README.md).

```bash
cd soft
python3 -m pip install -e ".[app]"
streamlit run app.py
```

## Состав репозитория

| Каталог | Содержание |
|---|---|
| `soft/uncertainty_method/` | правило \(\Delta_U\), интервалы, генератор и рисунки |
| `soft/article_uncertainty_results/` | результаты полной имитации |
| `peer-review/manuscript/` | рукопись метода |
| `peer-review/docs/` | спецификации и материалы рецензирования |
| `distext/` | текст диссертации и комплект подачи |

## Ограничения

Генератор не является обученной сетью. Клинические записи не использовались. В эксперименте заполнен один бинарный паспорт: вероятности, показатель неуверенности, отказ от автоматического решения и проверка по центрам. Паспорта скрининга, подтверждения, прогноза, мониторинга и поддержки решения в эту проверку не входят.
