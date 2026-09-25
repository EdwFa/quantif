# Карта ближайшей литературы: conformal prediction, домены и кластерные наблюдения

## Вывод для позиционирования

Наиболее близкий **методологический** prior art — HCP Lee, Barber и Willett: он уже даёт конечновыборочную marginal-гарантию для одного наблюдения из нового иерархически обменного кластера, допускает неравные размеры кластеров и накладывается на фиксированный score как post-hoc calibration layer. Непосредственный предшественник — Dunn, Wasserman и Ramdas.

Наиболее близкий **медицинский deployment precedent** — Olsson et al.: фиксированный патологический AI и source-calibrated Mondrian predictor проверяются на новых scanner/laboratory/hospital cohorts, причём один пациент может давать несколько biopsy cores. Однако внешнее покрытие там именно теряет validity; зависимость «пациент → biopsies» не учитывается, а общего заранее locked правила `pass/fail/inconclusive` нет.

Поэтому защищаемый вклад рукописи уже, чем «новый conformal prediction при domain shift»:

> **Заранее специфицированный, cluster-aware и sample-targeted протокол принятия решений для locked bioinformatics classifier, который различает call- и sample-level estimands, учитывает неравное число зависимых calls, отделяет conformal-гарантию от эмпирической доменной валидации и выдаёт аудируемый `pass/fail/inconclusive`.**

Если в метод добавляется новая meta-marginal гарантия для случайной новой лаборатории, её следует заявлять отдельной теоремой и напрямую сравнивать с HCP. Без такой теоремы «unseen domain» допустим только как эмпирическая внешняя проверка.

## Что именно сравнивается

- **Целевая единица** — единица вероятностного усреднения гарантии, а не просто строка данных.
- **Известный/новый домен** — известна ли категория или доступны ли covariates целевого домена до калибровки.
- **Кластеры** — имеется ли формальная поддержка зависимости `образец/пациент → несколько calls`, а не только subgroup labels.
- **Неравные размеры** — корректно ли учтено различное число calls на образец; неравные числа объектов в Mondrian-группах отмечены отдельно.
- **Locked** — базовая модель/score остаются фиксированными. Target-adaptive threshold не считается полностью locked, даже если target labels не используются.

## Сравнительная матрица 15 ближайших работ

| № | Работа | Целевая единица и домен | Тип гарантии | `образец → calls`; неравные размеры | Применимость к locked pipeline |
|---:|---|---|---|---|---|
| 1 | **Vovk et al. (2003), Mondrian Confidence Machine** | Следующий online example; taxonomy/category должна быть известна для test example или candidate label. Пустая unseen-категория практически не поддержана. | Category/type-wise online calibration; smoothed MCM — exact, обычная версия — консервативная, при exchangeability. | Кластеров нет. Размеры категорий могут различаться, но малая категория даёт грубую калибровку; это не коррекция числа calls на sample. | Inductive-вариант совместим с frozen score; исходная transductive MCM может пересчитывать nonconformity с candidate и не является чистым locked wrapper. |
| 2 | **Romano et al. (2020), Equalized Coverage** | Один человек/response; protected group известна при inference и представлена в calibration data. | Конечновыборочное distribution-free group-conditional coverage \(P\{Y\in C(X,A)\mid A=a\}\ge 1-\alpha\). | Нет cluster-aware теоремы. Неравные \(n_a\) разрешены, но малые группы дают дискретные, широкие или бесконечные интервалы. | Да: frozen predictor + заранее заданные group-wise quantiles; groupwise retraining необязательно. |
| 3 | **Gibbs, Cherian & Candès (2025), Conditional Guarantees** | Один новый объект; заранее заданные subgroups либо класс covariate shifts. Не требует, чтобы «домен» был одной дискретной меткой. | Для finite-dimensional shift class — одновременные exact finite-sample guarantees по всем shifts; для гибких infinite-dimensional classes — контролируемая/оценённая ошибка покрытия, не универсальная exact conditional coverage. | Строки exchangeable; иерархия sample→calls и informative cluster size не покрыты. Неравенство subgroup sizes влияет на информативность. | Да как модификация split-conformal calibration для black-box predictor, но необходимо заранее заморозить класс shifts и tuning parameters. |
| 4 | **Dunn, Wasserman & Ramdas (2023), Two-Layer Hierarchical Models** | Один новый \(Y\) или \(Y\mid X\); основной supervised target — наблюдение из нового случайного кластера. Отдельно обсуждается известный субъект. | Subsampling Once: finite-sample marginal \(\ge1-\alpha\); Repeated Subsampling в исходной конструкции: \(\ge1-2\alpha\); CDF pooling: asymptotic; Double Conformal: \(1-\alpha\). | Да. Pooling/subsampling допускают заранее фиксированные разные \(n_j\) и равный вес кластеров. Double Conformal требует равных размеров или усечения. Informative cluster size не решён. | Split/subsampling-вариант применим к frozen score; full conformal может требовать refit для candidate \(y\). |
| 5 | **Lee, Barber & Willett (2026), HCP/HCP²** | HCP: один call/observation из нового exchangeable cluster. HCP²: repeated responses при новом \(X\). Это не произвольно сдвинутая новая лаборатория. | HCP: tight finite-sample marginal coverage \(\ge1-\alpha\) при hierarchical exchangeability. HCP²: second-moment control conditional miscoverage, не pointwise conditional coverage. | Да, наиболее прямое соответствие. Каждый cluster получает равную общую массу; variable \(N_k\) разрешены. Если \(N\) зависит от \(X\), HCP² меняет целевую популяцию на \(P_X^{\ge2}\). | Да: model/score обучается отдельно и фиксируется, HCP — post-hoc cluster-balanced quantile. Не даёт автоматической гарантии для всех calls одновременно или downstream acceptance decision. |
| 6 | **Tibshirani et al. (2019), Covariate Shift** | Один target object; новый target population, но известен точный density ratio либо доступны unlabeled target covariates для его оценки. | Exact finite-sample marginal coverage при чистом covariate shift, overlap и точном likelihood ratio. Для estimated weights та же exact-гарантия автоматически не следует. | Нет clusters; importance weighting объектов не исправляет sample weighting или informative number of calls. | Base model может быть frozen, но weighted threshold зависит от target distribution/query; practically это target-adaptive, не полностью pre-locked calibration. |
| 7 | **Cauchois et al. (2024), Robust Validation** | Один target object; неизвестный будущий distribution shift, заранее ограниченный \(f\)-divergence ball вокруг source distribution. | Почти exact finite-sample robust coverage для любого distribution в заданном ball; радиус shift должен быть задан или оценён при дополнительных условиях. | Нет cluster/sample hierarchy; robustness ball относится к распределению строк. | Совместим с frozen predictor и заранее выбранным robustness radius; оценка ожидаемого shift после данных ослабляет «полностью locked» интерпретацию. |
| 8 | **Fannjiang et al. (2022), Feedback Covariate Shift** | Одна designed biomolecular sequence и её fitness; test distribution ново и зависит от training data/design algorithm. | Finite-sample marginal coverage при неизменном \(P_{Y\mid X}\), permutation-invariant design mapping, overlap и корректных induced weights; randomized version exact. | Нет sample→calls и simultaneous batch guarantee; одна sequence — одна unit. | Теоретически design mapping/model можно заморозить; это не locked multi-requirement validation protocol и не перенос между лабораториями. |
| 9 | **Stankevičiūtė et al. (2021), Conformal Time-Series Forecasting** | Новая exchangeable time series/пациент; \(H\)-step trajectory. | Finite-sample per-horizon coverage; Bonferroni даёт joint coverage траектории при exchangeability независимых серий. | Серия — кластерная unit; varying histories встречаются, но theorem для informative/unequal repeat counts отсутствует. | Да: inductive CP оборачивает frozen multi-horizon predictor при независимом calibration cohort. |
| 10 | **Lin, Trivedi & Sun (2022), Temporal Quantile Adjustments** | Следующее значение частично наблюдаемой новой серии с собственной историей; не полностью unseen patient. | TQA-B: finite-sample cross-sectional coverage с явным loss term; TQA-E: exact cross-sectional при ограничении на temporal rank dependence и asymptotic longitudinal error control. | Панели в теории/экспериментах преимущественно equal-length; общей защиты от informative length нет. | Predictor может быть frozen, но quantile level обновляется online; подходит только если «locked» допускает заранее заданное обновляемое calibration rule. |
| 11 | **Devetyarov et al. (2012), Ovarian/Breast Cancer** | Диагноз serum mass-spectrum measurement/patient; known label taxonomy, не unseen hospital. | Label-conditional/Mondrian validity при exchangeability; biomedical результат преимущественно leave-one-out empirical evaluation. | Общей cluster theorem нет; в ovarian time-window analysis оставляли одно measurement пациента в окне. Class sizes неравны. | Нет в опубликованной transductive реализации: feature rule переоценивается с hypothetical test label. Важен как ранний biomedical precedent. |
| 12 | **Olsson et al. (2022), AI Pathology** | Biopsy core/slide-level cancer/grade call; source calibration, затем external scanner/lab/hospital и atypical tissue. | Source Mondrian class-wise validity при exchangeability. На external cohorts coverage эмпирически invalid; KS shift detection не восстанавливает guarantee. | Да в данных, но не в методе: несколько cores на мужчину анализируются core-weighted без cluster-aware CP; размеры кластеров неравны. | AI и source calibrator в основном frozen; ближайший медицинский locked external-audit precedent. Нет единого заранее заданного P/F/I protocol. |
| 13 | **Lambert et al. (2024), 3D MRI Tumor Volume** | Один MRI subject; отдельный volume interval для каждой tumor class. Target mixture известна через unlabeled target cohort. | Weighted CP exact лишь при истинном ratio и covariate-shift assumptions; для W-Latent с estimated ratios основной результат эмпирический. | Три зависимых outputs на subject, но simultaneous coverage не контролируется; repeat count фиксирован, sample weighting не исследуется. | Segmentation model frozen, conformal correction target-batch adaptive через discriminator; не полностью locked threshold. |
| 14 | **Tuwani & Beam (2023), ICU Transport** **[preprint, не peer reviewed]** | Один ICU patient/admission; новая hospital доступна как unlabeled covariate sample. | Использует weighted-CP theorem при exact ratios; с estimated random-forest weights реальная validity эмпирическая и иногда не достигается. | Уникальные admissions исключают repeated-patient clusters. В multilabel task восемь зависимых outputs без simultaneous guarantee. | Source model fixed, но threshold зависит от unlabeled target hospital и повторных random splits; не один полностью frozen audit. |
| 15 | **Yilmaz & Heckel (2022/2023), Test-Time Recalibration** **[preprint/ICLR submission]** | Одно target image; unlabeled batch из unseen visual domain доступен при test time. | Универсальной distribution-free guarantee нет; специальный asymptotic result только для ограниченной binary logistic model, остальное эмпирически. | Нет clusters; изменение mixture subpopulations не равно cluster-aware weighting. | Classifier/score frozen, но threshold recalibrated для target batch; это test-time adaptation, не locked threshold. |

## Точная библиография и проверенные первичные ссылки

1. Vovk V., Lindsay D., Nouretdinov I., Gammerman A. **Mondrian Confidence Machine.** On-line Compression Modelling Project Working Paper 4, 28 March 2003. [Официальный PDF](https://alrw.cs.rhul.ac.uk/old/04.pdf). **DOI и arXiv отсутствуют.**
2. Romano Y., Barber R. F., Sabatti C., Candès E. J. **With Malice Toward None: Assessing Uncertainty via Equalized Coverage.** *Harvard Data Science Review* 2(2), 2020. [DOI: 10.1162/99608f92.03f00592](https://doi.org/10.1162/99608f92.03f00592); [arXiv:1908.05428](https://arxiv.org/abs/1908.05428).
3. Gibbs I., Cherian J. J., Candès E. J. **Conformal Prediction with Conditional Guarantees.** *Journal of the Royal Statistical Society Series B* 87(4):1100–1126, 2025. [DOI: 10.1093/jrsssb/qkaf008](https://doi.org/10.1093/jrsssb/qkaf008); [arXiv:2305.12616](https://arxiv.org/abs/2305.12616).
4. Dunn R., Wasserman L., Ramdas A. **Distribution-Free Prediction Sets for Two-Layer Hierarchical Models.** *Journal of the American Statistical Association* 118(544):2491–2502, 2023 (online 2022). [DOI: 10.1080/01621459.2022.2060112](https://doi.org/10.1080/01621459.2022.2060112); [arXiv:1809.07441](https://arxiv.org/abs/1809.07441).
5. Lee Y., Barber R. F., Willett R. **Distribution-free inference with hierarchical data.** *ACM Journal of Data Science*, online 19 March 2026. [DOI: 10.1145/3786352](https://doi.org/10.1145/3786352); [arXiv:2306.06342](https://arxiv.org/abs/2306.06342).
6. Tibshirani R. J., Barber R. F., Candès E. J., Ramdas A. **Conformal Prediction Under Covariate Shift.** *Advances in Neural Information Processing Systems 32*, 2530–2540, 2019. [Официальная страница NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html); [arXiv:1904.06019](https://arxiv.org/abs/1904.06019). **Отдельный proceedings DOI не найден.**
7. Cauchois M., Gupta S., Ali A., Duchi J. C. **Robust Validation: Confident Predictions Even When Distributions Shift.** *Journal of the American Statistical Association* 119(548):3033–3044, 2024. [DOI: 10.1080/01621459.2023.2298037](https://doi.org/10.1080/01621459.2023.2298037); [arXiv:2008.04267](https://arxiv.org/abs/2008.04267).
8. Fannjiang C., Bates S., Angelopoulos A. N., Listgarten J., Jordan M. I. **Conformal prediction under feedback covariate shift for biomolecular design.** *Proceedings of the National Academy of Sciences* 119(43):e2204569119, 2022. [DOI: 10.1073/pnas.2204569119](https://doi.org/10.1073/pnas.2204569119); [arXiv:2202.03613](https://arxiv.org/abs/2202.03613).
9. Stankevičiūtė K., Alaa A. M., van der Schaar M. **Conformal Time-Series Forecasting.** *Advances in Neural Information Processing Systems 34*, 6216–6228, 2021. [Официальная страница NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html). **Отдельный proceedings DOI не найден.**
10. Lin Z., Trivedi S., Sun J. **Conformal Prediction with Temporal Quantile Adjustments.** *Advances in Neural Information Processing Systems 35*, 31017–31030, 2022. [Официальный PDF NeurIPS](https://papers.nips.cc/paper_files/paper/2022/file/c8d2860e1b51a1ffadc7ed0a06f8d8f5-Paper-Conference.pdf); [arXiv:2205.09940](https://arxiv.org/abs/2205.09940).
11. Devetyarov D. et al. **Conformal predictors in early diagnostics of ovarian and breast cancers.** *Progress in Artificial Intelligence* 1(3):245–257, 2012. [DOI: 10.1007/s13748-012-0021-y](https://doi.org/10.1007/s13748-012-0021-y); [UCL repository](https://discovery.ucl.ac.uk/id/eprint/1355597/).
12. Olsson H. et al. **Estimating diagnostic uncertainty in artificial intelligence assisted pathology using conformal prediction.** *Nature Communications* 13:7761, 2022. [DOI: 10.1038/s41467-022-34945-8](https://doi.org/10.1038/s41467-022-34945-8); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755280/).
13. Lambert B., Forbes F., Doyle S., Dojat M. **Robust Conformal Volume Estimation in 3D Medical Images.** *MICCAI 2024*, LNCS 15010:633–643. [DOI: 10.1007/978-3-031-72117-5_59](https://doi.org/10.1007/978-3-031-72117-5_59); [официальная MICCAI-страница](https://papers.miccai.org/miccai-2024/661-Paper3051.html); [arXiv:2407.19938](https://arxiv.org/abs/2407.19938).
14. Tuwani R., Beam A. **Safe and reliable transport of prediction models to new healthcare settings without the need to collect new labeled data.** *medRxiv* 2023.12.13.23299899, version 2, 2023. [DOI: 10.1101/2023.12.13.23299899](https://doi.org/10.1101/2023.12.13.23299899); [PMC preprint record](https://pmc.ncbi.nlm.nih.gov/articles/PMC10760294/). **Preprint; peer review не подтверждён.**
15. Yilmaz F. F., Heckel R. **Test-time Recalibration of Conformal Predictors Under Distribution Shift Based on Unlabeled Examples.** arXiv:2210.04166, v2, 2023. [arXiv:2210.04166](https://arxiv.org/abs/2210.04166); [OpenReview submission](https://openreview.net/forum?id=KrGgylZ0tw_). **Подтверждённая proceedings-публикация не найдена; считать preprint/submission.**

## Точный незакрытый пробел

В проверенных работах не найден единый метод, который одновременно:

1. задаёт primary estimand на уровне случайного биологического/клинического **образца**, когда образец порождает неравное число зависимых calls;
2. явно разводит sample weighting и cluster-robust uncertainty — cluster bootstrap сам по себе не меняет call-weighted estimand на sample-weighted;
3. допускает informative cluster size либо явно ограничивает гарантию неинформативным механизмом размеров;
4. различает:
   - известную Mondrian-категорию,
   - новый exchangeable cluster,
   - новый домен под covariate shift,
   - произвольно сдвинутую новую лабораторию, для которой standard guarantee отсутствует;
5. сохраняет заранее locked model, score, threshold, required outputs, domains и decision logic;
6. объединяет prediction-set coverage с формальным audit-решением `pass/fail/inconclusive`, минимальными знаменателями и reason codes;
7. контролирует семейство нескольких обязательных доменов/outputs и не выдаёт simultaneous guarantee из одной marginal guarantee.

HCP закрывает существенную часть пунктов 1–3 для **одного future observation из нового exchangeable cluster**, но не пункты 4–7 целиком. Mondrian/conditional CP закрывает часть пункта 4 для известных групп, но не clustered dependence. Shift-методы закрывают часть пункта 4 при специальных предпосылках, обычно ценой target-adaptive calibration.

## Риски заявления новизны

### Высокий риск

- **«Первый hierarchical/cluster-aware conformal method».** Неверно из-за Dunn et al. и HCP.
- **«Первая group-conditional conformal guarantee».** Неверно из-за Mondrian, Equalized Coverage и Gibbs et al.
- **«Первая conformal validity under domain shift».** Неверно из-за weighted CP, robust validation и feedback covariate shift.
- **«Первая медицинская/биоинформатическая conformal external validation».** Неверно из-за cancer diagnostics, Olsson et al., ICU transport, MRI и biomolecular design.
- **«Гарантия для unseen laboratory».** Нельзя заявлять из обычного split CP, Mondrian или эмпирического local CI. HCP требует exchangeability лабораторий; weighted CP требует covariate-shift/overlap/weights; robust CP требует заранее заданного shift set.

### Средний риск

- **«Учитывает repeated measurements».** Слишком широко: это уже делают hierarchical и longitudinal CP. Новизна должна быть в sample-targeted estimand + unequal dependent calls + locked audit logic.
- **«Locked pipeline».** Split conformal часто уже является post-hoc wrapper. Отличительный признак — не frozen predictor сам по себе, а заранее замороженный полный passport и решение без target-label tuning.
- **«Cluster bootstrap обеспечивает sample-level validity».** Неверно: он исправляет uncertainty при зависимости, но не веса estimand и не conformal exchangeability.
- **«Local coverage checks дают conditional guarantee».** Неверно: это эмпирическая валидация на наблюдавшихся доменах, если не применён отдельный conditional/Mondrian алгоритм.

### Защищаемая формулировка

Без новой теоремы:

> Мы предлагаем не новый универсальный conformal predictor, а воспроизводимый cluster-aware evaluation protocol для locked bioinformatics classifiers. Протокол заранее фиксирует target unit, требования и домены; отдельно применяет conformal calibration там, где выполняется exchangeability; и не смешивает эту гарантию с cluster-aware empirical validation на наблюдавшихся доменах.

С новой meta-marginal теоремой:

> Мы расширяем cluster-balanced conformal calibration на двухуровневую схему «случайный новый домен → случайный новый образец → зависимые calls» и встраиваем её в заранее locked audit protocol.

Вторую формулировку можно использовать только если теорема действительно задаёт sampling law, weighting каждого уровня, роль неравных/informative размеров, конечновыборочную вероятность и точную область exchangeability.

## Практические следствия для доработки рукописи

1. Сравнивать основной conformal алгоритм минимум с ordinary split CP, Mondrian/group-wise split CP и HCP; weighted CP добавлять только при заявленном covariate-shift механизме и overlap.
2. В паспорте отдельно хранить `target_unit`, `domain_target`, `cluster_size_assumption`, `conformal_guarantee_scope` и `empirical_validation_scope`.
3. Для external laboratories писать «empirical domain validation», если лаборатории не являются exchangeable random clusters по явно заданной модели.
4. Показывать call-weighted и sample-weighted результаты при неравном числе calls; cluster bootstrap использовать для CI, не как замену estimand.
5. Не переносить single-call marginal coverage на все calls одного sample, все outputs или все обязательные domains без отдельной simultaneous procedure.

## Статус проверки

Библиографические данные и ссылки выше сверены по первичным publisher/proceedings/arXiv/репозиторным страницам. Где journal DOI отсутствует, дана официальная proceedings-страница; arXiv DOI не выдаётся за publisher DOI. Две непрошедшие подтверждённую peer review позиции явно помечены. У HCP использована актуальная журнальная запись 2026 года; более ранние версии следует цитировать также как arXiv:2306.06342 при необходимости воспроизводимости версии.
