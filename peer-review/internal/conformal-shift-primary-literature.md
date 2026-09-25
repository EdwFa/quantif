---
cursor:
  subagentId: "bc-9c7c61fc-ed64-5bf5-b906-4e205554b47a"
---

# Conformal prediction при covariate/domain shift: проверка первичных работ

## Как читать сопоставление

- **Target unit** — единица, по которой усредняется заявленное покрытие, а не просто строка в датасете.
- **Known/new domain** — была ли целевая среда известна при обучении/калибровке и какие данные из неё используются.
- **Guarantee** — только формальная гарантия первичной работы; эмпирическое восстановление coverage не называется гарантией.
- **Sample → calls** — учитывает ли метод несколько зависимых вызовов/выходов от одного биологического или клинического образца.
- **Unequal group sizes** — учитывает ли метод неравное число вызовов на образец либо даёт равный вес доменам; простое наличие групп разного размера не считается решением.
- **Locked pipeline** — фиксированы ли модель, score, порог и правило решения до просмотра целевых исходов. Адаптация по немаркированному target batch отмечена отдельно.

## Шесть первичных работ

### 1. Tibshirani et al. (2019): базовый weighted conformal prediction

**Библиография.** Ryan J. Tibshirani, Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas. “Conformal Prediction Under Covariate Shift.” *Advances in Neural Information Processing Systems 32* (NeurIPS 2019), 2530–2540. [Официальная страница NeurIPS/PDF](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html); [arXiv:1904.06019](https://arxiv.org/abs/1904.06019). У конференционной статьи отдельный publisher DOI не указан; `10.48550/arXiv.1904.06019` — DOI репозитория arXiv, а не DOI proceedings.

- **Target unit:** один новый объект \((X_{n+1},Y_{n+1})\); в демонстрации — одна строка Airfoil, регрессионный интервал.
- **Known/new domain:** целевое распределение может отличаться от source, но должно быть связано с ним известным \(w(x)=d\widetilde P_X/dP_X\); practically авторы оценивают \(w\) по немаркированным target covariates. Это новый target population, но не неизвестный без доступа к его выборке.
- **Guarantee:** конечновыборочное marginal coverage \(P\{Y_{n+1}\in C(X_{n+1})\}\ge 1-\alpha\), если (i) \(P_{Y|X}\) одинаково, (ii) target абсолютно непрерывен относительно source, (iii) likelihood ratio точен. Для **оценённых** весов статья показывает эмпирический результат, но Corollary 1 не даёт той же точной гарантии.
- **Sample → calls:** нет; наблюдения считаются независимыми объектами. Иерархии «образец → несколько вызовов» нет.
- **Unequal group sizes:** нет доменного meta-estimand и нет коррекции информативного размера кластера. Importance weighting меняет целевую популяцию объектов, но не решает кластерное взвешивание.
- **Locked pipeline:** split-вариант условно фиксирует обученную модель; target covariates и конкретный \(x\) меняют weighted quantile. То есть labels target не используются, но порог не полностью locked до поступления target batch/query.
- **Ограничения:** чистый covariate shift, overlap, точность density-ratio estimation и marginal, а не domain-conditional, coverage. При больших весах эффективный размер выборки падает; метод может вернуть неинформативный бесконечный интервал.

### 2. Yilmaz & Heckel (2022/2023): test-time recalibration на невидимом домене

**Библиография.** Fatih Furkan Yilmaz, Reinhard Heckel. “Test-time Recalibration of Conformal Predictors Under Distribution Shift Based on Unlabeled Examples.” arXiv:2210.04166, v1 9 Oct 2022, v2 3 Jun 2023. [arXiv и repository DOI 10.48550/arXiv.2210.04166](https://arxiv.org/abs/2210.04166); [OpenReview submission to ICLR 2023](https://openreview.net/forum?id=KrGgylZ0tw_). Это preprint/submission; подтверждённую публикацию в proceedings первичный источник не указывает.

- **Target unit:** одно изображение и его multiclass label; prediction set TPS/APS/RAPS. Coverage усредняется по объектам target distribution.
- **Known/new domain:** classifier и source calibration фиксированы; новый target domain не размечен, но немаркированный target batch доступен при test time. Эксперименты: ImageNetV2, ImageNet-Sketch, ImageNet-R, BREEDS и DomainNet.
- **Guarantee:** общей distribution-free гарантии нет — авторы прямо называют задачу по unlabeled target data ill-posed. Доказана асимптотическая сходимость к \(1-\alpha\) с high probability только для специальной бинарной logistic-regression модели с invariant и spuriously correlated признаками. Результаты на natural shifts эмпирические.
- **Sample → calls:** нет; изображения — независимые target units.
- **Unequal group sizes:** BREEDS моделирует смену смеси субпопуляций, но метод не задаёт равный вес группам и не учитывает clusters/calls. QTC работает с распределением confidence по всему target batch.
- **Locked pipeline:** base classifier и score locked, но conformal threshold **переоценивается** для каждого target batch по его немаркированным данным. Это test-time adaptation, не полностью locked protocol.
- **Ограничения:** confidence-shift — эвристический proxy для error/score shift; нет универсальной validity, target batch нужен заранее, а один плохой batch может изменить порог. Нет гарантий по отдельным доменам или группам.

### 3. Fannjiang et al. (2022): feedback covariate shift в биомолекулярном дизайне

**Библиография.** Clara Fannjiang, Stephen Bates, Anastasios N. Angelopoulos, Jennifer Listgarten, Michael I. Jordan. “Conformal prediction under feedback covariate shift for biomolecular design.” *Proceedings of the National Academy of Sciences* 119(43), e2204569119 (2022). [DOI 10.1073/pnas.2204569119](https://doi.org/10.1073/pnas.2204569119); [arXiv:2202.03613](https://arxiv.org/abs/2202.03613); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9618043/).

- **Target unit:** одна спроектированная protein sequence и её real-valued fitness; interval/set относится к fitness конкретной последовательности, marginal probability берётся также по случайности training data и design algorithm.
- **Known/new domain:** test sequence distribution является новым и **зависит от training data/model**. Оно процедурно известно через заранее заданный design algorithm; рассматриваются fluorescence landscapes и AAV capsid packaging.
- **Guarantee:** конечновыборочное marginal coverage \(\ge 1-\alpha\) для одного designed test point при feedback covariate shift, для любого regression model/design mapping, если \(P_{Y|X}\) неизменно, design mapping permutation-invariant и induced target distribution абсолютно непрерывно относительно source. Randomized version даёт exact marginal coverage. Это не conditional-on-sequence и не simultaneous guarantee для партии designs.
- **Sample → calls:** нет иерархии «биообразец → calls». Каждая sequence — unit; несколько design draws не превращаются в cluster-aware joint guarantee.
- **Unequal group sizes:** нет sample-weighting или equal-domain meta-average. Размеры training sets варьируются между сценариями, но это не метод коррекции cluster size.
- **Locked pipeline:** для теоремы design algorithm и его induced distribution должны быть заданы как mapping; split-вариант фиксирует модель до calibration. В experiments hyperparameter \(\lambda\) сравнивается/выбирается по trade-off, поэтому статья не является confirmatory locked acceptance protocol.
- **Ограничения:** требуется вычислять/оценивать data-dependent likelihood ratios и overlap; при сильном extrapolation интервалы становятся полными/бесконечными. Нет лабораторных доменов, повторных calls, pass/fail passport или проверки нескольких обязательных доменов.

### 4. Olsson et al. (2022): prostate pathology, внешние scanner/lab и atypical tissue

**Библиография.** Henrik Olsson, Kimmo Kartasalo, Nita Mulliqi, Marco Capuccini, Pekka Ruusuvuori, Hemamali Samaratunga, Brett Delahunt, Cecilia Lindskog, Emiel A. M. Janssen, Anders Blilie, ISUP Prostate Imagebase Expert Panel, Lars Egevad, Ola Spjuth, Martin Eklund. “Estimating diagnostic uncertainty in artificial intelligence assisted pathology using conformal prediction.” *Nature Communications* 13, 7761 (2022). [DOI 10.1038/s41467-022-34945-8](https://doi.org/10.1038/s41467-022-34945-8); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755280/).

- **Target unit:** biopsy core/slide-level cancer or ISUP-grade call. Хотя данные включают 7788 biopsies от 1192 мужчин для source training/calibration и внешние test cohorts, reported coverage/error считается по biopsies, не по пациентам.
- **Known/new domain:** source Mondrian inductive CP калибруется на 837 source biopsies; затем применяется к baseline и новым scanner/laboratory/hospital cohorts, а также unseen atypical morphologies. Внешние labels используются для post-hoc оценки и KS-теста.
- **Guarantee:** class-wise/Mondrian validity только при exchangeability внутри заданного class stratum. На внешних scanner/lab cohorts авторы сами находят invalid coverage; там формальной conformal guarantee нет. KS detection систематического отличия — эмпирический monitoring result, не восстановление coverage.
- **Sample → calls:** релевантная, но нерешённая зависимость: у одного мужчины несколько biopsy cores; каждый core получает cancer/grade output. CP и validity analysis ведутся на уровне cores без cluster-aware conformal construction или patient-level variance.
- **Unequal group sizes:** число cores на пациента и размеры внешних cohorts неравны; core-weighted analysis даёт больший вес мужчинам с большим числом cores. Равного веса пациентам/доменам и одновременной multiplicity correction нет.
- **Locked pipeline:** AI и source conformal calibrator в основном фиксированы до внешней оценки; это наиболее близко к locked deployed system. Однако несколько confidence schemes для grading и KS/power analyses являются исследовательской оценкой, а не заранее заданным единым pass/fail protocol.
- **Ограничения:** external-domain CP намеренно служит сигналом failure, а не valid prediction mechanism; retrospective study, training code закрыт, full patient data недоступны. Работа не решает перенос гарантии на новый hospital и не даёт sample-level estimand.

### 5. Lambert et al. (2024): weighted CP для объёмов опухоли на 3D MRI

**Библиография.** Benjamin Lambert, Florence Forbes, Senan Doyle, Michel Dojat. “Robust Conformal Volume Estimation in 3D Medical Images.” In *Medical Image Computing and Computer Assisted Intervention – MICCAI 2024*, LNCS 15010, 633–643. Springer, 2024. [DOI 10.1007/978-3-031-72117-5_59](https://doi.org/10.1007/978-3-031-72117-5_59); [официальный open-access MICCAI record](https://papers.miccai.org/miccai-2024/661-Paper3051.html); [arXiv:2407.19938](https://arxiv.org/abs/2407.19938).

- **Target unit:** один MRI subject и interval для true volume каждой foreground tumor class; coverage отчитывается отдельно для necrosis, edema и enhancing tumor.
- **Known/new domain:** segmentation model/source calibration фиксированы; target cohort доступна без labels для обучения source-vs-target density-ratio classifier. Shift в BraTS создан изменением смеси glioblastoma/meningioma (30/70 → 82/18), а не полностью неизвестным hospital.
- **Guarantee:** базовый WCP наследует marginal guarantee только для истинного ratio и covariate-shift assumptions. Предложенный W-Latent использует estimated ratios; для него в статье дана эмпирическая reduction of coverage gap, не новая finite-sample theorem. В таблице W-Latent не всегда достигает nominal coverage.
- **Sample → calls:** один subject порождает три class-specific intervals; их зависимость и simultaneous coverage не контролируются. Повторных технических calls на specimen нет.
- **Unequal group sizes:** метод reweights смену proportions двух tumor subtypes, но не задаёт equal-subtype/domain estimand. Неравное число outputs на sample фиксировано, не моделируется как informative cluster size.
- **Locked pipeline:** segmentation network locked, но conformal correction зависит от немаркированного target batch и обученного на нём discriminator; порог поэтому target-adaptive. Target labels используются только для evaluation.
- **Ограничения:** moderate shift/overlap; clipping probabilities скрывает экстремальные ratios; latent representation может не быть sufficient для covariate shift. Нет domain-conditional/simultaneous guarantee.

### 6. Tuwani & Beam (2023): перенос ICU-моделей между больницами

**Библиография.** Rudraksh Tuwani, Andrew Beam. “Safe and reliable transport of prediction models to new healthcare settings without the need to collect new labeled data.” *medRxiv* 2023.12.13.23299899, version 2, 21 Dec 2023. [DOI 10.1101/2023.12.13.23299899](https://doi.org/10.1101/2023.12.13.23299899); [PMC preprint record](https://pmc.ncbi.nlm.nih.gov/articles/PMC10760294/). Это не прошедший peer review preprint.

- **Target unit:** один уникальный ICU patient/admission; mortality label, multilabel set из 8 phenotypes или interval remaining length of stay. Hospitals — environments, но reported coverage усредняется по пациентам конкретной target hospital.
- **Known/new domain:** source model переносится в другую hospital; target labels не нужны для построения sets, но доступны немаркированные covariates target hospital для density-ratio estimator. В eICU рассмотрены 16/7/15 hospitals в зависимости от task.
- **Guarantee:** используется theorem WCP при чистом covariate shift, exact density ratio и overlap. В реальном pipeline ratio оценён random forest/classifier; точная guarantee на estimated weights не доказана. Эмпирически weighted procedure всё ещё не достигает 90% в 5%, 27% и 10% hospital-pair evaluations по трём задачам.
- **Sample → calls:** cohort ограничен уникальными пациентами/одной admission, поэтому repeated-admission clusters устранены. В multilabel task восемь phenotype outputs на пациента зависимы; основной текст не устанавливает simultaneous patient-level guarantee для всей восьмёрки.
- **Unequal group sizes:** hospitals отобраны по разным minimum \(n\), но procedure patient-weighted внутри каждой пары; equal-hospital meta-marginal target и коррекция размера домена отсутствуют.
- **Locked pipeline:** source model фиксирован, но weighted threshold зависит от немаркированной target hospital sample. Для исследования сделано 100 случайных train/calibration splits, то есть это не один заранее frozen deployment audit.
- **Ограничения:** только covariate, не concept/label shift; retrospective eICU; улучшение UQ не улучшает accuracy. Phenotyping часто даёт почти полный label space; subgroup analysis описательный и не даёт group-conditional guarantee.

## Наиболее близкий prior art

Есть три разных «ближайших», в зависимости от того, что считать главным вкладом.

1. **Для медицинского locked external-domain audit — Olsson et al. (2022).** Уже есть фиксированные AI + source Mondrian CP, внешние scanner/lab/hospital, atypical unseen tissue и маршрут uncertain case → human review. Это главный paper, который нельзя пропустить при заявлении novelty. Но он показывает, что source CP становится invalid, и использует это как сигнал shift; он не даёт valid coverage в новом домене, не учитывает clusters «мужчина → biopsy cores» и не формализует общий locked pass/fail/inconclusive passport.
2. **Для validity после target shift — Tibshirani et al. (2019), а в медицине Lambert et al. (2024) и Tuwani & Beam (2023).** Они наиболее близки к исправлению coverage через target reweighting. Но target batch меняет calibration threshold; validity требует чистого covariate shift, overlap и точных ratios, а практические estimated weights имеют только эмпирическую поддержку. Target unit остаётся отдельным объектом.
3. **Для test-time unseen domain — Yilmaz & Heckel.** QTC прямо адаптирует conformal threshold по unlabeled unseen-domain batch, но универсальной гарантии нет. **Для bioinformatics — Fannjiang et al.** дают сильную finite-sample гарантию при data-dependent designed domain, но не решают лабораторные домены и clustered calls.

## Защищаемый пробел и предел формулировки novelty

Среди проверенных первичных работ нет метода, который одновременно:

1. задаёт primary estimand на уровне биологического/клинического **образца**, когда один образец порождает неравное число зависимых calls;
2. отделяет sample-weighted estimand от cluster-robust variance и допускает informative cluster size;
3. обобщает по случайному **новому домену** или честно ограничивает вывод фиксированными наблюдавшимися доменами;
4. сохраняет полностью locked model/score/threshold/requirements и выдаёт заранее определённый `pass/fail/inconclusive`, а не адаптирует threshold по target batch и не выбирает правило после просмотра labels;
5. контролирует несколько обязательных доменов/выходов одновременно.

Корректная формулировка вклада поэтому не «первый conformal method under domain shift» и не «первая медицинская внешняя валидация». Защищаемая формулировка уже: **cluster-aware, sample-targeted и заранее locked decision protocol для fixed classifier, с явным разделением conformal guarantee и empirical domain validation**.

Если предлагается новая meta-marginal гарантия по случайному unseen domain, её следует сравнивать также с иерархическими/meta-learning conformal работами отдельно: шесть работ выше в основном дают object-marginal coverage в фиксированном target distribution и не доказывают equal-domain coverage. Нельзя превращать отсутствие такого результата в этой выборке из шести статей в безусловное утверждение об отсутствии во всей литературе.

## Ключевые проверяемые выводы

- **Exact WCP validity не переносится автоматически на estimated density ratios.** Это критично для Lambert и Tuwani–Beam.
- **Empirical coverage на внешнем hospital не является domain-conditional guarantee.** У Olsson external cohorts как раз нарушают validity.
- **Cluster bootstrap не исправляет target unit.** Если cores/calls усреднены как строки, ресэмплинг пациентов исправит SE, но не превратит call-weighted estimand в patient-weighted.
- **Unlabeled test-time recalibration не является locked threshold.** QTC и practical WCP могут быть приемлемы operationally, но это другой claim.
- **Одна marginal guarantee на designed sequence/subject не даёт simultaneous guarantee для batch, нескольких tumor classes или нескольких обязательных доменов.**
