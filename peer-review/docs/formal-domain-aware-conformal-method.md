# Строгая спецификация domain- and cluster-aware conformal метода

## 1. Краткий итог и граница гарантии

Ниже задан метод для иерархии
\[
\text{домен (лаборатория)}\longrightarrow
\text{образец (пациент)}\longrightarrow
\text{зависимые calls}.
\]
Основная цель — **одновременное покрытие всех calls случайного образца из случайного нового обменного домена**. Calls внутри образца сворачиваются максимумом nonconformity score; образцы получают одинаковый вес внутри домена, а домены — одинаковый вес на внешнем уровне. В квантиль добавляется одна внешняя атомарная масса в \(+\infty\).

При сформулированной ниже обменности полных доменных массивов метод имеет конечновыборочную meta-marginal гарантию не менее \(1-\alpha\). Это:

- не domain-conditional гарантия для каждой лаборатории;
- не гарантия при произвольном сдвиге новой лаборатории;
- не гарантия для адаптивно выбранного образца;
- не одновременная гарантия по нескольким outputs, если они не объединены в один заранее заданный score;
- не следствие кластерного bootstrap: bootstrap здесь вообще не участвует в conformal-теореме.

По своей математической конструкции метод следует рассматривать как специализацию/композицию идеи HCP с sample-level score, а не как первый иерархический conformal predictor.

## 2. Sampling model

### 2.1. Данные и индексы

Пусть доступны \(D\ge 1\) калибровочных доменов. Полный массив домена \(d\) обозначим
\[
Z_d=\left(N_d,\{(M_{di},W_{dij})_{j=1}^{M_{di}}\}_{i=1}^{N_d}\right),
\]
где:

- \(N_d\ge1\) — число образцов в домене;
- \(M_{di}\ge1\) — число calls образца \(i\);
- \(W_{dij}=(X_{dij},Y_{dij})\);
- calls одного образца могут быть произвольно зависимы.

Для теоремы мысленно добавляется новый домен \(Z_{D+1}\) с тем же форматом. Размеры \(N_d\) и \(M_{di}\) случайны и могут зависеть от латентного домена, признаков, меток и трудности наблюдений.

### 2.2. Locked score

Пусть
\[
A:\mathcal X\times\mathcal Y\to\mathbb R
\]
— заранее зафиксированный nonconformity score: большее значение означает худшее соответствие candidate label. Модель, обучение score, выбор outputs, способ агрегации, \(\alpha\) и все tuning parameters фиксируются до просмотра калибровочных меток. Допустимо обучить \(A\) на отдельном proper-training наборе; теорема понимается условно на этом наборе и на всей зафиксированной процедуре.

Калибровочный call-score:
\[
S_{dij}=A(X_{dij},Y_{dij}).
\]

Primary sample-score для одновременного покрытия всех calls:
\[
R_{di}=\max_{1\le j\le M_{di}}S_{dij}.
\]

### 2.3. Предпосылки

**A1 (внешняя обменность).** Упорядоченный набор полных массивов
\[
(Z_1,\ldots,Z_{D+1})
\]
обменен относительно перестановок доменов, условно на proper-training data и locked-процедуре.

**A2 (эквивариантность).** Построение \(S_{dij}\) и \(R_{di}\) не использует номер домена или положение образца/call в массиве иначе, чем через заранее разрешённые covariates. Перестановка доменов переставляет соответствующие доменные эмпирические распределения.

**A3 (целевая рандомизация).** В новом домене целевой образец \(I^\star\) выбирается условно равномерно:
\[
I^\star\mid Z_{D+1}\sim\operatorname{Unif}\{1,\ldots,N_{D+1}\}.
\]
Для primary estimand отдельный call не выбирается: требуется покрыть все \(M_{D+1,I^\star}\) calls этого образца.

**A4 (наблюдаемость batch).** Состав calls целевого образца и применимые covariates известны в момент формирования наборов. Для математической meta-marginal формулировки новый доменный batch существует как случайный массив, хотя остальные его метки не используются.

Внутренняя независимость calls не требуется. Отдельная within-domain exchangeability также не нужна для конечной finite-batch формулировки с равномерным выбором из реализованного массива. Если результат интерпретируется как вывод о будущих, ещё не включённых в batch образцах лаборатории, нужны дополнительные предпосылки о том, что реализованный batch и будущий образец получены одним permutation-invariant sampling mechanism.

## 3. Target estimand

Для порога \(q\) определим prediction set каждого call:
\[
C_q(x)=\{y\in\mathcal Y:A(x,y)\le q\}.
\]

Primary estimand:
\[
\theta_{\mathrm{sample}}(q)
=
\Pr\!\left\{
\bigcap_{j=1}^{M_{D+1,I^\star}}
\left[Y_{D+1,I^\star,j}\in C_q(X_{D+1,I^\star,j})\right]
\right\}.
\]
Эквивалентно,
\[
\theta_{\mathrm{sample}}(q)
=\Pr\{R_{D+1,I^\star}\le q\}
=
\mathbb E\!\left[
\frac1{N_{D+1}}\sum_{i=1}^{N_{D+1}}
\mathbf 1\{R_{D+1,i}\le q\}
\right].
\]

Вероятность усредняет сначала равновесно домены, затем равновесно образцы внутри выбранного домена. Это **sample-weighted simultaneous-call coverage**. Она не равна:

- coverage случайного call из объединённой таблицы;
- вероятности покрытия всех образцов нового домена;
- coverage условно на конкретной лаборатории;
- coverage образца, выбранного по подозрительности или числу calls.

## 4. Алгоритм DA-SCP

Название для рукописи: **Domain-Aware Sample-level Conformal Prediction (DA-SCP)**.

### 4.1. Калибровочная мера

Каждый калибровочный домен получает общую массу \(1/(D+1)\), равномерно распределённую между его образцами. Оставшаяся масса \(1/(D+1)\) помещается в \(+\infty\):
\[
\widehat\mu
=
\frac1{D+1}\delta_{+\infty}
+
\sum_{d=1}^{D}\sum_{i=1}^{N_d}
\frac{1}{(D+1)N_d}\delta_{R_{di}}.
\]

Пусть для вероятностной меры \(\mu\) на расширенной прямой
\[
Q_p(\mu)=\inf\{t\in\mathbb R\cup\{+\infty\}:\mu((-\infty,t])\ge p\}
\]
— левый квантиль. Порог:
\[
\widehat q_\alpha=Q_{1-\alpha}(\widehat\mu).
\]

Для каждого нового call возвращается \(C_{\widehat q_\alpha}(x)\).

### 4.2. Точный weighted-order index

Объединим все \(H=\sum_{d=1}^D N_d\) конечные sample-scores и отсортируем:
\[
R_{(1)}\le\cdots\le R_{(H)}.
\]
Пусть \(d(h)\) — домен, из которого пришёл \(R_{(h)}\), с любым фиксированным порядком внутри ties. Зададим накопленный вес
\[
W_\ell=\sum_{h=1}^{\ell}\frac1{(D+1)N_{d(h)}}.
\]
Тогда
\[
\ell^\star=
\min\{\ell\in\{1,\ldots,H\}:W_\ell\ge1-\alpha\},
\]
если такое \(\ell\) существует, и
\[
\widehat q_\alpha=
\begin{cases}
R_{(\ell^\star)},&\ell^\star\text{ существует},\\
+\infty,&\text{иначе}.
\end{cases}
\]

Так как суммарная конечная масса равна \(D/(D+1)\), конечный порог возможен тогда и только тогда, когда
\[
\alpha\ge\frac1{D+1}.
\]
При \(\alpha<1/(D+1)\) алгоритм обязан вернуть \(+\infty\), а не максимальный наблюдённый score.

Если \(N_d=n\) для всех \(d\), веса одинаковы и
\[
k^\star=\left\lceil n(D+1)(1-\alpha)\right\rceil.
\]
При \(k^\star\le Dn\), \(\widehat q_\alpha=R_{(k^\star)}\); при \(k^\star>Dn\), \(\widehat q_\alpha=+\infty\). Это точный индекс; замена \(D+1\) на \(D\), использование floor или принудительное ограничение индексом \(Dn\) неверны.

### 4.3. Ties

Основная процедура:

1. использует левый квантиль;
2. включает boundary: \(A(x,y)\le\widehat q_\alpha\);
3. включает все scores, равные \(\widehat q_\alpha\), независимо от их технического порядка в сортировке.

Поэтому ties могут только увеличить coverage относительно порогового скачка. Теорема утверждает нижнюю границу \(\ge1-\alpha\), но не exact equality. Случайный jitter без включения его в формальную процедуру запрещён. Randomized tie-breaking допустим только как отдельная полностью специфицированная процедура с независимыми Uniform-переменными для calibration и candidate scores; он не нужен для приведённой гарантии.

## 5. Конечновыборочная теорема

### Теорема 1 (meta-marginal sample-level coverage)

Пусть \(D\ge1\), \(\alpha\in(0,1)\), scores вещественны, и выполнены A1–A4. Тогда DA-SCP удовлетворяет
\[
\Pr\!\left\{
\forall j\le M_{D+1,I^\star}:
Y_{D+1,I^\star,j}\in
C_{\widehat q_\alpha}(X_{D+1,I^\star,j})
\right\}
\ge1-\alpha.
\]

Вероятность берётся совместно по случайным доменным массивам и равномерному \(I^\star\), условно на proper-training data и locked score. Гарантия конечновыборочная, допускает неравные и информативные \(N_d,M_{di}\), но относится только к указанному равнодоменному/равнообразцовому estimand.

### Доказательство

Положим \(K=D+1\). Для каждого домена определим эмпирическую меру sample-scores
\[
P_k=\frac1{N_k}\sum_{i=1}^{N_k}\delta_{R_{ki}}.
\]
Для каждого \(k\in\{1,\ldots,K\}\) определим leave-one-domain-out порог
\[
q_{-k}
=Q_{1-\alpha}\!\left(
\frac1K\delta_{+\infty}
+
\frac1K\sum_{\ell\ne k}P_\ell
\right).
\]
Также определим pooled квантиль всех \(K\) доменов
\[
q_\star
=Q_{1-\alpha}\!\left(\frac1K\sum_{\ell=1}^K P_\ell\right).
\]

Для любого конечного \(t\)
\[
\frac1K\sum_{\ell\ne k}P_\ell((-\infty,t])
\le
\frac1K\sum_{\ell=1}^K P_\ell((-\infty,t]).
\]
Атом в \(+\infty\) не увеличивает CDF ни в одной конечной точке. Следовательно,
\[
q_{-k}\ge q_\star.
\]
По монотонности CDF,
\[
\frac1K\sum_{k=1}^K P_k((-\infty,q_{-k}])
\ge
\frac1K\sum_{k=1}^K P_k((-\infty,q_\star])
\ge1-\alpha,
\]
где последнее неравенство следует из определения левого квантиля \(q_\star\). Этот аргумент остаётся верным при ties.

Внешняя обменность A1 и эквивариантность A2 дают
\[
\mathbb E\!\left[
P_K((-\infty,q_{-K}])
\right]
=
\mathbb E\!\left[
\frac1K\sum_{k=1}^K
P_k((-\infty,q_{-k}])
\right]
\ge1-\alpha.
\]
Для \(k=K=D+1\), \(q_{-K}\) точно равен \(\widehat q_\alpha\), построенному по первым \(D\) доменам. По A3
\[
P_K((-\infty,\widehat q_\alpha])
=
\Pr\{R_{K,I^\star}\le\widehat q_\alpha\mid Z_1,\ldots,Z_K\}.
\]
Наконец,
\[
R_{K,I^\star}\le\widehat q_\alpha
\iff
\forall j\le M_{K,I^\star}:
S_{K,I^\star,j}\le\widehat q_\alpha
\iff
\forall j:
Y_{K,I^\star,j}\in C_{\widehat q_\alpha}(X_{K,I^\star,j}).
\]
Усреднение завершает доказательство. \(\square\)

### Что теорема не доказывает

Она не даёт верхнюю границу на overcoverage и не утверждает exact \(1-\alpha\). Она не даёт coverage условно на \(Z_{D+1}\), доменную метку, \(N_{D+1}\), \(M_{D+1,I^\star}\) или covariates. Из неё также не следует одновременное покрытие всех образцов нового домена.

## 6. Неравные и информативные размеры кластеров

### 6.1. Неравные \(N_d\)

Образец из малого домена имеет больший калибровочный вес, чем образец из большого домена, но общий вес каждого домена одинаков:
\[
\sum_{i=1}^{N_d}\frac1{(D+1)N_d}=\frac1{D+1}.
\]
Именно это соответствует цели «сначала случайный домен, затем случайный образец». Pooling всех образцов с весом \(1/\sum_dN_d\) изменил бы estimand в пользу больших доменов и не удовлетворял бы доказанной теореме без иной sampling model.

### 6.2. Неравные \(M_{di}\)

В primary-варианте все calls образца входят через максимум. Образец остаётся одной единицей независимо от \(M_{di}\). Большое число calls может стохастически увеличить максимум и ширину наборов; это свойство simultaneous-sample target, а не ошибка weighting.

### 6.3. Информативные размеры

Доказательство является детерминированным условно на реализованных \(P_k\), поэтому не требует независимости \(N_d\) или \(M_{di}\) от scores. Информативные размеры допустимы, если:

1. полные доменные массивы вместе с их размерами внешне обменны;
2. target действительно выбирается равномерно среди образцов реализованного нового домена;
3. механизм включения domain batch совпадает между calibration и target.

Это не означает универсального решения informative cluster size. При другом estimand гарантия меняется:

- выбор случайного образца из объединения доменов size-biases домены по \(N_d\);
- выбор случайного call size-biases образцы по \(M_{di}\);
- адаптивный выбор сложного образца нарушает A3;
- разные протоколы набора calibration и target domains нарушают A1.

В этих случаях DA-SCP нельзя объявлять валидным посредством одной замены весов: требуется новая exchangeability/weighted-exchangeability модель и новое доказательство.

## 7. Вариант для одного случайного call

Если primary target — не simultaneous sample coverage, а call, выбранный по схеме «равный домен \(\to\) равный образец \(\to\) равный call», заменяют \(P_d\) на
\[
P_d^{\mathrm{path}}
=
\frac1{N_d}\sum_{i=1}^{N_d}
\frac1{M_{di}}\sum_{j=1}^{M_{di}}\delta_{S_{dij}}.
\]
Калибровочная мера:
\[
\widehat\mu_{\mathrm{path}}
=
\frac1{D+1}\delta_{+\infty}
+
\frac1{D+1}\sum_{d=1}^D P_d^{\mathrm{path}}.
\]
Тот же leave-one-domain-out аргумент даёт
\[
\Pr\{Y_{D+1,I^\star,J^\star}\in
C_{\widehat q_{\alpha,\mathrm{path}}}(X_{D+1,I^\star,J^\star})\}
\ge1-\alpha,
\]
где \(I^\star\) и \(J^\star\) условно равномерны на соответствующих уровнях. Вес call равен
\[
\frac1{(D+1)N_dM_{di}}.
\]
Эта гарантия не является simultaneous coverage всех calls образца. В рукописи primary и path-варианты нельзя смешивать под одним словом “sample-level”.

## 8. Связь с HCP и Dunn et al.

### HCP

DA-SCP использует тот же ключевой механизм, что HCP: одинаковая общая масса верхнеуровневых кластеров и атом \(1/(D+1)\) в \(+\infty\). Если считать лабораторию HCP-кластером, а \(R_{di}\) — наблюдением внутри него, Теорема 1 является непосредственной HCP-style специализацией. Отличия спецификации:

- наблюдением верхнего conformal-уровня служит заранее определённый sample-score \(\max_jS_{dij}\);
- явно фиксируется simultaneous-call sample estimand;
- отдельно записаны веса доменов, образцов и calls;
- явно разобраны информативные размеры и несовпадающие estimands;
- метод предназначен для locked audit protocol.

Эти отличия важны прикладно, но сами по себе не обосновывают заявление о новом фундаментальном conformal принципе.

HCP для одного observation из нового cluster не следует описывать как гарантию всех calls образца. И наоборот, primary DA-SCP с максимумом может быть существенно консервативнее single-call HCP.

### Dunn, Wasserman and Ramdas

`Subsampling Once` у Dunn et al. можно применить, случайно выбрав по одному образцу из каждого домена и используя его sample-maximum \(R_{di}\); затем применяется обычный split-conformal индекс
\[
\left\lceil(D+1)(1-\alpha)\right\rceil.
\]
Это даёт конечновыборочную гарантию, но отбрасывает остальные образцы и добавляет Monte Carlo randomness. DA-SCP использует все sample-scores через domain-balanced CDF и не требует случайного выбора одного представителя.

`Repeated Subsampling` и CDF pooling нельзя автоматически цитировать как доказательство ровно той же tight finite-sample гарантии: у соответствующих вариантов Dunn et al. отличаются bounds/асимптотика. Double Conformal также не следует отождествлять с DA-SCP; у него другая конструкция и ограничения на размеры.

## 9. Допустимые заявления новизны

### Не заявлять

- «первый cluster-aware/hierarchical conformal method»;
- «первая finite-sample гарантия для нового кластера»;
- «гарантия для произвольно новой/unseen лаборатории»;
- «domain-conditional coverage»;
- «устранение informative cluster size» без указания конкретного estimand;
- «exact \(1-\alpha\) coverage»;
- «все calls и все outputs покрыты», если максимум не построен по полному заранее заданному семейству.

### Защищаемая граница

> Мы специфицируем HCP-style domain-balanced calibration для locked classifier с заранее заданным sample-level maximum score. Процедура даёт конечновыборочное meta-marginal simultaneous-call coverage для равномерно выбранного образца из нового обменного домена, допускает неравные и информативные размеры реализованных кластеров относительно этого estimand и встроена в аудируемый протокол, который отдельно маркирует эмпирическую проверку не-обменных лабораторий.

Научную новизну разумно связывать с полной композицией: locked passport, точный target unit, два уровня weighting, simultaneous sample score, pass/fail/inconclusive и честная граница между conformal guarantee и empirical domain validation. Теорему следует позиционировать как специализированную finite-sample формализацию, тесно связанную с HCP, если не доказано более сильное отличие.

## 10. Псевдокод

```text
INPUT:
  calibration domains Z[1:D]
  locked score A(x, y)
  miscoverage alpha in (0, 1)

REQUIRE:
  D >= 1
  every domain has N[d] >= 1
  every sample has M[d,i] >= 1
  all choices locked before calibration-label inspection

for d = 1,...,D:
    for i = 1,...,N[d]:
        R[d,i] = -infinity
        for j = 1,...,M[d,i]:
            S = A(X[d,i,j], Y[d,i,j])
            R[d,i] = max(R[d,i], S)
        weight[d,i] = 1 / ((D + 1) * N[d])

atoms = [(R[d,i], weight[d,i]) for all d,i]
atoms.append((+infinity, 1 / (D + 1)))
sort atoms by score ascending, with +infinity last

cum = 0
q = +infinity
for (score, weight) in atoms:
    cum = cum + weight
    if cum >= 1 - alpha:
        q = score
        break

PREDICT CALL x:
    return {y in label_space : A(x, y) <= q}

PREDICT SAMPLE x[1:m]:
    return the m call-level sets above
    # The theorem concerns the joint event that every true label is in its set.
```

Для floating-point реализации рекомендуется вычислять веса рационально либо сравнивать после общего знаменателя/с контролируемой численной погрешностью. Нельзя заранее округлять \((D+1)(1-\alpha)\) или cumulative weights.

## 11. Минимальные unit-test invariants

1. **Масса:** сумма конечных весов равна \(D/(D+1)\), общий вес с \(+\infty\) равен 1.
2. **Равный вес доменов:** для каждого \(d\), \(\sum_iw_{di}=1/(D+1)\), независимо от \(N_d\).
3. **Порог существования:** при \(\alpha<1/(D+1)\) возвращается \(+\infty\); при \(\alpha=1/(D+1)\) и конечных scores возвращается глобальный максимум.
4. **Equal-size off-by-one:** при \(N_d=n\) результат совпадает с \(R_{(\lceil n(D+1)(1-\alpha)\rceil)}\), если индекс не превышает \(Dn\), иначе с \(+\infty\).
5. **Boundary inclusion:** score, равный \(q\), покрыт; score строго больше \(q\), не покрыт.
6. **Ties:** перестановка равных scores не меняет \(q\); все boundary ties включаются.
7. **Permutation invariance:** перестановки доменов, образцов внутри домена и calls внутри образца не меняют \(q\).
8. **Call duplication для primary score:** дублирование уже существующего call внутри образца не меняет sample maximum и \(q\).
9. **Неравные размеры:** добавление образцов в домен перераспределяет, но не меняет его общий вес \(1/(D+1)\).
10. **Monotonicity in \(\alpha\):** если \(\alpha_1<\alpha_2\), то \(q_{\alpha_1}\ge q_{\alpha_2}\).
11. **Monotonicity in scores:** увеличение любого calibration sample-score не может уменьшить \(q\).
12. **Sample-event equivalence:** программно проверить
    \[
    \max_jS_{ij}\le q
    \iff
    \bigwedge_j(S_{ij}\le q).
    \]
13. **Leave-one deterministic lemma:** на малых перечислимых массивах для каждого \(k\) вычислить \(q_{-k}\) и проверить
    \[
    K^{-1}\sum_kP_k((-\infty,q_{-k}])\ge1-\alpha.
    \]
14. **No leakage:** изменение меток/covariates нового домена, кроме candidate call при построении его set, не меняет calibration threshold.
15. **Estimand separation:** primary maximum-вариант и path-вариант должны иметь разные API/metadata (`target_unit`, `coverage_event`) и не могут молча заменять друг друга.
16. **Brute-force rank check:** для \(N_d=1\) DA-SCP должен совпадать с обычным split conformal по \(D\) scores с индексом \(\lceil(D+1)(1-\alpha)\rceil\) и правилом \(+\infty\).

Для simulation-test при информативных размерах следует проверять unconditional meta-marginal coverage по независимым репликациям доменных массивов. Провал conditional coverage в отдельных размерах или лабораториях не является нарушением Теоремы 1; а усреднение calls из плоской таблицы не является проверкой её estimand.

## 12. Что фиксировать в паспорте

Минимальные поля:

```yaml
method: DA-SCP
score_definition: ...
score_orientation: larger_is_more_nonconforming
aggregation_within_sample: maximum
domain_weighting: equal
sample_weighting_within_domain: equal
target_unit: random_sample_in_random_exchangeable_domain
coverage_event: all_calls_of_target_sample
alpha: ...
quantile: left_weighted_with_outer_infinity_atom
ties: include_boundary
domain_sampling_assumption: exchangeable_complete_domain_arrays
cluster_size_assumption: may_be_informative_for_stated_finite_batch_estimand
guarantee_scope: finite_sample_meta_marginal
empirical_validation_scope: ...
required_outputs: ...
```

Если реальная external laboratory не может правдоподобно считаться следующим элементом обменного набора доменов с тем же sampling protocol, conformal-гарантию к ней применять нельзя. Результат по такой лаборатории следует маркировать как empirical domain validation с отдельными cluster-aware интервалами и статусом pass/fail/inconclusive.
