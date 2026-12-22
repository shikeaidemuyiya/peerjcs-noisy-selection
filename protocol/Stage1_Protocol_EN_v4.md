# When Noisy Validation Misleads: A Pre-Registered Audit of Model Selection under Label Noise in Tabular Learning

**Stage 1 Registered Report — Protocol (v4, frozen 2026-12-21)**
Target journal: PeerJ Computer Science (soundness-only review; Stage 1 acceptance grants In-Principle Acceptance).
This document is the English submission version of the frozen working protocol (`PeerJCS_选题头脑风暴_合并版_v4_Stage1协议.md`) plus the G1 dataset freeze (`24_G1冻结清单_数据集SHA256.md`). All design parameters, calibration values, and the compute budget are frozen; no confirmatory data have been analysed.

**Authors:** Peng Wei^1\*, Hao Jiang^1, Jiaqi Li^1, Yunjie Gao^1, Shiqi Huang^1, He Wang^1

^1 Harbin Institute of Information Technology (HIIT), Harbin 150025, China

**Corresponding author:** Peng Wei, weipeng@hrbiit.edu.cn, ORCID iD: 0009-0007-7094-6466

**Emails:** Peng Wei (weipeng@hrbiit.edu.cn), Hao Jiang (jianghao@hrbiit.edu.cn), Jiaqi Li (lijiaqihxc@163.com), Yunjie Gao (hxcgaoyunjie@163.com), Shiqi Huang (chuyunmu1124@163.com), He Wang (wh059872@163.com)

**Author contributions (CRediT).** Peng Wei: Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing - original draft, Writing - review & editing, Supervision, Project administration. Hao Jiang: Conceptualization, Methodology, Validation, Writing - review & editing, Supervision. Jiaqi Li: Investigation, Data curation, Formal analysis, Validation, Writing - review & editing. Yunjie Gao: Software, Investigation, Formal analysis, Visualization, Writing - review & editing. Shiqi Huang: Investigation, Validation, Resources, Writing - review & editing. He Wang: Investigation, Data curation, Visualization, Writing - review & editing. All authors read and approved the submitted version and agree to be accountable for all aspects of the work.

---

## Abstract

Model selection for tabular learning usually relies on a holdout validation set or k-fold cross-validation, yet validation labels are frequently noisy (manual annotation, historical decisions, weak supervision, crowdsourcing). It is unclear how often, how severely, and under which noise mechanisms such selection chooses a configuration that is substantially worse than the best candidate in the pool, and whether noise-aware selection can repair the failure. We pre-register a computational audit of 20 public tabular datasets (10 binary, 10 multiclass), 12 label-noise scenarios (clean; symmetric; class-asymmetric; instance-dependent with clean or noisy generator; noise rate 0.1-0.3), and 10 seeds, yielding 2,400 realisations. Each realisation evaluates a fixed 39-configuration pool spanning six model families (histogram gradient boosting, XGBoost, random forest, k-NN, logistic regression, MLP) with 13 selection rules (holdout accuracy/NLL, cross-validated accuracy/NLL variants, a within-family 1-SE rule, noise-corrected selection with an oracle or estimated transition matrix, cross-fitted noise correction, a symmetric-noise fallback, XGBoost early stopping on the noisy validation set, a clean-validation oracle, and two pruning rules including confident learning via cleanlab) plus a pool oracle. Co-primary outcomes are the selection regret in clean test 0-1 error and the mis-selection indicator at a pre-registered tolerance. A pilot on four independent datasets (32 realisations, 9,760 fits) froze the tolerance (0.01), the equivalence margins (0.0113 for regret; 0.10 for mis-selection), and the power analysis; it also showed that supervised-noise-rate estimation is upward biased, that cross-validated accuracy and transition-matrix correction can coincide on small pilot data, and that confident-learning pruning can underperform in this selection role. Confirmatory inference is dataset-level paired: Wilcoxon signed-rank tests with BCa confidence intervals and Cliff's delta, Holm correction within four pre-registered families (6, 3, 6 and 4 tests), supportive linear mixed models with a fixed fallback, and wild cluster bootstrap sensitivity analysis. Primary power targets are reported honestly alongside the pilot-based minimum detectable effects. All data, code, seeds, splits, noise realisations and outputs will be released openly.

**Keywords:** label noise; model selection; noisy validation labels; tabular learning; noise transition matrix; confident learning; registered report; reproducibility

---

## 1. Introduction

### 1.1 Background

Practitioners of tabular machine learning routinely compare candidate models or hyper-parameter configurations by training on a training split, scoring each candidate on a validation split (or by k-fold cross-validation), and keeping the best-scoring candidate. The procedure hinges on the validity of the validation labels. When those labels are corrupted, the selection score is itself a noisy, and possibly biased, estimate of generalisation. The theme has attracted recent attention, but existing work leaves the selection-protocol question open.

### 1.2 Related work and the gap

- **Noisy validation and early stopping.** NES (Toner & Storkey, arXiv:2409.06830) provides theory for symmetric noise and empirical evidence mainly for image classifiers with early stopping; its guarantees do not cover asymmetric or instance-dependent noise. "Early Stopping Against Label Noise Without Validation Data" (ICLR 2025; TPAMI 2026) proposes to avoid validation data altogether. "Learning before memorising" (2026, DOI 10.55529/jaimlnn.62.84.97) quantifies early-stopping protection for MLPs on one UCI dataset. "When is early stopping beneficial under label noise?" (arXiv:2610.33846) gives a kernel-gradient-flow phase diagram. "Robust Representation Learning: Understanding the Role of Early Stopping amidst Noisy Labels" (thesis/report, 2024) studies representation learning.
- **Noisy hyper-parameter optimisation.** crowd-hpo (Herde et al., TMLR 2025, arXiv:2504.09085) benchmarks and improves hyper-parameter optimisation with crowd-labelled data. MtL-NFW (Research Square preprint, 2024, DOI 10.21203/rs.3.rs-4638344/v1) proposes a meta-learning framework for noise-filter selection and hyper-parameter optimisation in AutoML. Both concern methods for learning from noisy labels rather than a pre-registered audit of selection regret across tabular model families.
- **Accuracy robustness and cross-validated selection.** Chen et al. (AAAI 2021, DOI 10.1609/aaai.v35i13.17364) study the robustness of the accuracy metric under class-conditional noise. Cross-validation-based approaches under noisy labels include an ensemble noise-robust k-fold CV selection method (arXiv:2107.02347), progressive CV learning (Pattern Recognition 2025, DOI 10.1016/j.patcog.2025.112473), repeated-CV noise detection (LNCS 2024, DOI 10.1007/978-3-031-72117-5_19), leave-one-out CV noise detection (arXiv:2103.11352) and CV-based label-noise estimation (arXiv:2306.13990).
- **Tabular noisy-label learning.** A crowded line studies losses, ensembles, conformal prediction, and post-hoc calibration under noisy labels in tabular data (e.g., LWCal arXiv:2609.26839; adaptive ensemble selection arXiv:2609.32976; gradient-boosted trees under label noise arXiv:2409.08647; NACP arXiv:2501.12749). Confident learning (Northcutt et al., JAIR 2021, DOI 10.1613/jair.1.12125) and its cleanlab implementation are widely used for label-error detection, including in tabular applications (e.g., churn prediction with confident learning and XGBoost, IC3INA 2024, DOI 10.1109/ic3ina64086.2024.10732510).
- **Transition-matrix estimation.** T-Revision-style methods (e.g., arXiv:2501.01402; part-dependent noise) rely on anchor-point or part-dependent assumptions and target classifier training rather than model selection.

**Gap.** No study we found (search of OpenAlex topical queries, OpenAlex title/abstract phrase queries, Crossref, arXiv, and Europe PMC on 2026-12-21; 1,521 unique records after de-duplication; exact-phrase queries "noisy validation" and "corrupted validation" returned 24 and 4 documents, none of which is a tabular cross-family selection audit) (i) quantifies selection regret and mis-selection of tabular model/hyper-parameter selection under noisy validation labels in a pre-registered design, or (ii) compares transition-matrix-corrected selection against cross-validation/holdout criteria, 1-SE, and confident-learning pruning within one configuration pool, including the double-use bias of estimation-and-scoring and its boundary conditions. Database coverage is limited: Scopus and Web of Science were not available (no institutional subscription); DBLP (anti-bot challenge) and Semantic Scholar (HTTP 429 anonymous rate limit) could not be queried systematically. OpenAlex covers the main machine-learning venues, and the exact-phrase checks were inspected item by item; the coverage limitation is stated in Section 4 (Limitations).

### 1.3 Contributions

1. A pre-registered failure map of selection under noisy validation: criterion x noise mechanism x model family x noise rate.
2. The NC-Sel selection protocol (constrained EM estimate of the transition matrix plus inverse-matrix correction of the out-of-fold 0-1 loss), with an oracle-T reference, a symmetric fallback, and a nested cross-fitted variant.
3. A head-to-head comparison with confident-learning pruning (cleanlab) and an ablation pruning with the same estimated noise rates.
4. Fully open data, code, seeds, frozen splits, noise realisations and analysis outputs.

We do not claim to be first to observe that noisy validation can mislead; we claim the first pre-registered audit of tabular cross-family selection regret and of corrected selection protocols.

---

## 2. Research Questions, Hypotheses and Test Counts

**Co-primary outcomes.**
- **P1 (selection regret):** Regret_0-1 = R_clean_test(f_selected) - min_{c in C*} R_clean_test(f_c).
- **P2 (mis-selection):** MisSel = 1[Regret_0-1 > eps*], with eps* = 0.01 frozen from the pilot (Section 3.5).

**Confirmatory hypotheses (Holm within family; families not adjusted across).**

| Family | Hypothesis | Contrast and subset | Tests | Count |
|---|---|---|---|---|
| H1 (6) | H1a: under N2/N3 at eta in {0.2, 0.3}, S3 regret and MisSel exceed N0; H1b: under N1 at eta in {0.2, 0.3}, S3 is equivalent to N0 (TOST); H1c: at equal eta >= 0.2, S3 under N2/N3 exceeds N1 | dataset-level paired one-sided Wilcoxon + BCa 95% CI + Cliff's delta; TOST for H1b | P1, P2 | 2+2+2 |
| H2 (3) | The criterion (NLL-based S5 vs accuracy-based S3) moderates the noise effect; mechanism readout: noisy NLL favours flatter, lower-confidence configurations | interaction (S5-S3)_{high noise} - (S5-S3)_{N0}, paired two-sided Wilcoxon; LMM supportive | P1, P2, mechanism (mean max probability) | 3 |
| H3 (6) | Under N2/N3 at eta >= 0.2: H3a S9 (NC-EST) beats S3; H3b S8 (oracle-T) beats S3; H3d S13b (CL-Select) beats S3 | one-sided Wilcoxon + BCa CI + Cliff's delta | P1, P2 x 3 contrasts | 6 |
| H4 (4) | H4a: under N1, S4 (median CV) is non-inferior to S3 (TOST, same margins); H4b: under N2/N3 at high noise, S4 differs from S3 | H4a TOST; H4b two-sided Wilcoxon (pre-registered two-sided, no superiority claim) | P1, P2 | 2+2 |

Notes. H4b is a confirmatory two-sided test (direction not pre-specified); if significant we report a difference only. For H2, the confirmatory set is P1, P2 and the mechanism readout (3 tests); clean NLL regret and clean ECE regret are key secondary outcomes reported descriptively alongside, not in the Holm family and without confirmatory p-value claims.

**Exploratory analyses (not in confirmatory Holm families):** E1 dose-response over eta and mechanism ranking; E2 clean NLL/ECE/AUROC regrets, Kendall tau_b, family and memoriser shares; E3 boundary analyses by n_pool/K tercile, n <= 1000 vs > 1000, K = 2 vs K >= 3 (H3c); E4 transition-matrix quality (diagonal MAE, max absolute error, relative Frobenius error, eta-hat, NegRate, VIR), E4b estimator base (HGB main / LR / RF); E5 double use of the same data for estimation and scoring (S9 vs S9b; S9b vs S3; optional S13b-cross); E6 three-way comparison S9 vs S13b, S9 vs S13a, S13b vs S13a; E7 N3 vs N3b consistency. S10 (symmetric fallback), S11 (XGBoost early stopping on noisy validation), S12 (clean-validation oracle), S13a, clipped negative weights, and the full epsilon grid are exploratory/reference analyses.

**Error rate.** Each family is tested at alpha = 0.05 with Holm adjustment; exploratory reports give effect sizes and confidence intervals only. Sensitivity of P2 over the full epsilon grid {0.005, 0.01, 0.02, 0.03} is descriptive.

---

## 3. Methods

### 3.1 Data

Public tabular classification datasets from OpenML (data_id and version fixed; parquet files downloaded and hashed; local copies frozen under `data/frozen/`). Inclusion criteria, verified on the actual data at freeze time: n in [500, 10000]; raw features (excluding target) <= 60; one-hot dimension <= 60; no missing values; binary K = 2 or multiclass K in [3, 10]; maximum categorical cardinality <= 20; minimum class count >= 5.

**20 confirmatory datasets (10 binary, 10 multiclass) + 8 backups** in priority order are listed with SHA256 hashes in Appendix A. During the G1 freeze check, three originally listed candidates failed the hard one-hot/feature-dimension rules and were substituted by the pre-declared rule before any confirmatory analysis: credit-g (one-hot 61) replaced by steel-plates-fault; kr-vs-kp (one-hot 73) replaced by monks-problems-1; synthetic_control (61 features, 600-level identifier column) replaced by page-blocks as a multiclass backup; eucalyptus was rejected as a backup (448 missing values). Substitutions change dataset identity only and no hypothesis, endpoint, test count, or analysis rule.

**Pilot datasets (not used in confirmatory analyses):** wdbc (OpenML 1510 v1; n=569, d=30, K=2), kc1 (1067 v1; 2109, 21, 2), mfeat-zernike (22 v1; 2000, 47, 10), texture (40499 v1; 5500, 40, 11). Hashes are frozen in `data/pilot_datasets_frozen.json`.

### 3.2 Splits and noise mechanisms

**Split (v3), stratified on clean labels, indices frozen per (dataset, seed):** generator 10% / noisy training 50% / noisy validation 15% / clean test 20% / clean reference validation 5%. The pooled noisy set (training + validation) is 65%. The clean test set is used only for final evaluation; the clean reference validation set is used only by S12; the generator set is used only by the N3/N3b noise generators.

**Scenarios (12; 20 x 12 x 10 = 2,400 realisations):**
- N0 clean;
- N1 symmetric uniform noise, eta in {0.1, 0.2, 0.3}: each pooled label flips with probability eta to a uniformly chosen other class;
- N2 class-asymmetric noise, eta in {0.1, 0.2, 0.3}: binary class index 0 flips to 1 with probability eta (class 1 never flips); multiclass cyclic shift c -> (c+1) mod K with probability eta;
- N3 instance-dependent noise, clean generator, eta in {0.1, 0.2, 0.3};
- N3b instance-dependent noise, noisy generator, eta in {0.2, 0.3} (exploratory E7 only; excluded from confirmatory H1/H3 subsets).

**N3/N3b generator.** A fixed HGB reference model (learning_rate 0.1, max_leaf_nodes 31, max_iter 200, min_samples_leaf 20, early_stopping False) is fitted on the generator set. For N3b the generator labels are first corrupted with symmetric noise at rate eta. For each pooled sample, the flip propensity is a_i = 1 - p_ref(y_i | x_i); probabilities p_i = min(1, eta a_i / mean(a)) are iteratively rescaled until mean(p_i) = eta; flipping chooses uniformly among the other classes. The reference model is a data generator only and is not visible to learners or selectors. Every (dataset, seed, scenario) noise realisation is generated with a deterministic seed (CRC32-derived) and its flip mask is frozen.

### 3.3 Configuration pool C* and model fitting

The frozen pool C* is the full 39-configuration L0 grid over six families (Appendix B): HGB 12 (learning_rate {0.05, 0.1} x max_leaf_nodes {15, 31, 63} x max_iter {100, 300}); XGBoost 6 (max_depth {2, 4, 6} x n_estimators {100, 300}; learning_rate 0.1, subsample 0.8, tree_method hist, n_jobs 1); random forest 8 (max_depth {None, 10} x min_samples_leaf {1, 5} x max_features {sqrt, 0.5}; 200 trees, n_jobs 1); k-NN 5 (k {1, 3, 5, 15, 31}); logistic regression 4 (C {0.01, 0.1, 1, 10}, max_iter 2000); MLP 4 (hidden {(64,), (64, 32)} x alpha {1e-3, 1e-1}, solver adam, max_iter 100, early_stopping False). k-NN, LR and MLP are wrapped with StandardScaler fitted inside each training fold; categorical features are one-hot encoded with unseen-category handling; all random states are fixed; n_jobs = 1.

A pre-declared pruning ladder (L1 37, L2 33, L3 28, L4 24 configurations) exists but is **not activated**: the frozen budget selects the full pool (Section 3.9).

**Fits per realisation (exact):** 7 x 39 + 32 = 305, decomposed as holdout fits 39 (training 50% -> noisy validation and clean reference validation), 5-fold CV fits 195 on the pooled noisy set, pooled refits of all 39 configurations 39 (for the pool oracle and selected-configuration test evaluation), 5-fold out-of-fold fits of the fixed EM estimator configuration (HGB reference), 20 inner fits for the nested cross-fitted estimator S9b (5 outer folds x 4 inner folds), 6 XGBoost early-stopping fits for S11 and 1 S11 refit. Total for 2,400 realisations: 732,000 fits. (Earlier estimates of about 266 fits per realisation omitted pooled refits of the remaining configurations, the EM estimator fits and S11; the exact count above supersedes them.)

### 3.4 Selection rules

Notation: Q_c denotes out-of-fold predicted probabilities of configuration c on the pooled noisy set (65%, 5 stratified folds); holdout uses the noisy training/validation splits; the clean test set is used only for evaluation; pooled refits provide test metrics and the pool oracle.

| ID | Name | Definition (summary) |
|---|---|---|
| S1 | Holdout-Acc | Maximise accuracy on the noisy validation set |
| S2 | Holdout-NLL | Minimise negative log-likelihood on the noisy validation set |
| S3 | CV5-Acc-mean | Maximise mean 5-fold CV accuracy (primary comparator / status quo) |
| S4 | CV5-Acc-median | Maximise median 5-fold CV accuracy |
| S5 | CV5-NLL-mean | Minimise mean 5-fold CV NLL |
| S6 | CV5-NLL-trim20 | Minimise the mean of the middle three of five fold NLLs |
| S7 | CV5-Acc-Fam1SE | Within-family 1-SE rule: within each family keep configurations within one SE of the family-best mean CV accuracy and take the simplest by a frozen complexity order; among the six family champions take the highest mean CV accuracy |
| S8 | NC-ORACLE | Inverse-transition-matrix corrected out-of-fold 0-1 loss using the realised transition matrix T of the pooled data: l_corr = sum_k (T^{-1})_{y_tilde, k} 1[f(x) != k]; pick the minimum corrected risk (oracle reference) |
| S9 | NC-EST | Main NC-Sel rule: constrained EM estimate T-hat from the fixed HGB estimator's out-of-fold probabilities and noisy labels (diagonal >= 0.5; multi-start eta0 in {0.1, 0.2, 0.3}; at most 500 iterations; tolerance 1e-7; highest likelihood); pick the configuration with minimum T-hat-corrected out-of-fold risk; if EM fails to converge or cond(T-hat) > 1e4, fall back to S10 and log the deviation |
| S9b | NC-EST-Cross | Nested double holdout: for each outer fold f (same folds as CV5), estimate T-hat^{(-f)} from the other four folds using a 4-fold inner out-of-fold pass of the reference HGB configuration; score fold f with T-hat^{(-f)}; average over five folds (20 extra reference fits per realisation) |
| S10 | NC-EST-SYM | Symmetric parameterisation (single eta-hat; diagonal 1-eta, off-diagonal eta/(K-1); grid MLE over [0, 0.45] step 0.0025) followed by the S9 correction; also the S9 fallback |
| S11 | XGB-ES-NoisyVal | XGBoost configurations only: early stopping (patience 20, 0-1 error on the noisy validation set), pick the best validation accuracy, refit on pooled data at the best iteration (exploratory) |
| S12 | Oracle-CleanVal | Select on the 5% clean reference validation set among models fitted on noisy training data (ideal reference; not confirmatory) |
| S13a | EM-Prune-Select | Ablation: prune within each noisy class the bottom eta-hat_k = 1 - T-hat_kk fraction by out-of-fold self-confidence, then select by out-of-fold accuracy on the retained set (ties by NLL) |
| S13b | CL-Select | External baseline: cleanlab 2.9.0 `find_label_issues` (confident joint, default parameters) on the same out-of-fold probabilities and noisy labels; prune flagged labels and select by out-of-fold accuracy on the retained set; an equivalent re-implementation is given in Appendix C |
| Pool-Oracle | Pool oracle | Minimum clean test 0-1 error among the 39 pooled refits (regret = 0 anchor) |

**Diagnostics.** NegRate = share of negative sample-level corrected losses of the S9-selected configuration; VIR = Var(l_corr)/Var(l_raw); tau_b = Kendall tau between risk-like selector scores and clean test error (+1 = perfect ranking); mechanism readout = mean maximum predicted probability of the selected configuration on the clean test set; memoriser = selected configuration's generalisation gap (noisy training accuracy minus clean test accuracy) in the top quartile of the pool.

### 3.5 Endpoints and the tolerance epsilon*

Co-primary: P1 (regret) and P2 (MisSel at epsilon*). Key secondary: AUROC regret (binary AUROC; multiclass macro one-vs-rest), clean NLL regret, ECE regret (10 equal-width bins), tau_b, family and memoriser shares, NegRate, VIR, T-hat errors (diagonal MAE, max absolute error, relative Frobenius error, eta-hat), mechanism readout.

**Pilot-based rule for epsilon*:** (a) NearTie(epsilon) = E[ # {c : R_test(c) - R_best <= epsilon} / |C| ] >= 0.15 (pre-registered conventional threshold, about six near-tied configurations in the pool; not adjusted after seeing results); (b) epsilon <= 0.5 x Q75{Regret : Regret > 0} on pilot N2 realisations. Take the smallest grid value satisfying both; if none does, fall back to the largest value satisfying (b), or the smallest satisfying (a) if (b) is unattainable, and record the reason. **Frozen result: epsilon* = 0.01** (NearTie(0.01) = 0.147; Q75 = 0.0300; 0.5 x Q75 = 0.0150; no grid value satisfied both, so the fallback selected the largest value satisfying (b); the 0.15 threshold was not changed). Full-grid sensitivity is reported descriptively.

### 3.6 Pilot calibration (G2)

Design: four non-confirmatory datasets x four scenarios (N0, N1 eta=.2, N2 eta=.2, N3b eta=.2) x two seeds = 32 realisations, 305 fits each (9,760 fits); 8 workers pinned to logical cores 8-15 at below-normal priority; all 32 completed without error; EM converged in every realisation (no fallback); S13b used the cleanlab main implementation in 32/32; total 10.06 CPU-hours, mean 0.314 CPU-hours per realisation.

| Calibration item | Frozen value |
|---|---|
| Tolerance epsilon* | 0.01 (NearTie 0.147; Q75 0.0300; 0.5 x Q75 0.0150; fallback rule) |
| Equivalence margin, regret (H1b/H4a) | 0.0113 (0.5 x SD; SD 0.02262 across four datasets) |
| Equivalence margin, MisSel (H1b/H4a) | 0.100 (0.5 x SD 0.3146 hits the upper clip 0.10) |
| Smallest effects of interest (SME) | P1: 0.010 accuracy; P2: 10 percentage points |
| Power (pilot SD, Holm) | P1: H1a, H2, H3a, H3b, H4a high (0.99-1.00); P2 and H1c, H3d, H4b low (N=20: H1a_P2 0.24, H1c_P2 0.09, H3d_P1 0.28, H3d_P2 0.33, H4b_P1 0.15, H4b_P2 0.19; TOST P2 approximately 0.00). At N=28 the P2 targets remain below 0.90 (0.40-0.51). |
| Small-n pool quality (wdbc, n=569) | v3 split pool-oracle error 2.21% vs 60/20 clean split 1.75%: difference +0.46 pp (< 1 pp trigger); v3 split retained |
| Throughput projection | Pilot-empirical planning projection for L0 over 2,400 realisations: 723.7 CPU-hours (worst-case synthetic upper bound 3,315.8); budget B_max = 750 CPU-hours; L* = L0 |

Pilot descriptive observations (not confirmatory): on pilot N2, S9 and S3 were nearly identical (mean regret 0.0105 vs 0.0108) while S8 (oracle T) was lowest (0.0078) and S13b (cleanlab) was markedly worse (0.0464); the EM estimate of eta was upward biased (0.093 when true eta = 0; 0.274 vs 0.202 under N1; 0.240 vs 0.148 under N2), which offers a mechanism for the absence of an S9 advantage at pilot scale. The pilot contains four datasets, only eta = 0.2, and discrete MisSel values; pilot SDs are uncertain and this limitation is logged.

### 3.7 Statistical analysis plan

1. **Primary inference (dataset level).** For each contrast, average over the pre-declared subset of seeds/scenarios within each dataset to obtain N paired dataset-level values. Wilcoxon signed-rank tests (one-sided or two-sided per the hypothesis table; TOST uses the larger of the two one-sided p-values), BCa bootstrap 95% CIs (resampling datasets, 10,000 resamples, fixed seed), Cliff's delta with bootstrap CI.
2. **Linear mixed models (supportive).** Nested random intercepts (1|dataset) + (1|dataset:scenario) + (1|dataset:scenario:seed) with heteroscedastic selector residuals; fixed effects as in the hypothesis table; likelihood-ratio tests and Satterthwaite CIs. Fixed fallback: if a model fails to converge, is singular, hits boundaries, or yields anomalous standard errors, do not re-tune or change structure; report the LMM descriptively with a failure note; dataset-level tests remain the sole confirmatory basis; report a dataset-level wild cluster bootstrap (Rademacher weights, 999 draws) as sensitivity; log every failure in the deviation log.
3. **Two-part reporting for MisSel.** Report a logistic model for MisSel (cluster-robust or random effects) and a conditional regret model (among MisSel = 1) separately with bootstrap CIs; do not merge them into a single p-value narrative.
4. **TOST.** H1b and H4a use the frozen margins of Section 3.6. Regardless of the TOST result, report the paired difference mean/median, BCa CI, and the proportion of datasets with |difference| < margin. The margin semantics: a true difference smaller than half the pilot cross-dataset SD of paired differences is treated as no material difference; clipping bounds are [0.005, 0.02] for regret and [0.03, 0.10] for MisSel.
5. **Missing or failed realisations.** Convergence warnings (e.g., MLP) are not failures; genuine numerical failures are recorded as NA and aggregated over available realisations; datasets are not dropped based on results (invalid datasets are substituted by the pre-declared rule).
6. **Software.** Python 3.12; numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, statsmodels 0.15.0, cleanlab 2.9.0, joblib 1.6.0 (locked in `requirements.txt`; cleanlab locked together with scikit-learn; Appendix C provides the equivalent re-implementation); analysis scripts frozen at a recorded commit; deviation log public.

### 3.8 Sample size and power

N = 20 confirmatory datasets (10 binary, 10 multiclass); pre-declared maximum N = 28 (backups substituted in order). Power was simulated (2,000 draws per N; Wilcoxon signed-rank with family-wise Holm at alpha = 0.05) from pilot dataset-level paired-difference SDs:

| Test (SME: P1 0.010; P2 10 pp) | Pilot SD | N=20 Holm power | N=28 Holm power |
|---|---|---|---|
| H1a_P1 / H1a_P2 | 0.0062 / 0.2500 | 1.00 / 0.24 | 1.00 / 0.40 |
| H1b_P1 / H1b_P2 (TOST) | 0.0226 / 0.6292 | 0.05 / 0.00 | 0.21 / 0.00 |
| H1c_P1 / H1c_P2 | 0.0202 / 0.4082 | 0.37 / 0.09 | 0.57 / 0.15 |
| H2_P1 / H2_P2 / H2_mech | 0.0074 / 0.2887 / 0.0309 | 1.00 / 0.21 / 0.29 | 1.00 / 0.35 / 0.45 |
| H3a_P1 / H3a_P2 | 0.0006 / 0.0000* | 1.00 / 1.00* | 1.00 / 1.00* |
| H3b_P1 / H3b_P2 | 0.0059 / 0.2500 | 1.00 / 0.35 | 1.00 / 0.51 |
| H3d_P1 / H3d_P2 | 0.0279 / 0.2500 | 0.28 / 0.33 | 0.44 / 0.51 |
| H4a_P1 / H4a_P2 (TOST) | 0.0095 / 0.4082 | 0.99 / 0.00 | 1.00 / 0.00 |
| H4b_P1 / H4b_P2 | 0.0296 / 0.2500 | 0.15 / 0.19 | 0.24 / 0.33 |

\* SD = 0 for H3a_P2 is a pilot artefact: S9 and S3 selected the same configuration in all eight pilot N2 realisations; this does not imply unit power.

**Pre-registered power statement.** Based on pilot SDs, the primary P2 targets (H1a_P2, H3d_P2) and the tests H1c, H4b, H3d, and the TOST tests do not reach 0.90 power at N = 20 or N = 28. Following the pre-declared rule, we do not change the SMEs after seeing pilot results; instead we (i) declare the SMEs (0.010 for P1; 10 pp for P2) as smallest effects of interest rather than as effects detectable with 90% power, (ii) present the confirmatory analysis as estimation-first (paired differences, BCa 95% CIs, Cliff's delta alongside test results; non-significance is not interpreted as absence of an effect), and (iii) expect the P2 TOST tests (H1b_P2, H4a_P2) to be inconclusive; the equivalence conclusions for H1b and H4a rest mainly on the P1 TOST (margin 0.0113; H4a_P1 power 0.99) and on descriptive readings. Pilot SDs come from four datasets at eta = 0.2 only and are uncertain; this is logged as a deviation-provenance note. Whether to expand N is governed by the budget decision (Section 3.9).

### 3.9 Compute budget, projection and monitoring

- **Budget cap:** B_max = 750 CPU-hours (user decision of 2026-12-21; determined by available compute window, independent of results). A preliminary cap of 48 CPU-hours was found infeasible by the pilot projection and, following the pre-declared stop rule (report back to the user rather than silently changing the design), was raised by the user to 750.
- **Projection formula:** C_proj(L) = 2400 x [CPU seconds per realisation for level L] / 3600, with per-realisation cost = 7 x sum_{c in L} t_c + 25 t_ref + S11 (6 XGBoost early-stopping fits + 1 refit). Planning basis = pilot-empirical projection (measured family-level per-fit times from the 32 pilot realisations, 0.314 CPU-hours per realisation); risk upper bound = worst-case synthetic benchmark (n = 10,000, d = 60, K = 5; `code/bench_throughput.py`; measured under a concurrently loaded machine and therefore pessimistic).
- **Level chosen:** Under B_max = 750 the lightest level satisfying the planning projection is L* = L0 (39 configurations, no pruning; planning projection 723.7 <= 750). The pruning ladder L1-L4 remains on record but is not activated. The worst-case upper bound (3,315.8 CPU-hours at L0) exceeds the cap and is used only for risk monitoring.
- **In-run monitoring (pre-declared):** at 10% (240 realisations) and 25% (600 realisations) of the confirmatory run, extrapolate total CPU-hours from cumulative worker process CPU time and write the record to the deviation log. If the extrapolated total exceeds 750 CPU-hours (or the cumulative trajectory clearly departs from linearity), pause and report to the user, who decides among adding a window, reducing seeds, or another adjustment. No silent design change, no silent deletion of realisations. If the run is faster than projected, all 2,400 realisations are still completed; the sample is never expanded for being under budget.
- **Freeze before confirmatory analysis starts:** dataset list (IDs/versions/SHA256), split seeds, noise masks, C* (L0 list, Appendix B), epsilon*, equivalence margins, SME, N, and the analysis-script commit.

### 3.10 Reproducibility and open science

- Repository: GitHub https://github.com/shikeaidemuyiya/peerjcs-noisy-selection (frozen release tag `v1.0.0-stage1`, commit `9432ecf5f73c936309fcc427fbe7f2c81c039b66`); archived at Zenodo, version DOI 10.5281/zenodo.25481372 (concept DOI 10.5281/zenodo.25481371); data cache `D:\trae-workspace\data\openml\` with SHA256 records.
- Atomic per-(dataset|scenario|seed) JSON checkpoints, resumable; all seeds derive from CRC32 hashes and are fixed in code (`code/noise.py`).
- All 2,400 realisation outputs, selector scores, T-hat matrices, fleet metrics, and analysis scripts will be public; figure scripts and result CSVs archived alongside.
- Deviation log: budget decision and monitoring records, S9 fallbacks, cleanlab fallback, LMM failures, dataset substitutions, search-coverage limitations.

---

## 4. Ethics, Data Availability and Limitations

Only public, de-identified OpenML benchmark datasets are used; no human subjects and no ethics approval are required. All reported data are real: pilot and confirmatory results are produced by the executed analysis pipeline on public datasets, with no synthetic or fabricated values (the only synthetic data in the repository are the explicit worst-case benchmark fixtures generated by `code/bench_throughput.py` for timing purposes and never used for any empirical result). Data, derived indices and results are released publicly (GitHub repository and Zenodo archive, DOI 10.5281/zenodo.25481372; code under the MIT licence).

**Funding.** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing interests.** The authors declare that they have no competing interests. The article processing charge (USD 2,370) is covered by the authors.

**Suggested reviewers.** None.

**Use of AI tools.** During the preparation of this work the authors used an AI assistant for code drafting and debugging, literature-search scripting assistance, generation of tables and figures (plotting and layout scripts), and language editing. The AI tool is not an author and did not contribute to the study's conclusions. All AI-assisted outputs were reviewed and verified by the authors, who take full responsibility for the content of the publication.

**Limitations declared in advance.** (i) Search coverage: Scopus and Web of Science were inaccessible (no institutional subscription); DBLP and Semantic Scholar could not be queried programmatically (anti-bot challenge; anonymous rate limit); the novelty assessment rests on OpenAlex (topical and exact title/abstract queries), Crossref, arXiv, and Europe PMC. (ii) Pilot SDs for power are based on four datasets at eta = 0.2. (iii) epsilon* scales with pool density (it is a near-best gap at roughly the 15th percentile of the pool) and is interpreted only under the pre-registered pool C*. (iv) The 20 confirmatory datasets are moderate-sized public tabular sets; conclusions are scoped to this regime (n <= 10,000, d <= 60, K <= 10).

## 5. Timeline (stages; no wall-clock promises)

G0 novelty search (complete) -> G2 pilot and calibration (complete) -> G1 protocol freeze, GitHub release + Zenodo DOI archive, and PeerJ CS Stage 1 submission -> Stage 1 review -> In-Principle Acceptance -> G3 confirmatory run of 2,400 realisations under the frozen budget (B_max = 750 CPU-hours, L0, 305 fits per realisation) -> G4 first analysis after commit freeze -> G5 Stage 2 manuscript and resubmission.

---

## Appendix A. Confirmatory datasets, verification and SHA256

Criteria verified on the downloaded parquet files (no model fitted, no noise injected at freeze time): n in [500, 10000]; raw features <= 60; one-hot dimension <= 60; no missing values; binary K = 2 / multiclass K in [3, 10]; maximum categorical cardinality <= 20; minimum class count >= 5. Files are cached under `D:\trae-workspace\data\openml\{id}\dataset_{id}.pq`; the machine-readable record is `data/frozen/confirmatory_datasets_frozen.json`.

**Binary (10)**

| # | Dataset | OpenML ID | Version | n | Raw d | One-hot d | Max cat. card. | SHA256 (parquet) |
|---|---|---|---|---|---|---|---|---|
| B1 | diabetes | 37 | 1 | 768 | 8 | 8 | 0 | `4afd14f6318d2954a00fbd58ebe8427b73aa6b7ef9a1aac1ec1b88372b4a5cef` |
| B2 | phoneme | 1489 | 1 | 5404 | 5 | 5 | 0 | `35ff4070f59b86a45fa21c6ce16a49ace015f8633cc36fc6b795a6b918bba55d` |
| B3 | spambase | 44 | 1 | 4601 | 57 | 57 | 0 | `29278bca8c20ebcef7ce5e7e52f56ad18c5753fe5ec8355e981071ba139bfa54` |
| B4 | wilt | 40983 | 2 | 4839 | 5 | 5 | 0 | `382052803b0b6c7746231791bea569ba841d4538735f97ac685d3f0dfd410a70` |
| B5 | churn | 40701 | 1 | 5000 | 20 | 33 | 10 | `88e0922fd98825cd4a1fc7acb8a9a7730d9b30aac7c6c3418f77b3c42cbfd89b` |
| B6 | qsar-biodeg | 1494 | 1 | 1055 | 41 | 41 | 0 | `f05e986f475346d3142dcac8a22ccbcf0c63666517e9f5ce7cded692ca2df7d3` |
| B7 | banknote-authentication | 1462 | 1 | 1372 | 4 | 4 | 0 | `94ae64cb943d0bfe292167ce3dfb562f7c0dea707da055a904948d9cd1a2aa17` |
| B8 | tic-tac-toe | 50 | 1 | 958 | 9 | 27 | 3 | `a9f22be92a8643e27a252d909f965a29e96b6cd3b364a202a9d7175c08fdb293` |
| B9 | steel-plates-fault | 1504 | 1 | 1941 | 33 | 33 | 0 | `e38686fee6cb3d21d756dbd68353ea6b4df7eec8de26056186c6886d2fbb078c` |
| B10 | monks-problems-1 | 333 | 1 | 556 | 6 | 17 | 4 | `ff426d7c77270812f19bb4fbf3c6e4b40db1ceeffe1c59aecfd03d234364453b` |

**Multiclass (10)**

| # | Dataset | OpenML ID | Version | n | Raw d | One-hot d | K | Max cat. card. | SHA256 (parquet) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | vehicle | 54 | 1 | 846 | 18 | 18 | 4 | 0 | `240c7d30b152b614a514e07303e86d502486230e69aef60efcf52d4fa9e4ed65` |
| M2 | segment | 36 | 1 | 2310 | 19 | 19 | 7 | 0 | `d409bae2f03ac890aacfae0d567ee0351fab37800bf199ddafd2adf1d9b931a5` |
| M3 | satimage | 182 | 1 | 6430 | 36 | 36 | 6 | 0 | `ec067ed842eab703200e3531fb5a490c081e656c13837a7bfbfa828bc7e34e17` |
| M4 | cmc | 23 | 1 | 1473 | 9 | 24 | 3 | 4 | `e27aa2f656cddac85adabdc4d2d4398656b9d499b4efce447640b15549cd5640` |
| M5 | mfeat-morphological | 18 | 1 | 2000 | 6 | 6 | 10 | 0 | `9b2383850f9b976dfd1db58a3bf469972c2955d035b9eeffb8388cfd10b4d578` |
| M6 | car | 21 | 1 | 1728 | 6 | 21 | 4 | 4 | `a32c63d1557ed7c4f373a5b7bd69cc609f88aa9e36f0240158526b41aff0970e` |
| M7 | balance-scale | 11 | 1 | 625 | 4 | 4 | 3 | 0 | `ff6000f4086ffc8540a891c2eecd5692080c85226e30f5aa6e54ed6d7905ea2c` |
| M8 | yeast | 181 | 1 | 1484 | 8 | 8 | 10 | 0 | `60b85792a14915f53c2e059e90c14259b2fee2c509afaa04ed2d19e6d390a7fb` |
| M9 | led7 | 40678 | 1 | 3200 | 7 | 14 | 10 | 2 | `9583a0eaaa254c6a5b55dcc095fb5b7e52b839d375016e3ee4d199122a1ab7f4` |
| M10 | wall-robot-navigation | 1497 | 1 | 5456 | 24 | 24 | 4 | 0 | `5f112f30c4cd2fed607c0a0d2ea4bf985c3859a49456aca8f2deb9b86289bc08` |

**Backups in priority order (8)**

| # | Dataset | OpenML ID | Version | n | Raw / one-hot d | K | SHA256 (parquet) |
|---|---|---|---|---|---|---|---|
| B-U1 | pc1 | 1068 | 1 | 1109 | 21 / 21 | 2 | `e3397e9842c15d6f07d72f4a3cfde9394db396718043c574dd17fc1323e16e2f` |
| B-U2 | ilpd | 1480 | 1 | 583 | 10 / 11 | 2 | `ce67c4d13f864458bac48fa9b126c20e00060c60883c2c1d0d91c01aca853bf7` |
| B-U3 | Australian | 40981 | 4 | 690 | 14 / 42 | 2 | `ac9e079d7f2864cd5d629f3455ac60cae86114fcc45a7c656d326070775042be` |
| B-U4 | twonorm | 1507 | 1 | 7400 | 20 / 20 | 2 | `7f7141540358a8e909aee2f159abcd7cfad8a060ca74989d5c5b00875866cf81` |
| M-U1 | wine-quality-red | 40691 | 1 | 1599 | 11 / 11 | 6 | `d9c2bc8bf6e28ba041671b82cdf881722e4979df67956778bee5e5084a5bd3ba` |
| M-U2 | wine-quality-white | 40498 | 1 | 4898 | 11 / 11 | 7 | `b9532451c26ce6e7825aa03e7bd12f58a6f19a096e1f9d062accdd7758a54cd5` |
| M-U3 | analcatdata_dmft | 469 | 1 | 797 | 4 / 21 | 6 | `e0202b33dad1fb0463b77327f08332afe35596a108918488a945c91ae54be70e` |
| M-U4 | page-blocks | 30 | 1 | 5473 | 10 / 10 | 5 | `e5ab93e18918ad73e5cee057ff953e5045a45308812ed8c15e3e70e8967ec012` |

**Candidates excluded at the freeze check (4):** credit-g (31; one-hot dimension 61 > 60) -> replaced by steel-plates-fault (1504); kr-vs-kp (3; one-hot 73 > 60) -> replaced by monks-problems-1 (333); synthetic_control (377; 61 raw features, 600-level identifier-like categorical column, one-hot 660) -> replaced as multiclass backup by page-blocks (30); eucalyptus (188; 448 missing values, max categorical cardinality 27, one-hot 91) -> rejected.

---

## Appendix B. Frozen pool C* (L0, 39 configurations)

Machine-readable: `configs/pool.json` and `code/config.py: build_pool()`. Fits per realisation: 7 x 39 + 32 = 305; total 732,000 fits over 2,400 realisations.

| Family | Configuration IDs and parameters |
|---|---|
| HGB (12) | c00 lr=.05, leaves=15, iter=100; c01 .05/15/300; c02 .05/31/100; c03 .05/31/300; c04 .05/63/100; c05 .05/63/300; c06 .1/15/100; c07 .1/15/300; c08 .1/31/100; c09 .1/31/300; c10 .1/63/100; c11 .1/63/300 (min_samples_leaf=20, early_stopping=False) |
| XGB (6) | c12 depth=2, est=100; c13 depth=2, 300; c14 depth=4, 100; c15 depth=4, 300; c16 depth=6, 100; c17 depth=6, 300 (lr=0.1, subsample=0.8, tree_method='hist', n_jobs=1) |
| RF (8) | c18 depth=None, leaf=1, sqrt; c19 depth=None, leaf=1, 0.5; c20 depth=None, leaf=5, sqrt; c21 depth=None, leaf=5, 0.5; c22 depth=10, leaf=1, sqrt; c23 depth=10, leaf=1, 0.5; c24 depth=10, leaf=5, sqrt; c25 depth=10, leaf=5, 0.5 (200 trees, n_jobs=1) |
| kNN (5) | c26 k=1; c27 k=3; c28 k=5; c29 k=15; c30 k=31 (StandardScaler pipeline) |
| LR (4) | c31 C=0.01; c32 C=0.1; c33 C=1; c34 C=10 (max_iter=2000, StandardScaler pipeline) |
| MLP (4) | c35 hidden=(64,), alpha=1e-3; c36 hidden=(64,), alpha=0.1; c37 hidden=(64, 32), alpha=1e-3; c38 hidden=(64, 32), alpha=0.1 (solver='adam', max_iter=100, early_stopping=False, StandardScaler pipeline) |

Pruning ladder on record (not activated): L1 37 (MLP single-layer only), L2 33 (drop HGB leaves=63), L3 28 (XGB n_estimators=100 only; drop RF depth=None & leaf=1), L4 24 (kNN k in {1, 15, 31}; LR C in {0.01, 1}).

---

## Appendix C. EM details, cleanlab re-implementation, seeds

- **Constrained EM.** E-step: gamma_ik proportional to T_{k, y_tilde_i} Q_ref[i, k]. M-step: T_hat_{k,j} = sum_{i: y_tilde_i = j} gamma_ik / sum_i gamma_ik. Projection: non-negative rows, diagonal >= 0.5, rows renormalised. Multi-start eta0 in {0.1, 0.2, 0.3}; at most 500 iterations; tolerance 1e-7; keep the highest likelihood. Correction: l_corr_i = sum_k (T_hat^{-1})_{y_tilde_i, k} 1[f(x_i) != k]; equivalently, with W = T_hat^{-1}, l_corr_i = sum_k W_{y_tilde_i, k} - W_{y_tilde_i, f(x_i)}.
- **S13b equivalent re-implementation** (offline reproducible, numpy/sklearn only): per-class confidence thresholds, confident-joint counts, per-class retention proportions, and pruning by self-confidence (`code/sel_rules.py: cl_reimpl_mask`). When cleanlab is available (as in the pilot), `cleanlab.filter.find_label_issues` (2.9.0, default parameters) is the primary implementation; fallback use is recorded.
- **Seeds.** Split seed, noise seed and S9b inner-fold seeds derive from `zlib.crc32` of the dataset name, seed, scenario and fold identifier (`code/noise.py`); no wall-clock or process-dependent randomness is used.

---

## Appendix D. Pilot diagnostics for epsilon* and T-hat

NearTie(epsilon) and Q75(regret > 0) on pilot realisations:

| Scenario | NearTie(.005) | NearTie(.01) | NearTie(.02) | NearTie(.03) | Q75(regret > 0) |
|---|---|---|---|---|---|
| N0 | 0.109 | 0.256 | 0.497 | 0.679 | 0.0225 |
| N1 eta=.2 | 0.061 | 0.125 | 0.208 | 0.365 | 0.0425 |
| N2 eta=.2 | 0.074 | 0.147 | 0.205 | 0.391 | 0.0300 |
| N3b eta=.2 | 0.083 | 0.093 | 0.170 | 0.250 | 0.0616 |

Transition-matrix estimation (pilot means over four datasets; all converged, no fallback): diagonal MAE 0.053-0.098; relative Frobenius error 0.119-0.208; eta-hat 0.093 (true 0), 0.274 (true 0.202), 0.240 (true 0.148), 0.241 (true 0.222); symmetric grid MLE eta-hat 0.060, 0.248, 0.224, 0.210; NegRate 0.73-0.84; VIR 485.6 (N0), 7.74, 5.15, 4.06. The upward bias of eta-hat under N0 and the absence of an S9 pilot advantage are reported as exploratory mechanism results (E1/E4/E6); they do not change the main method or hypotheses.

---

## Appendix E. Registered Report design-planner quick answers

| Planner item | Answer |
|---|---|
| Registration and archive record | This peer-reviewed Stage 1 protocol is the registration record. A timestamped archive is provided by the public GitHub repository https://github.com/shikeaidemuyiya/peerjcs-noisy-selection (release tag `v1.0.0-stage1`, commit `9432ecf5f73c936309fcc427fbe7f2c81c039b66`) and its Zenodo record, version DOI 10.5281/zenodo.25481372 (concept DOI 10.5281/zenodo.25481371), containing the protocol text, code, configuration, frozen dataset hashes and pilot calibration outputs. OSF is not used; if the submission system requires a registry link, the Zenodo DOI is supplied. |
| Study type | Secondary analysis of public benchmark data; computational audit (no human participants) |
| Blinding | Not applicable; fully automated pipeline with frozen seeds; analysis code frozen at a recorded commit before confirmatory outputs are inspected |
| Randomisation | Deterministic CRC32-derived seeds for splits, noise masks and model random states; 10 seeds per (dataset, scenario) |
| Conditions | 12 noise scenarios: N0; N1 symmetric eta 0.1/0.2/0.3; N2 class-asymmetric eta 0.1/0.2/0.3; N3 instance-dependent (clean generator) eta 0.1/0.2/0.3; N3b instance-dependent (noisy generator) eta 0.2/0.3 (exploratory only) |
| Unit of analysis | Dataset-level paired contrast (N = 20 datasets; 2,400 realisations) |
| Primary outcomes | P1: clean test 0-1 regret of the selected configuration; P2: MisSel = 1[regret > 0.01] |
| Primary tests | One-sided/TOST/two-sided Wilcoxon signed-rank per hypothesis table; Holm within families H1 (6), H2 (3), H3 (6), H4 (4); BCa 95% CI; Cliff's delta |
| Sample size rationale | Pilot-calibrated power simulation; SMEs 0.010 (P1) and 10 pp (P2); power shortfall declared (Section 3.8); N = 20, maximum 28 |
| Stopping rule | Fixed 2,400 realisations; in-run budget monitoring at 240 and 600 realisations (pause and report to the user if extrapolated CPU-hours exceed 750) |
| Data availability | Public OpenML datasets with frozen versions and SHA256 (Appendix A); cached copies archived |
| Code availability | `code/` scripts frozen at commit `9432ecf5f73c936309fcc427fbe7f2c81c039b66`; GitHub https://github.com/shikeaidemuyiya/peerjcs-noisy-selection; Zenodo DOI 10.5281/zenodo.25481372 |
| Deviations | Logged in a public deviation log (budget decision, fallbacks, dataset substitutions, LMM failures, search-coverage limitations) |
