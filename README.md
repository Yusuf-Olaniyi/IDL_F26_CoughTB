# Beyond the Country Shortcut

**Multitask fusion of health acoustic embeddings and symptom questionnaires for TB triage**

Martin Koome · Odunayo Akinlade · Yusuf Olaniyi · Michael Quaicoe
Carnegie Mellon University · 11-785 Introduction to Deep Learning (Fall 2026) · Course project
📄 [Final report](docs/final_report.pdf) · [Midterm progress report](docs/progress_report.pdf) · [Notebook index](notebooks/README.md)

Recording a cough on a smartphone could offer a cheap tuberculosis (TB) triage test that needs
no sputum sample, but published accuracies are rarely tested in countries that contributed no
training data. We ask whether cough audio adds value to a routine symptom questionnaire **in
countries a model has never seen**, using leave-one-country-out evaluation on CODA TB DREAM
(1,082 participants, seven countries) and two independent cohorts from Zambia and Kenya.

Cough-only scores turn out to be largely a **country shortcut**, and the country cannot be
removed from a cough without also removing TB information. We therefore build a
**questionnaire-anchored multitask model** that fuses frozen HeAR embeddings with the
questionnaire without being misled by the cough. It was never significantly worse than the best
single source in any of six settings, matched the questionnaire inside CODA's held-out
countries, and in a **pre-registered external test improved on it in Zambia: AUROC 0.749 against
0.696 (+0.053, 95 % CI +0.020 to +0.086)**, most for people with few classic symptoms.

<p align="left">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-multitask%20model-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="HeAR" src="https://img.shields.io/badge/encoder-HeAR%20(frozen)-4285F4">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-probes%20%26%20baselines-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/run%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white">
  <img alt="Pre-registered" src="https://img.shields.io/badge/Gate%204-pre--registered%20(SHA--256)-6E4C9E">
  <img alt="Zambia gain" src="https://img.shields.io/badge/Zambia%20%CE%94AUROC-%2B0.053-1baf7a">
</p>

> **Data notice.** CODA TB DREAM is a controlled-access dataset. This repository contains **code
> and aggregate results only**: no audio, embeddings, participant-level tables or predictions from
> any dataset. See [Data and data governance](#3-data-and-data-governance) before sharing it.

---

## The model at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/multitask-model-dark.svg">
  <img alt="The multitask model for one participant. Each cough is encoded by frozen HeAR into 512 numbers, projected to 64, and the participant's coughs are pooled with attention into a 64-number summary. The questionnaire is imputed, standardised and mapped to 32 numbers. A fusion head on the 96 joined numbers outputs P(TB), and the person is referred if it exceeds a threshold set for 90 percent sensitivity. During training only, an audio head and a questionnaire head add auxiliary losses, each cough is drawn from its clean or augmented embeddings, and people are reweighted so every country has a 50 percent TB rate." src="figures/multitask-model-light.svg" width="100%">
</picture>

| Result | Evidence | Notebook |
|---|---|---|
| **Cough-only accuracy is largely a country shortcut** | Cough AUROC 0.68 with countries mixed, 0.51–0.55 inside a country; a probe names the country from one cough (0.90–0.98); only the questionnaire tracks bacterial load | [04](notebooks/phase1_diagnosis/04_coda_leave_one_country_out.ipynb), [04c](notebooks/phase1_diagnosis/04c_coda_bacterial_load.ipynb), [05](notebooks/phase1_diagnosis/05_hear_encoders.ipynb) |
| **TB information is weak and diffuse; country information is everywhere** | No frequency band carries TB on its own (0.48–0.53); country probe 0.82–0.98 in every band | [08](notebooks/phase2_multitask/08_stage1_spectral_analysis.ipynb) |
| **Augmentation hides the country only at a cost to TB** | All nine augmentations together: country probe −0.28, TB −0.04 | [09](notebooks/phase2_multitask/09_stage2_augmentation_and_hear_bank.ipynb) |
| **Inside CODA, no fusion beats the questionnaire** | Multitask 0.755 against 0.755 inside held-out countries, under every loss | [11](notebooks/phase2_multitask/11_stage3_multitask_model.ipynb) |
| **In Zambia the multitask model beats the questionnaire** (pre-registered) | +0.053 (+0.020, +0.086), and on each of three phones; not at transferred thresholds; not in Kenya | [12](notebooks/phase2_multitask/12_gate4_external_test.ipynb) |
| **Joint training matters; attention, losses and auxiliary losses do not** | Multitask beats stacking the same sources by +0.028 (+0.004, +0.053) | [11](notebooks/phase2_multitask/11_stage3_multitask_model.ipynb), [14](notebooks/ablations/14_gate4_followup_c1_c3.ipynb) |

---

## Contents

1. [Problem and research question](#1-problem-and-research-question)
2. [Study design](#2-study-design)
3. [Data and data governance](#3-data-and-data-governance)
4. [The multitask model](#4-the-multitask-model)
5. [Main pipeline, stage by stage](#5-main-pipeline-stage-by-stage)
6. [Ablations and alternatives](#6-ablations-and-alternatives)
7. [Phase I: what do cough models learn?](#7-phase-i-what-do-cough-models-learn)
8. [Discussion and limitations](#8-discussion-and-limitations)
9. [Repository structure](#9-repository-structure)
10. [Reproducing the results](#10-reproducing-the-results)
11. [References](#11-references)
12. [Team and acknowledgements](#12-team-and-acknowledgements)

---

## 1. Problem and research question

TB is the leading infectious cause of death worldwide, and confirming it requires sputum and a
laboratory. The WHO has prioritised a non-sputum **triage test** with at least **70 % specificity
at 90 % sensitivity** [1]. The CODA TB DREAM Challenge reported AUROC 0.78–0.83 for cough plus
clinical variables [2], yet the same models reached only 0.48–0.62 in Peru [3], and learned cough
representations cluster by recording device rather than by TB status [4].

Two questions follow that standard evaluation does not separate:

1. **What does a cough model learn** when trained on countries whose TB rates range from 10 % to
   48 %? A model that recognises the country can look accurate on pooled data without hearing any disease.
2. **Does the cough add anything** to the questionnaire a clinic already uses?

The quantity of interest is the **paired gain on the same people from a setting the model has
never seen**, measured inside each setting so that recognising it cannot help:

$$\mathrm{AUROC}_c(s) = \frac{1}{|P_c|\,|N_c|}\sum_{i\in P_c}\sum_{k\in N_c}\Big[\mathbb{1}(s_i > s_k) + \tfrac12\,\mathbb{1}(s_i = s_k)\Big], \qquad \overline{\mathrm{AUROC}}(s) = \frac{1}{|C|}\sum_{c\in C}\mathrm{AUROC}_c(s)$$

$$\Delta = \overline{\mathrm{AUROC}}\big(s^{\text{fused}}\big) - \overline{\mathrm{AUROC}}\big(s^{\text{questionnaire}}\big)$$

Because $\mathrm{AUROC}_c$ only compares people from the same country, a score that merely encodes
a country's TB rate earns 0.5. The **operating point** is a threshold set on validation or
out-of-fold predictions for 90 % sensitivity, then frozen.

## 2. Study design

```mermaid
flowchart LR
    P1["Phase I<br/>what do cough<br/>models learn?"] --> S1["Stage 1<br/>where do TB and<br/>country live?"]
    S1 -- "Gate 1" --> S2["Stage 2<br/>can augmentation<br/>remove the country?"]
    S2 -- "Gate 2" --> S3["Stage 3<br/>how to fuse the<br/>two sources?"]
    S3 -- "Gate 3" --> G4["Gate 4<br/>confirmatory test<br/>Zambia and Kenya"]
    G4 --> F["Follow-up<br/>(exploratory)<br/>what drives the gain?"]
    classDef main fill:#fbe0d4,stroke:#eb6834,stroke-width:2px;
    class S3,G4 main;
```

- **Leave one country out.** For each held-out group, logistic models train on the other five
  groups; neural models train on four and early-stop on a **validation country** fixed in advance
  (the training group with the most TB cases: Uganda in five of six folds, Madagascar when Uganda is
  held out). The held-out group is never used for any choice.
- **Gates.** Each stage ends with a gate whose decision rules were written **before** the stage ran.
- **Synthetic validation.** Every analysis notebook was first run on a synthetic CODA with planted
  effects (a TB sound at 1–2 kHz in the cough burst, country-specific phone colouring, background
  noise, bandwidth, 60 Hz mains hum) and accepted only when it recovered them. Several rules were
  corrected this way before any real run.
- **Pre-registration.** Gate 4's hypotheses, models, training and threshold rules were written to
  `gate4_protocol.json` and fingerprinted (SHA-256
  `e42cc153fa083a24a8687eb982b86175e23fa3b1b5d8deb251211cf917449bb8`) **before** Zambia or Kenya
  were read; the run then executed once. Everything after Gate 4 is labelled exploratory.

## 3. Data and data governance

| Dataset | Countries | People | TB | Clips | Recording and design | Role |
|---|---|---:|---:|---:|---|---|
| CODA TB DREAM [6] | UG, PH, VN, MG, SA, IN, TZ | 1,082 | 291 | 9,772 | One Android app; solicited coughs; cohort | Development |
| Zambia CIDRZ [10] | Zambia (two clinics) | 325 | 57 | 5,287 | Three phones at once; cohort | External (primary) |
| Kenya TBscreen [5] | Kenya | 118 | 84 | 1,094 | Pixel phone; passive coughs; case-control | External |

- **Clips.** Every clip is prepared identically: the loudest 0.5 s window at 44.1 kHz, peak scaled
  to 0.9, resampled to 16 kHz (HeAR's input rate) and repeated to 2 s for HeAR.
- **Questionnaire.** Nine items shared by all datasets (age, sex, smoking, HIV status, previous TB,
  cough duration, fever, weight loss, night sweats). CODA's **extended** set adds coughing blood,
  heart rate, temperature and BMI. Items whose missingness differs between TB groups by more than
  20 points are excluded, so a missing answer cannot act as a shortcut.
- **Held-out groups.** Countries with fewer than 15 TB cases are merged: IN + TZ (205 people,
  27 TB), MG (157, 75), PH (191, 19), SA (135, 28), UG (233, 78), VN (161, 64).
- **Kenya.** 139 participants had Pixel recordings; 21 were lost because 209 audio files are
  missing from storage, leaving 118 (84 TB).

**Access and what this repository contains.** CODA is controlled-access through Synapse
(`syn39711065`); all four members are certified and work under the team's data use statement.
The notebooks run privately on Kaggle and read from a private Azure container through the secret
`AZURE_STORAGE_CONNECTION_STRING`. This repository holds code, aggregate result tables and figures
only. Embedded audio players have been removed from notebooks 01, 08 and 09, and `.gitignore`
blocks audio, features, bundles, weights and participant-level files. **Keep the repository
private** until CODA's conditions for publications have been checked.

## 4. The multitask model

*Notebook [11](notebooks/phase2_multitask/11_stage3_multitask_model.ipynb), Step 3 (report §3.7 and Figure 2).*

**Cough branch.** Each cough's frozen HeAR embedding $e_{ij}\in\mathbb{R}^{512}$ is projected to 64
dimensions, and a person's $m_i$ coughs are pooled with attention [19]:

$$z_{ij} = \mathrm{GELU}\big(W\,\mathrm{LN}(e_{ij}) + b\big)\in\mathbb{R}^{64}, \qquad
\alpha_{ij} = \frac{\exp\big(w^\top \tanh(V z_{ij})\big)}{\sum_{l=1}^{m_i}\exp\big(w^\top \tanh(V z_{il})\big)}, \qquad
h_i = \sum_{j=1}^{m_i}\alpha_{ij}\,z_{ij}$$

**Questionnaire branch** $g_i = \mathrm{GELU}(W_q q_i)\in\mathbb{R}^{32}$, and a **fusion head** on both summaries
whose 32 hidden units each mix cough and questionnaire features, so it can learn combinations that stacking cannot:

$$\hat y^{f}_i = \sigma\Big(v^\top\,\mathrm{GELU}\big(W_f[h_i; g_i] + b_f\big) + b_v\Big)$$

**Loss.** Following Gradient Blending [18], each branch keeps an auxiliary head and loss so the
stronger questionnaire cannot drown out the cough branch:

$$\mathcal{L} = \ell\big(\hat y^{f}, y\big) + \lambda\Big[\ell\big(\hat y^{a}, y\big) + \ell\big(\hat y^{q}, y\big)\Big], \qquad \lambda = 0.3$$

**Rebalanced training.** Person weights $w_i = n_{c(i)} / \big(2\,n_{c(i),y_i}\big)$ (normalised to
mean one) give every training country a weighted TB rate of 50 %, so recognising a high-TB country
earns nothing. **Augmented copies:** each epoch, every cough is drawn from its clean HeAR vector or
one of four augmented copies from the Stage 2 bank.

| Component | Layers | Output per person |
|---|---|---|
| HeAR encoder | ViT-L (`google/hear-pytorch`), **frozen** (~300 M parameters, not trained) | $m_i \times 512$ |
| Projection | LayerNorm, Linear 512 → 64, GELU | $m_i \times 64$ |
| Attention pooling | Linear 64 → 32, tanh, Linear 32 → 1, softmax over the person's coughs | $h_i \in \mathbb{R}^{64}$ |
| Audio head *(training only)* | Linear 64 → 1 | $\hat y^{a}_i$ |
| Questionnaire branch | Median imputation + standardisation; Linear 9 → 32 (13 → 32 extended), GELU, dropout 0.2 | $g_i \in \mathbb{R}^{32}$ |
| Question head *(training only)* | Linear 32 → 1 | $\hat y^{q}_i$ |
| Fusion head | Linear 96 → 32, GELU, Linear 32 → 1, sigmoid | $\hat y^{f}_i = P(\text{TB})$ |

**Trainable parameters: 39,524** for the full multitask model and 36,034 for the cough branch alone
(Step 2), both excluding the frozen HeAR encoder (report Table 11). The two auxiliary heads are
discarded at deployment.

| Training setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-2 |
| Batch | 64 people; dropout 0.3 (0.2 in the questionnaire branch) |
| Epochs | Up to 80, early stopping with patience 10 on validation-country AUROC |
| Seeds | 0, 1, 2; predictions averaged |
| Loss | Weighted cross-entropy with auxiliary weight 0.3 (chosen on the validation country) |
| Ties | Ties in validation AUROC go to the simpler configuration |
| Questionnaire preprocessing | Median imputation and standardisation fitted on training people only |
| External test | Retrained on all of CODA for the median best epoch of the leave-one-country-out runs (15 epochs); threshold for 90 % sensitivity from CODA out-of-fold predictions |
| Compute | Kaggle, one NVIDIA T4 or P100 GPU |

<details>
<summary><b>Training loop</b> (report Algorithm 1)</summary>

```
Require: training people S (four groups), validation country V; for every cough the clean and
         four augmented HeAR vectors; questionnaires q; labels y; λ = 0.3; E = 80; patience P = 10
1:  w_i ← n_c(i) / (2 n_c(i),y_i) for i in S, normalised to mean one
2:  fit median imputation and standardisation on {q_i : i in S}; initialise θ with the seed
3:  a* ← 0; wait ← 0
4:  for epoch = 1 … E:
5:      for each batch B ⊂ S of 64 people:
6:          for every cough draw k ~ Uniform{0,…,4} and use that copy of its embedding
7:          h_i ← attention pooling; g_i ← questionnaire branch
8:          compute ŷᵃ, ŷᵠ, ŷᶠ
9:          L ← Σ_i w_i [ℓ(ŷᶠ_i, y_i) + λ ℓ(ŷᵃ_i, y_i) + λ ℓ(ŷᵠ_i, y_i)] / Σ_i w_i
10:         θ ← AdamW step (HeAR stays frozen)
11:     a ← AUROC of ŷᶠ on V (clean vectors, dropout off)
12:     if a > a*: θ* ← θ; a* ← a; wait ← 0  else: wait += 1; stop if wait ≥ P
13: return θ*   (repeated for seeds 0, 1, 2; predictions averaged)
```

</details>

## 5. Main pipeline, stage by stage

### 5.1 Why a multitask model? Phase I in one figure

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/country-shortcut-dark.svg">
  <img alt="Cough-only AUROC on CODA for five representations with countries mixed, inside a training country and inside a held-out country. VGGish falls from 0.684 to 0.509, MFCC from 0.676 to 0.535, published features from 0.696 to 0.548, OPERA-CT from 0.709 to 0.588, HeAR from 0.725 to 0.623. The questionnaire inside a country scores 0.690." src="figures/country-shortcut-light.svg" width="100%">
</picture>

General audio features score about 0.68 when countries are mixed but 0.51–0.55 inside a country
(VGGish gap +0.154, 95 % CI +0.118 to +0.189). A model told only the country scores 0.695, as much
as any cough model. **HeAR is the exception:** 0.623 inside held-out countries against 0.509 for
VGGish (+0.114, +0.064 to +0.168), above chance in all six held-out groups, yet it still adds nothing
to the questionnaire inside countries (+0.007) and reveals the country even more readily (probe
0.975). Only the questionnaire tracks bacterial load (§7). Hence the two goals of Phase II: find out
whether the country can be removed, and build a fusion that is **not hurt** by it.

### 5.2 Stage 1 · Where do TB and country information live? ([08](notebooks/phase2_multitask/08_stage1_spectral_analysis.ipynb))

Each clip's spectrogram at 44.1 kHz (46 ms windows, 11.6 ms hop) is split into six bands
(0–0.5, 0.5–1.2, 1.2–1.8, 1.8–3.3, 3.3–8 and 8–22 kHz), each into eight log-spaced sub-bands, and
into time segments (initial 80 ms burst, rest of the cough, background). A band counts as carrying
TB only if it beats a loudness reference (peak level, cough-to-background ratio, duration).

| Finding | Number |
|---|---|
| TB inside held-out countries, every single band | 0.48 to 0.53; all bands together 0.548 (0.502 to 0.597) |
| Removing any one band | changes TB AUROC by less than 0.01 |
| Loudness reference | 0.494, so band scores are not inflated by loudness |
| TB by segment | burst 0.559, rest of cough 0.557, background 0.500 |
| Country probe (non-linear), per band | 0.82 to 0.98; highest below 0.5 kHz (0.975) and above 8 kHz (0.977) |
| Content above 8 kHz | adds nothing for TB (−0.001); the Philippines' recordings stop near 8.2 kHz, others at 11.5–19.9 kHz |
| Only consistent TB marker | slightly more power below 500 Hz in TB coughs, in all seven countries (+0.1 to +2.4 dB) |
| PCEN front end | lowers the country probe 0.957 → 0.845 without TB loss (+0.007) |

<p align="center">
  <img alt="Option 1A: TB inside held-out countries (left) and country probe (right) for every frequency band; TB intervals straddle 0.5 while country probes are 0.77 to 0.99." src="figures/phase2/stage1_bands_tb_vs_country.png" width="100%">
</p>

<details>
<summary><b>More Stage 1 figures</b> (band × segment, TB spectrum per country, bandwidth, front ends, the TB-against-country map)</summary>

<p align="center"><img alt="TB and country information for every band within every time segment." src="figures/phase2/stage1_band_by_segment.png" width="100%"></p>
<p align="center"><img alt="Average TB minus non-TB spectrum per country: only the band below 500 Hz has the same sign everywhere." src="figures/phase2/stage1_tb_spectrum_by_country.png" width="100%"></p>
<p align="center"><img alt="Effective bandwidth per country: the Philippines stops near 8 kHz; content above 8 kHz identifies country without TB." src="figures/phase2/stage1_bandwidth_above_8khz.png" width="100%"></p>
<p align="center"><img alt="Four front ends at 16 kHz: PCEN lowers the country probe the most without TB loss." src="figures/phase2/stage1_front_ends.png" width="100%"></p>
<p align="center"><img alt="Every Stage 1 feature set placed by TB AUROC against country probe: nothing reaches high TB with low country." src="figures/phase2/stage1_tb_vs_country_map.png" width="720"></p>

</details>

**Gate 1:** keep the full band (no band carries TB on its own); 16 kHz encoders lose nothing for
TB; target the frequency edges and bandwidth in Stage 2, and avoid flattening the band below 500 Hz.

### 5.3 Stage 2 · Can augmentation remove the country? ([09](notebooks/phase2_multitask/09_stage2_augmentation_and_hear_bank.ipynb))

Eight options simulate what differs between countries: device responses (2A, and 2A-Z with phone
responses measured in Zambia), Freq-MixStyle (2B), reverberation (2C), background swaps (2D), speed
(2E), phone codecs (2F), time masking (2G) and bandwidth limits (2H). Each is judged against the
clean baseline by three paired measures:

$$\text{coverage} = \mathrm{CP}\big(f(x)\big) - \mathrm{CP}\big(f(Tx)\big), \quad
\text{preservation} = \overline{\mathrm{AUROC}}\big(f(Tx)\big) - \overline{\mathrm{AUROC}}(\text{clean}), \quad
\text{practical} = \overline{\mathrm{AUROC}}\big(\text{train on } f(x)\cup f(Tx)\big) - \overline{\mathrm{AUROC}}(\text{clean})$$

- Every option passed the candidate rule, but **each alone hid little** of the country; the
  strongest were Freq-MixStyle and phone codecs.
- **The combination** of all nine lowered the country probe by 0.275 with TB preservation −0.037
  (all 9,772 clips; the report's per-option Table 10 comes from a six-clips-per-person run).
- **In HeAR's embedding space** the combination lowered the country probe from 0.967 to 0.864, while
  TB moved by −0.033 (−0.075 to +0.006).
- Phone responses measured in Zambia were two to three times stronger than the synthetic curves, yet
  hid almost none of CODA's countries.

**Gate 2:** the combination passes and becomes the **embedding bank** for Stage 3: the clean clip
and four augmented copies of all 9,772 CODA clips, each encoded once by frozen HeAR. *Note: the
strength sweeps (report Figure 14) are switched off (`RUN_SWEEPS = False`) in the saved run.*

<p align="center">
  <img alt="One TB cough through every augmentation, as spectrograms: clean, device response, reverberation, background noise, speed, phone codecs, time masking, bandwidth and an 8 kHz low-pass." src="figures/phase2/stage2_augmentations_one_cough.png" width="100%">
</p>

<details>
<summary><b>More Stage 2 figures</b> (the low-frequency marker, Zambia phone responses, the Stage 2 map)</summary>

<p align="center"><img alt="TB minus non-TB power below 500 Hz after each augmentation: background noise removes the marker." src="figures/phase2/stage2_low_frequency_marker.png" width="720"></p>
<p align="center"><img alt="Phone-to-phone responses measured from Zambia's simultaneous recordings, and their strength against the synthetic equaliser curves." src="figures/phase2/stage2_zambia_phone_responses.png" width="100%"></p>
<p align="center"><img alt="Stage 2 map: country drop against TB change for every option; only the combination hides much of the country." src="figures/phase2/stage2_map.png" width="620"></p>

</details>

### 5.4 Stage 3 · The cough branch and the multitask model ([11](notebooks/phase2_multitask/11_stage3_multitask_model.ipynb))

**Step 2: a learned cough branch** (attention over a person's frozen HeAR embeddings). Each
configuration is chosen on the validation country, and only the chosen one is scored on held-out
countries, once.

| Configuration | Validation | Held out (attention) | Held out (mean pooling) |
|---|---:|---:|---:|
| Clean | 0.594 | 0.597 | — |
| Augmented copies | 0.593 | 0.575 | — |
| Rebalanced | 0.631 | 0.614 | 0.615 |
| **Augmented + rebalanced (chosen)** | **0.636** | **0.606** | 0.611 |
| Frozen HeAR + logistic regression (comparator) | 0.608 | 0.593 | — |

The chosen branch scored 0.606 against frozen HeAR's 0.593 (+0.014, −0.033 to +0.062), and its
person-level representation carried less country information (probe 0.949 against 0.991).
**Rebalancing** was the lever that helped; augmentation alone lowered held-out AUROC.

<p align="center">
  <img alt="Step 2: validation AUROC per cough-branch configuration, held-out AUROC of the chosen branch against frozen HeAR, and the person-level country probe." src="figures/phase2/stage3_step2_cough_branch.png" width="100%">
</p>

**Step 3: the multitask model**, with the extended questionnaire (the primary comparison inside CODA):

| Configuration | Validation | Held out | Minus questionnaire (95 % CI) | Sens. change | Spec. change |
|---|---:|---:|---|---:|---:|
| **Weighted, λ = 0.3 (chosen)** | **0.790** | **0.755** | **+0.000 (−0.019, +0.018)** | +0.027 | −0.010 |
| Focal, λ = 0.3 | 0.789 | 0.755 | +0.000 (−0.018, +0.019) | +0.017 | −0.008 |
| Asymmetric, λ = 0.3 | 0.790 | 0.754 | −0.001 (−0.020, +0.016) | +0.027 | +0.004 |
| Weighted, λ = 0 (no auxiliary losses) | 0.789 | 0.757 | +0.002 (−0.015, +0.018) | +0.017 | +0.006 |

*Rows other than the chosen one are exploratory. Questionnaire alone: validation 0.771, held out 0.755.*

Inside CODA the fused score followed the questionnaire head almost perfectly (rank correlation
**0.967**, against 0.444 with the cough head): the model **protects itself from a weak cough**. With
the nine shared items it ranked people as well as the questionnaire (+0.005) at a different
operating point (sensitivity +0.048, specificity −0.107). **Gate 3 failed** for every step and both
questionnaires: inside CODA, no configuration adds to the questionnaire.

<p align="center">
  <img alt="Step 3: validation AUROC of the four multitask configurations against the questionnaire, held-out AUROC of the chosen configuration against the questionnaire, and per-country sensitivity and specificity." src="figures/phase2/stage3_step3_multitask_vs_questionnaire.png" width="100%">
</p>

### 5.5 Gate 4 · The confirmatory external test ([12](notebooks/phase2_multitask/12_gate4_external_test.ipynb))

Every model is retrained on all of CODA and tested **once** on Zambia (primary) and Kenya.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gate4-dark.svg">
  <img alt="Gate 4. (a) AUROC of the questionnaire, frozen HeAR, the rebalanced cough branch and the multitask model on Zambia (all phones and each phone) and Kenya; the multitask model is highest everywhere. (b) Multitask minus questionnaire with 95 % intervals: +0.053 on Zambia, +0.049, +0.047 and +0.063 on Phones A, B and C, all above zero, and +0.013 on Kenya, crossing zero." src="figures/gate4-light.svg" width="100%">
</picture>

| Hypothesis (fingerprinted before the data were read) | Zambia, all phones | Kenya | Verdict |
|---|---|---|---|
| **H1** multitask beats questionnaire (AUROC) | **+0.053 (+0.020, +0.086)** | +0.013 (−0.037, +0.068) | **Supported (Zambia)** |
| H1 same, at thresholds transferred from CODA | spec. +0.007 (−0.026, +0.041); sens. +0.035 | descriptive | Not supported |
| H1b Step 1 OR rule beats questionnaire | spec. −0.172 (−0.228, −0.116) | descriptive | Not supported |
| H2 rebalanced branch beats frozen HeAR | +0.026 (−0.027, +0.085) | −0.014 (−0.109, +0.083) | Not supported |
| H3 augmentation adds nothing on top of rebalancing | −0.004 (−0.018, +0.008) | +0.001 | Supported (no gain) |

| AUROC | Questionnaire | Frozen HeAR | Rebalanced branch | Aug. + rebalanced | **Multitask** |
|---|---:|---:|---:|---:|---:|
| Zambia, all phones | 0.696 | 0.715 | 0.741 | 0.737 | **0.749** |
| Zambia, Phone A | 0.693 | 0.712 | 0.731 | 0.730 | **0.742** |
| Zambia, Phone B | 0.703 | 0.694 | 0.728 | 0.730 | **0.750** |
| Zambia, Phone C | 0.696 | 0.691 | 0.746 | 0.752 | **0.759** |
| Kenya, Pixel (case-control) | 0.668 | 0.599 | 0.585 | 0.586 | **0.681** |

The H1 gain (p ≈ 0.002) survives correction for four hypotheses and holds on each of the three
phones (+0.047 to +0.063). Strikingly, **the cough alone transferred well to Zambia**: frozen HeAR
scored 0.715, above the questionnaire, whereas general audio features had scored only 0.49–0.58
there in Phase I.

## 6. Ablations and alternatives

### 6.1 What mattered

| Choice | Evidence | Effect |
|---|---|---|
| **Health encoder** | HeAR vs VGGish inside held-out countries: +0.114 (+0.064, +0.168); cough alone 0.715 vs 0.49–0.58 on Zambia | **Large** |
| **Joint (multitask) training** | vs stacking the same sources, Zambia: +0.028 (+0.004, +0.053) | **Moderate** |
| **Questionnaire anchor** | Never significantly below the best single source in six settings (C2) | **Robustness** |
| Rebalanced training | Cough branch, CODA held-out: +0.017 (−0.014, +0.047); multitask, Zambia: −0.013 (−0.037, +0.010) | None externally |
| Acoustic augmentation | Country probe −0.10 in HeAR; cough branch −0.022 (−0.041, −0.003); multitask, Zambia: +0.002 | Hides country, costs TB |
| Attention pooling | vs mean pooling: −0.001 and −0.005 (both intervals include zero) | None |
| Loss (weighted, focal, asymmetric) | Held-out 0.754 to 0.757 vs questionnaire 0.755 | None |
| Auxiliary losses | Without them: held-out 0.757 vs 0.755 | None |
| LoRA adaptation of HeAR | vs a frozen head: −0.005 (−0.037, +0.024) | None |

Validation AUROC varied with a standard deviation of 0.010–0.024 across folds and seeds, so
differences below about 0.03 should be read as noise.

### 6.2 Simpler fusion: rules on fixed scores ([10](notebooks/ablations/10_stage3_step1_fusion_rules.ipynb))

A questionnaire score and a frozen-HeAR cough score combined by **stacking**, **gated stacking**
(interaction terms for people with HIV or at most one classic symptom), a **clinical rule** (the
questionnaire decides clear cases, the cough only an uncertain middle band), and **OR / AND** rules.
Thresholds are searched on a quantile grid and the finalist is chosen by 5-fold cross-validation
inside the validation country.

| Questionnaire | Finalist | Sens. change | Spec. change | AUROC change |
|---|---|---|---|---|
| Extended | Gated stacking | −0.055 (−0.096, −0.024) | +0.072 (+0.051, +0.094) | +0.003 (−0.011, +0.015) |
| Shared nine | OR rule | −0.076 (−0.127, −0.027) | +0.070 (+0.034, +0.105) | rule, not applicable |

Every apparent specificity gain was paid for with sensitivity: these are **moves along the
questionnaire's curve, not a better curve**. In Gate 4 the OR rule lost 17 points of specificity (H1b).

<p align="center">
  <img alt="How the clinical rule divides people in one held-out group: the questionnaire decides clear cases and the frozen-HeAR cough score decides an uncertain middle band." src="figures/ablations/step1_clinical_rule.png" width="560">
</p>

<details>
<summary><b>All Step 1 methods on the validation countries, and the finalist on held-out countries</b></summary>

<p align="center"><img alt="Cross-validated sensitivity and specificity of each fusion method on the validation countries, for both questionnaires; finalists in bold." src="figures/ablations/step1_methods_validation.png" width="100%"></p>
<p align="center"><img alt="Gated stacking against the questionnaire alone in each held-out country: arrows move along the questionnaire's curve, trading sensitivity for specificity." src="figures/ablations/step1_gated_stacking_heldout.png" width="100%"></p>

</details>

### 6.3 Attention against mean pooling (inside [11](notebooks/phase2_multitask/11_stage3_multitask_model.ipynb))

The same cough branch retrained with an equal-weight mean over a person's coughs, everything else
identical. Attention minus mean pooling inside held-out countries: **−0.001 (−0.015, +0.014)**
(rebalanced) and **−0.005 (−0.015, +0.006)** (augmented + rebalanced). The attention weights are
near-uniform: the top cough usually received 1.2 to 1.8 times an equal share.

<table>
  <tr>
    <td width="50%"><img alt="Attention against mean pooling: held-out AUROC is the same, and the paired difference interval includes zero." src="figures/ablations/attention_vs_mean_pooling.png" width="100%"></td>
    <td width="50%"><img alt="Attention concentration (mostly 1.2 to 1.8, where 1 is a plain average) and validation AUROC per epoch for the chosen cough branch." src="figures/phase2/stage3_attention_and_learning_curves.png" width="100%"></td>
  </tr>
</table>

### 6.4 What drives the external gain? ([13](notebooks/ablations/13_gate4_followup_e1_e5.ipynb), [14](notebooks/ablations/14_gate4_followup_c1_c3.ipynb), exploratory)

> ⚠️ Notebooks 13 and 14 were saved **without outputs**. The numbers below are from the report's
> Appendix G (Tables 16–23); re-running the notebooks reproduces them.

| Analysis | Question | Result |
|---|---|---|
| E1 | Without augmentation (so no Zambia-derived phone response) | Gain still +0.058 (+0.021, +0.097) |
| E2 | Coughs per person | One cough already beats the questionnaire (0.728 vs 0.696) |
| E3 | Subgroups | Largest with **at most one classic symptom**: +0.084 (+0.020, +0.150), where the cough alone (0.747) beats the questionnaire (0.673) |
| E4 | Across eleven settings | Gain rises with the cough's AUROC (r = +0.37) and falls with the questionnaire's (r = −0.36) |
| E5 | Local calibration on half of Zambia | Multitask clears 11.2 points more people without TB at matched 89–90 % sensitivity (0.400 vs 0.288; positive in 93 % of 500 splits) |
| C1 | Without rebalancing | 0.762; rebalancing does not drive the gain (−0.013, −0.037 to +0.010) |
| C2 | Against the best single source, chosen after the fact | Never significantly worse in six settings |
| C3 | **Against stacking the same two sources** | **Multitask +0.028 (+0.004, +0.053)**; vs stacking with frozen HeAR +0.011 (−0.019, +0.042) |

## 7. Phase I: what do cough models learn?

*Notebooks [01–06b](notebooks/phase1_diagnosis/). The midterm write-up is in [`docs/progress_report.pdf`](docs/progress_report.pdf).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gain-forest-dark.svg">
  <img alt="Forest plot of the gain from adding the cough (linear probes on general audio features) to the questionnaire: Zambia +0.019, Kenya −0.006, CODA random split +0.014, Zambia to Kenya −0.016, Kenya to Zambia −0.003, CODA leave-one-country-out pooled +0.008, CODA held-out Madagascar −0.076." src="figures/gain-forest-light.svg" width="100%">
</picture>

| Experiment | Finding |
|---|---|
| **Baseline reproduction** (01, 03, 04) | Zambia: cough 0.740 and questionnaire 0.749 against published 0.755 and 0.767 [4]; Kenya fine-tuned VGGish 0.658 per cough against 0.661 [5]; CODA features 0.70 [7] |
| **Leave-one-country-out** (04) | With general audio features the cough added only +0.008 pooled AUROC (p = 0.12); in Madagascar −0.076 |
| **Country shortcut test** (report Table 5) | Pooled minus within-country cough AUROC: VGGish +0.154, MFCC +0.136, spectrogram +0.129; a country-only model scores 0.695 pooled |
| **Country probe** (02, 03, 04, 06) | Phone in Zambia 0.99; country within CODA 0.90 (VGGish) to 0.94 (MFCC); nine countries 0.98, HeAR 0.997 |
| **Bacterial load** (04c) | Questionnaire rises from 0.653 (low load) to 0.758 (high load), trend p = 0.043; no cough representation does (all trend p > 0.5) |
| **Encoders** (05; OPERA and LoRA not yet in repo) | HeAR 0.623 inside held-out countries, OPERA-CT 0.588, VGGish 0.509; HeAR gain over the questionnaire +0.007 (−0.009, +0.025) |
| **First external test** (06) | CODA-trained general audio features score 0.49–0.58 on Zambia; HeAR 0.719, with a gain of +0.031 (+0.010, +0.053) |

<p align="center">
  <img alt="Experiment 2: within-country AUROC of each bacterial-load level against people without TB. The questionnaire rises with load; the cough representations stay flat." src="figures/phase1/bacterial_load.png" width="100%">
</p>

<details>
<summary><b>Phase I details: Zambia, Kenya and CODA figures</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/context-vs-tb-dark.svg">
  <img alt="Linear-probe AUROC from pretrained VGGish features: Zambia phone 0.912 vs TB 0.651; Kenya device 0.666 vs TB 0.712; CODA country 0.900 vs TB 0.675; Zambia vs Kenya country 0.986." src="figures/context-vs-tb-light.svg" width="100%">
</picture>

<p align="center"><img alt="CODA held-out countries: AUROC for questions only, cough only and both, and the gain from adding the cough per country." src="figures/coda/loco_auroc_and_gain.png" width="100%"></p>
<p align="center"><img alt="t-SNE of CODA coughs: coloured by country they cluster, coloured by TB status the positive cases are scattered." src="figures/coda/tsne_country_tb.png" width="100%"></p>
<p align="center"><img alt="One Zambian recording session on four devices: the coughs line up in time but each device has a different frequency response." src="figures/notebook/session_four_devices.png" width="100%"></p>
<p align="center"><img alt="Zambia baselines against the published values: questionnaire 0.759 vs 0.767 on all participants, cough VGGish 0.740 vs 0.755." src="figures/baseline-auroc-light.svg" width="100%"></p>
<p align="center"><img alt="Zambia to Kenya and Kenya to Zambia transfer: the cough drops close to chance across countries." src="figures/kenya/zambia_kenya_transfer.png" width="100%"></p>
<p align="center"><img alt="Midterm VGGish pipeline and architecture used for the Zambia baseline." src="figures/architecture-light.svg" width="100%"></p>

The Experiment 6 result tables and notes are in [`results/e6_external/`](results/e6_external/).

</details>

## 8. Discussion and limitations

**The answer is conditional.** Inside CODA's held-out countries, cough audio added nothing to the
questionnaire under any of thirteen configurations. In an independent Zambian cohort, the same kind
of model, trained once on all CODA countries, ranked TB better than the questionnaire in a
pre-registered test. Pooled evaluation would have hidden both halves: it overstated cough-only
accuracy by about 0.15 AUROC and could not show that the cough's value depends on the setting.

**Why Zambia differs from CODA.** The cough appears to help where it carries information comparable
to the questionnaire's: in Zambia frozen HeAR alone outscored the questionnaire (0.715 vs 0.696),
whereas in most CODA countries it trailed by 0.05 to 0.11, and Tanzania, where the cough was
strongest (0.698), showed a Zambia-like gain (+0.052). The follow-ups rule out or weaken three
alternatives: the number of coughs (E2), the Zambia-derived augmentation (E1) and country prevalence
(C1). South Africa shows that a strong cough does not always yield a gain (cough 0.628, gain −0.024).

**What the model contributes.** Because the better source changed between settings, a clinic could
only pick the right one after a labelled local study. The multitask model, trained once, matched or
exceeded the best single source everywhere without knowing which it was. Its value comes from the
health encoder, joint training and the questionnaire anchor, not from architectural detail.

**Deployment.** Thresholds do not travel: even the questionnaire lost 13 to 16 points of sensitivity
when its threshold moved between countries, so any triage tool needs **local calibration**, with
which the multitask model cleared 11 points more people without TB (E5). The cough's value
concentrates in **people with few classic symptoms**, suggesting targeted support rather than a
universal add-on.

**Limitations.**

- The confirmatory claim is limited to **ranking in Zambia** (H1); everything after Gate 4 is
  exploratory and post hoc.
- The three Zambian phones are not independent replications (the same 325 people recorded at once).
- Kenya, a case-control design with passive coughs and 21 participants lost to missing files, did
  not replicate the gain.
- Country hold-out mixes device, clinic, recruitment and disease severity; augmentation can only
  address recording differences.
- The augmentation bank used phone responses estimated from Zambian audio (disclosed; E1 shows the
  result does not depend on it).
- Labels are imperfect (trace-grade Xpert), samples are modest (57 TB cases in Zambia), Uganda
  dominated validation, and CODA contains only solicited clinic coughs on Android phones.
- Absolute performance (AUROC 0.75; specificity 0.40 at 90 % sensitivity with local calibration)
  remains far below the WHO target of 70 % specificity.

**Future directions.** (1) How many labelled local patients restore 90 % sensitivity with useful
specificity. (2) Match participants on symptoms and HIV status before measuring Δ, and compare the
same people's clinic and home coughs. (3) Prospectively test gating the cough by symptom profile.
(4) More external cohorts, starting with Peru [3]. (5) Richer cough decoders, such as temporal
models over HeAR's patch tokens.

## 9. Repository structure

```
IDL_F26_CoughTB/
├── README.md
├── docs/
│   ├── final_report.pdf                       # final report (24 pages)
│   └── progress_report.pdf                    # midterm progress report
├── notebooks/                                 # index: notebooks/README.md
│   ├── phase2_multitask/                      # ★ main pipeline
│   │   ├── 08_stage1_spectral_analysis.ipynb
│   │   ├── 09_stage2_augmentation_and_hear_bank.ipynb
│   │   ├── 11_stage3_multitask_model.ipynb    # ★ the multitask model
│   │   └── 12_gate4_external_test.ipynb       # ★ confirmatory test
│   ├── ablations/
│   │   ├── 10_stage3_step1_fusion_rules.ipynb
│   │   ├── 13_gate4_followup_e1_e5.ipynb      # code only (no saved outputs)
│   │   └── 14_gate4_followup_c1_c3.ipynb      # code only (no saved outputs)
│   ├── phase1_diagnosis/                      # 01–06b and 04c
│   └── archive/                               # an earlier run of notebook 11
├── figures/
│   ├── *-{light,dark}.svg                     # generated by scripts/make_figures.py
│   ├── phase1/  phase2/  ablations/           # figures from the Phase II notebooks
│   └── notebook/  kenya/  coda/               # figures from the Phase I notebooks
├── results/e6_external/                       # Experiment 6 aggregate tables and notes
├── scripts/make_figures.py                    # regenerates every SVG figure
└── .gitignore                                 # keeps data, features, weights and participant files out
```

## 10. Reproducing the results

All notebooks run as **private Kaggle notebooks** with Internet on.

| Secret | Needed by | What it is |
|---|---|---|
| `AZURE_STORAGE_CONNECTION_STRING` | 03–14 | Personal read-only token for the private `coda` and `tbscreen` containers |
| `HF_TOKEN` | 05, 06, 09, 12, 13, 14 | Hugging Face token with approved access to `google/hear-pytorch` |

To run anything on CODA you must be certified on Synapse and named in the data use statement.
Notebooks 06, 09 and 12–14 also need the Zambia bundles exported by notebook 01
(`zambia_segmented_coughs`, `zambia_metadata_cohort`) attached as a private Kaggle dataset.

**Order for the main pipeline.** `09` (on a GPU; writes the HeAR embedding bank
`v1/stage2_bank/hear_bank_9772_4.npz` to the private container) → `10` and `11` (read the bank) →
`12` (Gate 4; retrains on all of CODA, then reads Zambia and Kenya once) → `13`, `14` (exploratory
follow-ups on Gate 4's pipeline). Notebook 08 is an independent analysis of the raw 44.1 kHz clips.
Each notebook writes an aggregate-only results zip to `/kaggle/working/`.

To rebuild the SVG figures (deterministic, so regenerating them creates no diff):

```bash
pip install matplotlib
```

```bash
python scripts/make_figures.py
```

## 11. References

1. World Health Organization. *High-Priority Target Product Profiles for New Tuberculosis Diagnostics.* WHO, 2014.
2. D. Jaganath et al. "Accelerating cough-based algorithms for pulmonary tuberculosis screening: Results from the CODA TB DREAM Challenge." *Open Forum Infectious Diseases* 12(10), 2025.
3. A. J. Zimmer et al. "External validation of cough-based algorithms for pulmonary tuberculosis screening from the CODA TB DREAM Challenge using cough data from Peru." *Scientific Reports*, 2026.
4. W. Zhang, T. Teijeiro, J. Thevenot, D. Atienza. "Why ML-based cough models do not generalize: A systematic cross-dataset evaluation for tuberculosis screening." arXiv:2608.25846, 2026.
5. M. Sharma et al. "TBscreen: A passive cough classifier for tuberculosis screening with a controlled dataset." *Science Advances* 10(1), 2024.
6. S. Huddart et al. "Solicited cough sound analysis for tuberculosis triage testing: The CODA TB DREAM Challenge dataset." *Scientific Data* 11, 2024.
7. G. P. Kafentzis, E. Selisios. "Tuberculosis screening from cough audio: Baseline models, clinical variables, and uncertainty quantification." *Sensors* 26(4), 2026.
8. G. Frost, G. Theron, T. Niesler. "TB or not TB? Acoustic cough analysis for tuberculosis classification." *Interspeech*, 2022.
9. Z. Lu et al. "DeepGB-TB: A risk-balanced cross-attention gradient-boosted convolutional network for rapid, interpretable tuberculosis screening." *AAAI*, 2026; arXiv:2508.02741.
10. S. Baur et al. "HeAR: Health acoustic representations." arXiv:2403.02522, 2024.
11. Y. Zhang et al. "Towards open respiratory acoustic foundation models: Pretraining and benchmarking." *NeurIPS Datasets and Benchmarks*, 2024.
12. E. J. Hu et al. "LoRA: Low-rank adaptation of large language models." *ICLR*, 2022.
13. S. Hershey et al. "CNN architectures for large-scale audio classification." *ICASSP*, 2017.
14. H. Coppock et al. "Audio-based AI classifiers show no evidence of improved COVID-19 screening over simple symptoms checkers." *Nature Machine Intelligence* 6(2), 2024.
15. J.-W. Kim et al. "Stethoscope-guided supervised contrastive learning for cross-domain adaptation on respiratory sound classification." *ICASSP*, 2024.
16. T. Morocutti et al. "Device-robust acoustic scene classification via impulse response augmentation." *EUSIPCO*, 2023.
17. V. Lostanlen et al. "Per-channel energy normalization: Why and how." *IEEE Signal Processing Letters* 26(1), 2019.
18. W. Wang, D. Tran, M. Feiszli. "What makes training multi-modal classification networks hard?" *CVPR*, 2020.
19. M. Ilse, J. M. Tomczak, M. Welling. "Attention-based deep multiple instance learning." *ICML*, 2018.
20. T.-Y. Lin et al. "Focal loss for dense object detection." *ICCV*, 2017.
21. E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson. "Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach." *Biometrics* 44(3), 1988.

## 12. Team and acknowledgements

| Member | Contributions |
|---|---|
| **Martin Koome** | Project lead; shared evaluation harness; Phase I shortcut and bacterial-load analyses; questionnaire branch, fusion models and losses; statistics; write-up lead |
| **Yusuf Olaniyi** | Per-country standardisation and noise diagnosis; Stage 1 spectral analysis; clinical-rule thresholds; calibration; methods write-up |
| **Michael Quaicoe** | External datasets (Zambia, Kenya) and external tests; Stage 2 augmentation and Zambia phone responses; Gate 4 runs; augmentation write-up |
| **Odunayo Akinlade** | HeAR and OPERA encoders; LoRA adaptation; the augmented embedding bank; cough-branch decoders and pooling; architecture write-up |

- **Data:** the CODA TB DREAM Challenge consortium (Synapse `syn39711065`, under a data use
  agreement); CIDRZ and Google Health AI for the Zambia data; Sharma et al. for TBscreen [5].
- **Code reused:** Zhang et al.'s cough extractor, relabelling log and Zambia training recipe
  ([esl-epfl/tb-cough-generalization](https://github.com/esl-epfl/tb-cough-generalization), MIT);
  Google's AudioSet VGGish front end (Apache 2.0); VGGish weights from
  [harritaylor/torchvggish](https://github.com/harritaylor/torchvggish); HeAR (`google/hear-pytorch`).
- **AI use:** Claude (Anthropic) assisted with literature search, analysis design, notebook code and
  drafting. Every analysis notebook was validated on synthetic data with planted effects, and every
  reported number comes from the team's own Kaggle runs. See the report for the errors this caught.
- Course staff of 11-785 Introduction to Deep Learning at Carnegie Mellon University.
