# Notebooks

Numbers follow Appendix I of the [final report](../docs/final_report.pdf). Every notebook runs on a
**private Kaggle notebook** against the team's private data container; none of them contains data.

## Main pipeline: from the diagnosis to the multitask model

These four notebooks produce the final model and the confirmatory result. Run them in this order.

| # | Notebook | What it does | Gate | Outputs saved |
|---|---|---|---|---|
| 08 | [`phase2_multitask/08_stage1_spectral_analysis.ipynb`](phase2_multitask/08_stage1_spectral_analysis.ipynb) | Where do TB and country information live? Six frequency bands × time segments, loudness controls, four front ends | Gate 1 | ✅ |
| 09 | [`phase2_multitask/09_stage2_augmentation_and_hear_bank.ipynb`](phase2_multitask/09_stage2_augmentation_and_hear_bank.ipynb) | Nine augmentations judged by coverage and TB preservation; builds the **HeAR embedding bank** (clean + 4 augmented copies of all 9,772 CODA clips) | Gate 2 | ✅ |
| **11** | [**`phase2_multitask/11_stage3_multitask_model.ipynb`**](phase2_multitask/11_stage3_multitask_model.ipynb) | **The model.** Step 2: attention-pooled cough branch on frozen HeAR (clean / augmented / rebalanced). Step 3: the **multitask model** (cough branch + questionnaire branch + fusion head, auxiliary losses) | Gate 3 | ✅ |
| **12** | [**`phase2_multitask/12_gate4_external_test.ipynb`**](phase2_multitask/12_gate4_external_test.ipynb) | **Confirmatory test.** Protocol fingerprinted (SHA-256) before reading Zambia and Kenya; every model retrained on all of CODA and tested once | Gate 4 | ✅ |

## Ablations and alternatives

Simpler alternatives to the multitask model, and stress tests of its result.

| # | Notebook | Question | Outputs saved |
|---|---|---|---|
| 10 | [`ablations/10_stage3_step1_fusion_rules.ipynb`](ablations/10_stage3_step1_fusion_rules.ipynb) | Do rules on fixed scores (stacking, gated stacking, clinical rule, OR, AND) beat the questionnaire? | ✅ |
| 11 | *inside* notebook 11 | Cough-branch levers (augmentation, rebalancing), **attention vs mean pooling**, loss (weighted / focal / asymmetric) and **auxiliary losses on or off** | ✅ |
| 13 | [`ablations/13_gate4_followup_e1_e5.ipynb`](ablations/13_gate4_followup_e1_e5.ipynb) | Exploratory E1–E5: without augmentation, coughs per person, subgroups, gain vs source strength, local recalibration | ⚠️ code only |
| 14 | [`ablations/14_gate4_followup_c1_c3.ipynb`](ablations/14_gate4_followup_c1_c3.ipynb) | Exploratory C1–C3: without rebalancing, against the best single source, **multitask vs stacking** | ⚠️ code only |

⚠️ Notebooks 13 and 14 were saved without their outputs; the numbers they produced are in
Appendix G of the report (Tables 16–23).

## Phase I: what do cough models learn?

| # | Notebook | What it does |
|---|---|---|
| 01 | [`phase1_diagnosis/01_zambia_baseline.ipynb`](phase1_diagnosis/01_zambia_baseline.ipynb) | Zambia data audit, cough segmentation, cohort, baseline reproduction (questionnaire and fine-tuned VGGish) |
| 02 | [`phase1_diagnosis/02_embedding_analysis.ipynb`](phase1_diagnosis/02_embedding_analysis.ipynb) | Zambia: phone vs TB probes, same-cough distances, unseen phone |
| 03 | [`phase1_diagnosis/03_kenya_tbscreen_baselines.ipynb`](phase1_diagnosis/03_kenya_tbscreen_baselines.ipynb) | Kenya TBscreen baselines, device analysis, Zambia ↔ Kenya transfer |
| 04 | [`phase1_diagnosis/04_coda_leave_one_country_out.ipynb`](phase1_diagnosis/04_coda_leave_one_country_out.ipynb) | CODA random split, leave-one-country-out, frozen thresholds, country probe |
| 04c | [`phase1_diagnosis/04c_coda_bacterial_load.ipynb`](phase1_diagnosis/04c_coda_bacterial_load.ipynb) | Notebook 04 with the published CODA features added, plus **Experiment 2: bacterial-load check** |
| 05 | [`phase1_diagnosis/05_hear_encoders.ipynb`](phase1_diagnosis/05_hear_encoders.ipynb) | HeAR encoder on CODA (Experiment 4) |
| 06 | [`phase1_diagnosis/06_external_test_zambia_kenya.ipynb`](phase1_diagnosis/06_external_test_zambia_kenya.ipynb) | First external test: CODA-trained probes on Zambia and Kenya, nine-country probe (Experiment 6; results in [`results/e6_external/`](../results/e6_external/)) |
| 06b | [`phase1_diagnosis/06b_kenya_to_zambia_checks.ipynb`](phase1_diagnosis/06b_kenya_to_zambia_checks.ipynb) | Follow-up checks on the Kenya → Zambia gain |

**Not in the repository yet** (listed in the report's Appendix I): 04b country-shortcut test,
per-country standardisation, OPERA-CT encoder, 07 subgroups and LoRA adaptation.

## Archive

[`archive/11_stage3_multitask_model_earlier_run.ipynb`](archive/11_stage3_multitask_model_earlier_run.ipynb)
is an earlier run of notebook 11, kept for the record. It lacks the attention-vs-mean-pooling
ablation and shows only the chosen configurations on held-out countries; its Step 2 and Step 3
numbers are otherwise the same as in notebook 11.
