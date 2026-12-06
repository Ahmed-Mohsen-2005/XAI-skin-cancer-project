# Kaggle runs: skin-pretrained foundation model (MONET) + external validation (Derm7pt)

| Notebook | What | GPU time (T4) |
|---|---|---|
| `01_foundation_models_MONET_CLIP.ipynb`, `GROUP="monet"` | MONET ViT-L/14 Early Fusion: metadata + image-only, Derm7pt, XAI | ~6-9 h |
| `01_foundation_models_MONET_CLIP.ipynb`, `GROUP="clip"` | OpenAI CLIP ViT-L/14 (control, no skin data), same runs | ~6-9 h |
| `02_external_validation_Derm7pt.ipynb` | our 20 trained patient-split models on Derm7pt (no training) | ~1 h |

All are independent: run them at the same time on different accounts (Kaggle gives ~30 GPU h / week per account).
**Who runs what: see [TEAM_SPLIT.md](TEAM_SPLIT.md)** (notebook 01 is split into 4 runs with `FEATURE_SETS`).

## One-time setup
1. **Datasets** (kaggle.com -> Datasets -> New Dataset, *Private*):
   * `isic-dicm-17k`: upload `data.zip` (Kaggle extracts it; the notebooks also accept the zip as is).
   * `xai-checkpoints-patient` (only for notebook 02): first run locally
     `python kaggle/pack_for_kaggle.py` -> `C:\Users\<you>\kaggle_upload\xai_checkpoints_patient.zip` (3.6 GB), then upload it.
   * Share both datasets with teammates who run notebooks on their accounts.
2. **Notebook**: kaggle.com -> Code -> New Notebook -> File -> Import Notebook -> choose the `.ipynb`.
3. Right panel:
   * **Session options -> Accelerator: GPU T4 x2**, **Internet: ON** (phone verification needed once).
   * **+ Add Input**: your `isic-dicm-17k`, and `derm7pt` (search "derm7pt" in + Add Input; it must contain `meta/meta.csv` and `images/`);
     notebook 02 also needs `xai-checkpoints-patient`.
4. Notebook 01 only: set `GROUP` (`"monet"`/`"clip"`) and `FEATURE_SETS` (`["no_confirm"]`, `["image_only"]` or both) in the first code cell.
5. **Save Version -> Save & Run All (Commit)**. It runs in the background (browser may be closed).
   Interactive "Run All" also works but stops when the browser tab sleeps.

## After it finishes
Version page -> **Output** -> download `results_<GROUP>_<feature sets>.zip` / `results_external_ours.zip`, extract each into
`unified/`, then run the merge commands in [TEAM_SPLIT.md](TEAM_SPLIT.md) (Ahmed, step 3).

## Design (why the comparison is fair)
* **Same head, same protocol**: MONET and CLIP differ only in the pretraining data of an identical ViT-L/14
  (dermatology image-text pairs vs web image-text pairs). ImageNet ViT-B is the existing 13-model benchmark.
  So MONET vs CLIP = effect of *skin* pretraining; CLIP vs ImageNet = effect of the backbone/size.
* Metadata enters exactly as in our Early-Fusion model; the image-only run measures the metadata gain for each backbone.
* CLIP pixel normalisation is folded into the patch-embedding weights, so all models share one data pipeline.
* **External set = Derm7pt** (Kawahara et al. 2018, Argenziano atlas, ~250 melanomas): not in the ISIC archive.
  **HAM10000 cannot be used**: ISIC-DICM-17K contains ISIC-2019 (which includes HAM10000) and 581 ISIC-2020 melanomas;
  after removing overlapping lesions HAM10000 has **0 melanomas left** (1,910 overlapping images, 1,393 lesions).
  Thresholds and temperatures are frozen from our validation set: no re-tuning on the external set.
  Derm7pt has no age: age is set to the training median (documented limitation).
* Endpoints: melanoma vs nevus (primary), melanoma vs all, histopathology-confirmed only; AUC with bootstrap 95 % CI,
  balanced accuracy, sensitivity, specificity, ECE.
