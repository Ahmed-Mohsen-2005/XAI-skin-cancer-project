# Kaggle runs: skin-pretrained foundation model (MONET) + external validation (HAM10000)

| Notebook | What | GPU time (T4) |
|---|---|---|
| `01_foundation_models_MONET_CLIP.ipynb`, `GROUP="monet"` | MONET ViT-L/14 Early Fusion: metadata + image-only, HAM10000, XAI | ~6-9 h |
| `01_foundation_models_MONET_CLIP.ipynb`, `GROUP="clip"` | OpenAI CLIP ViT-L/14 (control, no skin data), same runs | ~6-9 h |
| `02_external_validation_HAM10000.ipynb` | our 20 trained patient-split models on HAM10000 (no training) | ~1 h |

All three are independent: run them at the same time on different accounts (Kaggle gives ~30 GPU h / week per account).

## One-time setup
1. **Datasets** (kaggle.com -> Datasets -> New Dataset, *Private*):
   * `isic-dicm-17k`: upload `data.zip` (Kaggle extracts it; the notebooks also accept the zip as is).
   * `xai-checkpoints-patient` (only for notebook 02): first run locally
     `python kaggle/pack_for_kaggle.py` -> `C:\Users\<you>\kaggle_upload\xai_checkpoints_patient.zip` (3.6 GB), then upload it.
   * Share both datasets with teammates who run notebooks on their accounts.
2. **Notebook**: kaggle.com -> Code -> New Notebook -> File -> Import Notebook -> choose the `.ipynb`.
3. Right panel:
   * **Session options -> Accelerator: GPU T4 x2**, **Internet: ON** (phone verification needed once).
   * **+ Add Input**: your `isic-dicm-17k`, and `kmader/skin-cancer-mnist-ham10000` (search "skin cancer mnist ham10000");
     notebook 02 also needs `xai-checkpoints-patient`.
4. Notebook 01 only: set `GROUP = "monet"` or `"clip"` in the first code cell.
5. **Save Version -> Save & Run All (Commit)**. It runs in the background (browser may be closed).
   Interactive "Run All" also works but stops when the browser tab sleeps.

## After it finishes
Version page -> **Output** -> download `results_monet.zip`, `results_clip.zip`, `results_external_ours.zip`, and
extract each into `unified/` (they contain `outputs_revision/...` and `outputs_external/...`). Then locally:

```
python external_eval.py --report --csv outputs_external/ours/external_results.csv outputs_external/monet/external_results.csv outputs_external/clip/external_results.csv --out outputs_external
python revision_analysis.py
python plot_common_xai.py
python plot_xai_cases.py
```

## Design (why the comparison is fair)
* **Same head, same protocol**: MONET and CLIP differ only in the pretraining data of an identical ViT-L/14
  (dermatology image-text pairs vs web image-text pairs). ImageNet ViT-B is the existing 13-model benchmark.
  So MONET vs CLIP = effect of *skin* pretraining; CLIP vs ImageNet = effect of the backbone/size.
* Metadata enters exactly as in our Early-Fusion model; the image-only run measures the metadata gain for each backbone.
* CLIP pixel normalisation is folded into the patch-embedding weights, so all models share one data pipeline.
* **HAM10000 is not automatically external**: 1,910 ISIC-DICM-17K images are HAM10000 images. `external_eval.py` removes
  them and every other image of the same `lesion_id` (`ham_dedup.json` records the counts). Thresholds and temperatures
  are frozen from our validation set: no re-tuning on HAM.
* Endpoints: melanoma vs nevus (primary), melanoma vs all, histopathology-confirmed only; AUC with bootstrap 95 % CI,
  balanced accuracy, sensitivity, specificity, ECE.
