# تقسيم الشغل الفاضل (Kaggle): MONET / CLIP + External validation على HAM10000

كل واحد عنده run واحدة تقريباً **3–5 ساعات GPU**، والأربعة يشتغلوا **في نفس الوقت** كل واحد على الـ Kaggle account بتاعه.

| الشخص | النوتبوك | الإعدادات | الوقت | الملف اللي يرجّعه |
|---|---|---|---|---|
| **أحمد** | (1) `02_external_validation_HAM10000.ipynb`  (2) `01_...` | (2): `GROUP="clip"`, `FEATURE_SETS=["image_only"]` | ~1 س + ~4 س | `results_external_ours.zip` + `results_clip_image_only.zip` |
| **جنى** | `01_foundation_models_MONET_CLIP.ipynb` | `GROUP="monet"`, `FEATURE_SETS=["no_confirm"]` | ~4–5 س (فيها XAI) | `results_monet_no_confirm.zip` |
| **ملك** | `01_foundation_models_MONET_CLIP.ipynb` | `GROUP="clip"`, `FEATURE_SETS=["no_confirm"]` | ~4–5 س (فيها XAI) | `results_clip_no_confirm.zip` |
| **عبدالرحمن** | `01_foundation_models_MONET_CLIP.ipynb` | `GROUP="monet"`, `FEATURE_SETS=["image_only"]` | ~3–4 س | `results_monet_image_only.zip` |

> مهم: محدش يغيّر أي حاجة غير السطرين `GROUP` و `FEATURE_SETS` (الـ epochs والـ protocol لازم يفضلوا زي الـ 13 موديل).

---

## الخطوات المشتركة للكل (مرة واحدة)
1. اعمل account على kaggle.com واعمل **Phone verification** (Settings → Phone) — من غيرها مفيش GPU ولا Internet.
2. **الداتا**: الأسهل كل واحد يرفع `data.zip` بنفسه:
   kaggle.com → **Datasets → New Dataset** → ارفع `data.zip` (موجود في الـ repo بعد `git lfs pull`) → اسمه `isic-dicm-17k` → **Private** → Create.
   (أو أحمد يرفعه ويضيفكم كـ collaborators من Settings بتاع الداتاسيت.)
3. **النوتبوك**: kaggle.com → **Code → New Notebook** → **File → Import Notebook** → اختار الـ `.ipynb` من `unified/kaggle/` في الـ repo.
4. في البانل اللي على اليمين:
   * **Session options → Accelerator: `GPU T4 x2`**
   * **Internet: On**
   * **+ Add Input**: الداتاسيت بتاعتك `isic-dicm-17k` **و** ابحث عن `skin cancer mnist ham10000` (بتاعة **kmader**) وضيفها.
5. عدّل سطري `GROUP` و `FEATURE_SETS` في أول code cell حسب الجدول.
6. فوق على اليمين: **Save Version → Save & Run All (Commit) → Save**.
   ده بيشتغل في الخلفية، تقدر تقفل اللابتوب. تابع من صفحة النوتبوك → **Versions/Logs**.
7. لما يخلص (الـ version يبقى ✅): افتح الـ version → **Output** → نزّل `results_....zip` وابعته لأحمد (Drive/WhatsApp — حجمه صغير، أقل من ~100 MB).

### لو حصلت مشكلة
* `NO GPU` في أول cell → نسيت تختار `GPU T4 x2` أو مفيش phone verification.
* `Attach HAM10000` / `Attach your ISIC-DICM-17K` → نسيت تضيف الـ input.
* الـ clone أو `pip` فشل → الـ Internet مش On.
* OOM → النوتبوك بتقلل الـ micro-batch لوحدها، متعملش حاجة.
* لو الـ version وقع (Error): ابعت لأحمد آخر 30 سطر من الـ Log.

---

## جنى — MONET مع الـ metadata (الـ run الأهم)
`GROUP = "monet"` · `FEATURE_SETS = ["no_confirm"]`
بيدرّب MONET ViT-L Early Fusion بالـ metadata (15 epoch)، يختبره على HAM10000، ويعمل XAI على نفس الـ 37 صورة.
ترجّع: `results_monet_no_confirm.zip`.

## ملك — CLIP مع الـ metadata (الـ control)
`GROUP = "clip"` · `FEATURE_SETS = ["no_confirm"]`
نفس اللي بتعمله جنى بالظبط بس بـ CLIP العادي (مش متدرب على جلد) — عشان نثبت إن الفرق جاي من الـ skin pretraining.
ترجّع: `results_clip_no_confirm.zip`.

## عبدالرحمن — MONET image-only (ablation)
`GROUP = "monet"` · `FEATURE_SETS = ["image_only"]`
MONET من غير metadata — يقيس الـ metadata بتضيف قد إيه لموديل متدرب أصلاً على الجلد.
ترجّع: `results_monet_image_only.zip`.

## أحمد — تجهيز + External validation + CLIP image-only + التجميع النهائي
**قبل ما الباقي يبدأ:** ابعتلهم الملف ده وتأكد إن آخر نسخة من الـ repo متعملها push.

1. **External validation للـ 20 موديل بتوعنا** (`02_external_validation_HAM10000.ipynb`):
   * على جهازك (من فولدر `unified`): `python kaggle/pack_for_kaggle.py` → بيعمل
     `C:\Users\Ahmed Mohsen\kaggle_upload\xai_checkpoints_patient.zip` (3.6 GB).
   * ارفعه كـ Private dataset اسمه `xai-checkpoints-patient`.
   * Import النوتبوك 02 → GPU T4 x2 + Internet On → Inputs: `isic-dicm-17k` + `kmader/skin-cancer-mnist-ham10000` + `xai-checkpoints-patient` → Save & Run All.
   * يرجّع `results_external_ours.zip` (~1 ساعة).
2. **CLIP image-only**: النوتبوك 01 بـ `GROUP="clip"`, `FEATURE_SETS=["image_only"]` → `results_clip_image_only.zip`.
3. **التجميع** (بعد ما الـ 5 zips يوصلوا): فك كل zip جوه `unified/` (Extract here — بيحط الملفات في `outputs_revision/` و `outputs_external/` لوحده)، وبعدين من فولدر `unified`:

```powershell
python external_eval.py --report --csv outputs_external/ours/external_results.csv outputs_external/monet_no_confirm/external_results.csv outputs_external/monet_image_only/external_results.csv outputs_external/clip_no_confirm/external_results.csv outputs_external/clip_image_only/external_results.csv --out outputs_external
```
```powershell
python revision_analysis.py
```
```powershell
python plot_common_xai.py
```
```powershell
python plot_xai_cases.py
```
النتيجة: `outputs_external/table_external.tex`, `fig_external_shift`, `external_summary.json` (مقارنة MONET vs CLIP vs ImageNet، مع/من غير metadata، internal vs external)، والـ ranking والـ XAI figures متحدّثين بالموديلين الجداد.

---

## الأسئلة اللي الـ runs دي بتجاوب عليها
| المقارنة | بتقيس إيه |
|---|---|
| MONET+meta vs CLIP+meta | فايدة الـ pretraining على صور الجلد (نفس الـ architecture بالظبط) |
| MONET+meta vs ViT-EF (ImageNet) بتاعنا | الـ foundation model المتخصص vs الموديل بتاعنا مع الـ metadata |
| X+meta vs X image-only | الـ metadata بتضيف قد إيه لكل backbone |
| internal AUC vs HAM10000 AUC | مين بيعمل generalize على داتا خارجية (lesion-disjoint) |
