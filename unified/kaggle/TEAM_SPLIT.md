# تقسيم الشغل الفاضل (Kaggle): MONET / CLIP + External validation على Derm7pt

كل واحد عنده run واحدة تقريباً **3–5 ساعات GPU**، والأربعة يشتغلوا **في نفس الوقت** كل واحد على الـ Kaggle account بتاعه.

> **كل واحد له نوتبوك جاهزة متظبطة في `unified/kaggle/team/`** — اعملها Import وشغّلها على طول، من غير ما تعدّل أي حاجة.

| الشخص | النوتبوك الجاهزة (`kaggle/team/`) | بتعمل إيه | الوقت | الملف اللي يرجّعه |
|---|---|---|---|---|
| **أحمد** | (1) `Ahmed_external_validation_Derm7pt.ipynb`  (2) `Ahmed_clip_image_only.ipynb` | (1) الـ 20 موديل بتوعنا على Derm7pt (2) CLIP image-only | ~1 س + ~4 س | `results_external_ours.zip` + `results_clip_image_only.zip` |
| **جنى** | `Jana_monet_no_confirm.ipynb` | MONET + metadata | ~4–5 س (فيها XAI) | `results_monet_no_confirm.zip` |
| **ملك** | `Malak_clip_no_confirm.ipynb` | CLIP + metadata | ~4–5 س (فيها XAI) | `results_clip_no_confirm.zip` |
| **عبدالرحمن** | `Abdelrahman_monet_image_only.ipynb` | MONET image-only | ~3–4 س | `results_monet_image_only.zip` |

> مهم: محدش يعدّل أي حاجة في النوتبوك (الإعدادات متظبطة، والـ epochs والـ protocol لازم يفضلوا زي الـ 13 موديل).

---

> ملاحظة: HAM10000 اتلغى لأن كل الميلانوما اللي فيه موجودة أصلاً في الداتا بتاعتنا، والبديل Derm7pt.

## الخطوات المشتركة للكل (مرة واحدة)
1. اعمل account على kaggle.com واعمل **Phone verification** (Settings → Phone) — من غيرها مفيش GPU ولا Internet.
2. **الداتا**: الأسهل كل واحد يرفع `data.zip` بنفسه:
   kaggle.com → **Datasets → New Dataset** → ارفع `data.zip` (موجود في الـ repo بعد `git lfs pull`) → اسمه `isic-dicm-17k` → **Private** → Create.
   (أو أحمد يرفعه ويضيفكم كـ collaborators من Settings بتاع الداتاسيت.)
3. **النوتبوك**: kaggle.com → **Code → New Notebook** → **File → Import Notebook** → اختار النوتبوك بتاعتك من `unified/kaggle/team/` (نزّلها من GitHub: افتح الملف → زرار Download raw file).
4. في البانل اللي على اليمين:
   * **Session options → Accelerator: `GPU T4 x2`**
   * **Internet: On**
   * **+ Add Input**: الداتاسيت بتاعتك `isic-dicm-17k` **و** ابحث عن `derm7pt` وضيفها (لازم يكون جواها `meta/meta.csv` وفولدر `images`).
5. متعدّلش أي حاجة — الإعدادات جاهزة.
6. فوق على اليمين: **Save Version → Save & Run All (Commit) → Save**.
   ده بيشتغل في الخلفية، تقدر تقفل اللابتوب. تابع من صفحة النوتبوك → **Versions/Logs**.
7. لما يخلص (الـ version يبقى ✅): افتح الـ version → **Output** → نزّل `results_....zip` وابعته لأحمد (Drive/WhatsApp — حجمه صغير، أقل من ~100 MB).

### لو حصلت مشكلة
* `NO GPU` في أول cell → نسيت تختار `GPU T4 x2` أو مفيش phone verification.
* `Attach Derm7pt` / `Attach your ISIC-DICM-17K` → نسيت تضيف الـ input.
* الـ clone أو `pip` فشل → الـ Internet مش On.
* OOM → النوتبوك بتقلل الـ micro-batch لوحدها، متعملش حاجة.
* لو الـ version وقع (Error): ابعت لأحمد آخر 30 سطر من الـ Log.

---

## جنى — MONET مع الـ metadata (الـ run الأهم)
النوتبوك: **`kaggle/team/Jana_monet_no_confirm.ipynb`**
`GROUP = "monet"` · `FEATURE_SETS = ["no_confirm"]`
بيدرّب MONET ViT-L Early Fusion بالـ metadata (15 epoch)، يختبره على Derm7pt، ويعمل XAI على نفس الـ 37 صورة.
ترجّع: `results_monet_no_confirm.zip`.

## ملك — CLIP مع الـ metadata (الـ control)
النوتبوك: **`kaggle/team/Malak_clip_no_confirm.ipynb`**
`GROUP = "clip"` · `FEATURE_SETS = ["no_confirm"]`
نفس اللي بتعمله جنى بالظبط بس بـ CLIP العادي (مش متدرب على جلد) — عشان نثبت إن الفرق جاي من الـ skin pretraining.
ترجّع: `results_clip_no_confirm.zip`.

## عبدالرحمن — MONET image-only (ablation)
النوتبوك: **`kaggle/team/Abdelrahman_monet_image_only.ipynb`**
`GROUP = "monet"` · `FEATURE_SETS = ["image_only"]`
MONET من غير metadata — يقيس الـ metadata بتضيف قد إيه لموديل متدرب أصلاً على الجلد.
ترجّع: `results_monet_image_only.zip`.

## أحمد — تجهيز + External validation + CLIP image-only + التجميع النهائي
**قبل ما الباقي يبدأ:** ابعتلهم الملف ده وتأكد إن آخر نسخة من الـ repo متعملها push.

1. **External validation للـ 20 موديل بتوعنا** (`02_external_validation_Derm7pt.ipynb`):
   * على جهازك (من فولدر `unified`): `python kaggle/pack_for_kaggle.py` → بيعمل
     `C:\Users\Ahmed Mohsen\kaggle_upload\xai_checkpoints_patient.zip` (3.6 GB).
   * ارفعه كـ Private dataset اسمه `xai-checkpoints-patient`.
   * Import `Ahmed_external_validation_Derm7pt.ipynb` → GPU T4 x2 + Internet On → Inputs: `isic-dicm-17k` + `derm7pt` + `xai-checkpoints-patient` → Save & Run All.
   * يرجّع `results_external_ours.zip` (~1 ساعة).
2. **CLIP image-only**: `Ahmed_clip_image_only.ipynb` → `results_clip_image_only.zip`.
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
| internal AUC vs Derm7pt AUC | مين بيعمل generalize على داتا خارجية (مش من ISIC خالص) |
