"""Zip the patient-split checkpoints for the Kaggle external-validation notebook (02_...).

    python kaggle/pack_for_kaggle.py                      # -> ~/kaggle_upload/xai_checkpoints_patient.zip
    python kaggle/pack_for_kaggle.py --out E:/somewhere.zip

Takes outputs_revision/<run>/{best.pt, results.json} for every seed-42 patient run
(13 models with metadata + image-only / no-melanocytic ablations). Stored uncompressed
(.pt files do not compress) so zipping is fast. Upload the zip as a private Kaggle dataset.
"""
import argparse, glob, os, re, zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=os.path.join(HERE, "outputs_revision"))
ap.add_argument("--match", default=r".*__(no_confirm|image_only|no_melanocytic)__patient$")
ap.add_argument("--out", default=os.path.join(os.path.expanduser("~"), "kaggle_upload", "xai_checkpoints_patient.zip"))
a = ap.parse_args()

runs = sorted(d for d in glob.glob(os.path.join(a.runs, "*"))
              if re.match(a.match, os.path.basename(d)) and os.path.exists(os.path.join(d, "best.pt"))
              and os.path.exists(os.path.join(d, "results.json")))
assert runs, f"no finished runs matching {a.match} in {a.runs}"
os.makedirs(os.path.dirname(a.out), exist_ok=True)
total = 0
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for d in runs:
        for f in ("best.pt", "results.json"):
            p = os.path.join(d, f)
            z.write(p, f"checkpoints/{os.path.basename(d)}/{f}")
            total += os.path.getsize(p)
        print("+", os.path.basename(d))
print(f"{len(runs)} runs, {total / 2**30:.2f} GB -> {a.out}")
