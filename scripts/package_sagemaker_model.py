import argparse
import tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILES=[
"src/__init__.py","src/agent/__init__.py","src/agent/schemas.py",
"src/data/__init__.py","src/data/preprocessor.py","src/data/feature_engineer.py",
"src/models/__init__.py","src/models/scorer.py","config/settings.yaml",
"data/models/fraud_detector_model.joblib","data/models/preprocessor.joblib",
"data/models/feature_engineer.joblib","data/reports/model_metrics.json",
]
p=argparse.ArgumentParser()
p.add_argument("--output",default=".aws-build/sagemaker/model.tar.gz")
args=p.parse_args()
out=(ROOT/args.output).resolve()
missing=[f for f in FILES if not (ROOT/f).is_file()]
if missing: raise SystemExit("Missing model files: "+", ".join(missing))
out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,"w:gz") as archive:
    for f in FILES: archive.add(ROOT/f,arcname=f,recursive=False)
print(out)
