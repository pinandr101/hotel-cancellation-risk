"""Применить обученный препроцессор к произвольному CSV без подбора статистик.

python -m src.features.prepare data/initial/initial.csv --output data/processed/check.npz
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from .features import load_ready_data


def process_file(path, preprocessor_path="models/preprocessor_v1.joblib", output="data/processed/prepared.npz"):
    frame, report = load_ready_data(path)
    transformer = joblib.load(preprocessor_path)
    table = transformer.transform(frame)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if sparse.issparse(table):
        sparse.save_npz(target, table.tocsr())
    else:
        if target.suffix != ".npy":
            target = target.with_suffix(".npy")
        np.save(target, table)
    report.update({"matrix_rows": int(table.shape[0]), "matrix_columns": int(table.shape[1]),
                   "file": str(path), "matrix_path": str(target)})
    target.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="CSV исходной части или новой порции")
    parser.add_argument("--preprocessor", default="models/preprocessor_v1.joblib")
    parser.add_argument("--output", default="data/processed/prepared.npz")
    args = parser.parse_args()
    print(json.dumps(process_file(args.source,args.preprocessor,args.output),ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
