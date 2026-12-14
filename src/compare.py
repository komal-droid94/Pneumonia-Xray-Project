"""Compare class-imbalance strategies (or any experiments) side by side.

    python -m src.train --name none     --imbalance none     --folds 3 --epochs 3
    python -m src.train --name focal    --imbalance focal    --folds 3 --epochs 3
    python -m src.train --name oversamp --imbalance oversample --folds 3 --epochs 3
    python -m src.compare

Reads every outputs/**/cv_summary.json and prints/saves a table to
outputs/imbalance_comparison.md. Use it in your report to justify the strategy you chose.
"""
import json

import pandas as pd

from . import config


def main():
    rows = []
    for path in sorted(config.OUTPUTS_DIR.rglob("cv_summary.json")):
        s = json.loads(path.read_text())
        name = "main" if path.parent == config.OUTPUTS_DIR else path.parent.name
        a, at05, op = s["args"], s["oof_threshold_0_5"], s["oof_clinical_threshold"]
        rows.append(dict(run=name, imbalance=a["imbalance"], arch=a["arch"], folds=a["folds"],
                         epochs=a["epochs"], auc=at05["auc_roc"],
                         sens_at_0_5=at05["sensitivity"], spec_at_0_5=at05["specificity"],
                         bal_acc_at_0_5=at05["balanced_accuracy"],
                         spec_at_95_sens=op["specificity"]))
    if not rows:
        print("No cv_summary.json found — run src.train first.")
        return
    df = pd.DataFrame(rows).round(4)
    print(df.to_string(index=False))
    header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
    (config.OUTPUTS_DIR / "imbalance_comparison.md").write_text(header + body + "\n", encoding="utf-8")
    print(f"\nSaved {config.OUTPUTS_DIR / 'imbalance_comparison.md'}")


if __name__ == "__main__":
    main()
