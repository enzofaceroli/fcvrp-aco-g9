from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")


def parse_instance(filepath):
    tokens = filepath.read_text(encoding="utf-8").split()
    n = int(tokens[0])
    L = int(tokens[1])
    V_total = int(tokens[2])
    Q = int(tokens[3])
    K = int(tokens[4])

    idx = 5
    n_l = np.array(tokens[idx : idx + L], dtype=int)
    idx += L
    v_l = np.array(tokens[idx : idx + L], dtype=int)
    idx += L
    d_l = np.array(tokens[idx : idx + L], dtype=int)

    return {
        "n": n,
        "L": L,
        "V_total": V_total,
        "Q": Q,
        "K": K,
        "n_l_mean": float(n_l.mean()),
        "v_l_mean": float(v_l.mean()),
        "d_l_mean": float(d_l.mean()),
        "visit_ratio": float(V_total / n),
        "cap_tightness": float(np.sum(v_l * d_l) / (K * Q)),
    }


def detect_subset(path_str):
    lower = path_str.lower()
    if "bernardino" in lower:
        return "Subconjunto 1 (BP)"
    if "toulis" in lower:
        return "Subconjunto 2 (TZ)"
    return "Outro"


def main():
    lines = [
        line.strip()
        for line in Path("instances.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records = []
    for path_str in lines:
        filepath = Path(path_str) if Path(path_str).exists() else DATA_DIR / path_str
        row = parse_instance(filepath)
        row["subset"] = detect_subset(path_str)
        records.append(row)

    df = pd.DataFrame(records)
    metrics = ["n", "L", "V_total", "Q", "K", "n_l_mean", "v_l_mean", "d_l_mean", "visit_ratio", "cap_tightness"]

    groups = {
        "Subconjunto 1 (BP)": df[df["subset"] == "Subconjunto 1 (BP)"],
        "Subconjunto 2 (TZ)": df[df["subset"] == "Subconjunto 2 (TZ)"],
        "Total": df,
    }

    summary_rows = []
    for group_name, sub_df in groups.items():
        if sub_df.empty:
            continue
        for m in metrics:
            summary_rows.append(
                {
                    "Subconjunto": group_name,
                    "Instancias": len(sub_df),
                    "Atributo": m,
                    "Min": round(float(sub_df[m].min()), 2),
                    "Media": round(float(sub_df[m].mean()), 2),
                    "Max": round(float(sub_df[m].max()), 2),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("dataset_summary.csv", sep=";", decimal=".", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()