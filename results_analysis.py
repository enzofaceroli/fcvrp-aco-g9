from pathlib import Path
import pandas as pd

RESULTS_PATH = Path("results_summary.csv")
REF_DIRS = [
    ("Bernardino e Paias (BP)", Path("data/ref_solutions_bp")),
    ("Toulis e Zachariadis (TZ)", Path("data/ref_solutions_tz")),
]


def load_references():
    rows = []
    for subset_name, folder in REF_DIRS:
        for file_path in sorted(folder.glob("*.txt")):
            with file_path.open(encoding="utf-8") as f:
                first_line = f.readline().strip()
            cost = float(first_line.split(":", 1)[1].strip())
            rows.append({"key": file_path.stem, "subset": subset_name, "f_lit": cost})
    return pd.DataFrame(rows).drop_duplicates(subset=["key"])


def main():
    res = pd.read_csv(RESULTS_PATH, sep=";")
    cols = {c.lower().strip(): c for c in res.columns}

    inst_col = next((cols[k] for k in cols if "inst" in k or "path" in k or "file" in k), res.columns[0])
    best_col = next((cols[k] for k in cols if "best" in k or "min" in k), None)
    mean_col = next((cols[k] for k in cols if "mean" in k or "avg" in k or "med" in k), None)
    std_col = next((cols[k] for k in cols if "std" in k or "desv" in k), None)
    time_col = next((cols[k] for k in cols if "time" in k or "temp" in k), None)
    iter_col = next((cols[k] for k in cols if "iter" in k), None)

    res["key"] = res[inst_col].astype(str).apply(lambda s: Path(s.strip()).stem)
    if "subset" in cols:
        res = res.drop(columns=[cols["subset"]])

    ref = load_references()
    df = res.merge(ref, on="key", how="inner")

    df["gap_best"] = (df[best_col] - df["f_lit"]) / df["f_lit"] * 100.0
    df["gap_avg"] = (df[mean_col] - df["f_lit"]) / df["f_lit"] * 100.0
    df["hit_bks"] = df[best_col] <= df["f_lit"]
    df["beat_bks"] = df[best_col] < df["f_lit"]

    df.to_csv("results_with_gap.csv", sep=";", decimal=".", index=False)

    groups = [
        ("Bernardino e Paias (BP)", df[df["subset"] == "Bernardino e Paias (BP)"]),
        ("Toulis e Zachariadis (TZ)", df[df["subset"] == "Toulis e Zachariadis (TZ)"]),
        ("Total", df),
    ]

    summary = []
    for name, sub in groups:
        if sub.empty:
            continue
        row = {
            "Conjunto": name,
            "Inst": len(sub),
            "Gap_Best_Med(%)": round(float(sub["gap_best"].mean()), 2),
            "Gap_Best_Max(%)": round(float(sub["gap_best"].max()), 2),
            "Gap_Avg_Med(%)": round(float(sub["gap_avg"].mean()), 2),
            "Atingiu_BKS": int(sub["hit_bks"].sum()),
            "Atingiu_BKS(%)": round(float(sub["hit_bks"].mean() * 100.0), 1),
            "Superou_BKS": int(sub["beat_bks"].sum()),
        }
        if std_col:
            row["Std_Med"] = round(float(sub[std_col].mean()), 2)
        if iter_col:
            row["Iter_Med"] = round(float(sub[iter_col].mean()), 1)
        if time_col:
            row["Tempo_Med(s)"] = round(float(sub[time_col].mean()), 2)
        summary.append(row)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv("gap_summary.csv", sep=";", decimal=".", index=False)
    print(summary_df.to_string(index=False))

    print("\n--- Top 5 piores gaps ---")
    worst = df.nlargest(5, "gap_best")[["key", "subset", "f_lit", best_col, mean_col, "gap_best", "gap_avg"]]
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()

