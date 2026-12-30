import os
import sys
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_PATH = "data/reference/reference.csv"
CURRENT_PATH = "data/production_logs.csv"
REPORT_PATH = "reports/drift_report.html"
THRESHOLD = 0.05  # p-value threshold for drift

def check_drift():
    if not os.path.exists(CURRENT_PATH):
        print("No production logs found yet. Skipping drift check.")
        return

    reference_data = pd.read_csv(REFERENCE_PATH)
    current_data = pd.read_csv(CURRENT_PATH)

    results = []
    drifted_count = 0

    for col in reference_data.columns:
        if col in current_data.columns:
            stat, p_value = ks_2samp(reference_data[col].dropna(), current_data[col].dropna())
            is_drifted = p_value < THRESHOLD
            if is_drifted:
                drifted_count += 1
            results.append({
                "Feature": col,
                "Reference Mean": round(reference_data[col].mean(), 2),
                "Current Mean": round(current_data[col].mean(), 2),
                "KS Statistic": round(stat, 4),
                "P-Value": round(p_value, 4),
                "Drift Detected": "YES" if is_drifted else "NO"
            })

    report_df = pd.DataFrame(results)
    drift_share = drifted_count / len(results) if results else 0.0
    dataset_drift = drift_share >= 0.3

    os.makedirs("reports", exist_ok=True)
    html = f"""
    <html>
    <head>
        <title>Data Drift Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f8f9fa; }}
            h1 {{ color: #222; }}
            .status {{ padding: 12px 18px; border-radius: 6px; display: inline-block; color: white;
                       background: {'#d9534f' if dataset_drift else '#28a745'}; font-weight: bold; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 20px; background: white; }}
            th, td {{ border: 1px solid #ddd; padding: 10px; text-align: center; }}
            th {{ background: #343a40; color: white; }}
        </style>
    </head>
    <body>
        <h1>MLOps Data Drift Report (KS Test)</h1>
        <p class="status">Dataset Drift: {'DETECTED' if dataset_drift else 'NONE'} ({drift_share:.0%} of features drifted)</p>
        {report_df.to_html(index=False)}
    </body>
    </html>
    """
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Drift report saved to {REPORT_PATH}")
    print(f"Drift detected: {dataset_drift} | Share of drifted features: {drift_share:.2%}")

    if dataset_drift:
        print("ALERT: Data drift exceeds threshold! Triggering retraining flag.")
        sys.exit(1)

if __name__ == "__main__":
    check_drift()