import os
import webbrowser
from datetime import datetime
import pandas as pd


def generate_dashboard(df, output_dir="reports"):
    models = df["model"].unique().tolist()
    criteria = ["relevance", "coherence", "factual_accuracy", "conciseness", "helpfulness"]
    criteria_max = {"relevance": 10, "coherence": 10, "factual_accuracy": 10, "conciseness": 5, "helpfulness": 5}

    # Model summary table rows
    summary = ""
    for m in models:
        mdf = df[df["model"] == m]
        summary += f"<tr><td>{m}</td><td>{round(mdf['total_score'].mean(),1)}</td><td>{round(mdf['score_pct'].mean(),1)}%</td></tr>"

    # Criteria table rows
    headers = "".join(f"<th>{m}</th>" for m in models)
    crit_rows = ""
    for c in criteria:
        col = f"score_{c}"
        if col not in df.columns:
            continue
        crit_rows += f"<tr><td>{c.replace('_',' ')} (max {criteria_max[c]})</td>"
        for m in models:
            crit_rows += f"<td>{round(df[df['model']==m][col].mean(),1)}</td>"
        crit_rows += "</tr>"

    # Prompt results rows
    results = ""
    for _, g in df.groupby("prompt_id"):
        for _, row in g.iterrows():
            results += f"<tr><td>{row['prompt_id']}</td><td>{row['category']}</td><td>{row['prompt']}</td><td>{row['model']}</td><td>{row['score_pct']}%</td><td>{str(row['response'])[:150]}...</td></tr>"

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>LLM Evaluator Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 30px; color: #222; }}
    h1 {{ font-size: 20px; }}
    h2 {{ font-size: 15px; margin-top: 28px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: left; font-size: 13px; }}
    th {{ background: #f5f5f5; }}
  </style>
</head>
<body>
  <h1>LLM Response Evaluator - Report</h1>
  <p style="color:#777; font-size:13px;">Generated: {datetime.now().strftime("%d %B %Y, %I:%M %p")} | Prompts: {len(df)//max(len(models),1)} | Models: {len(models)}</p>

  <h2>Model Summary</h2>
  <table>
    <tr><th>Model</th><th>Avg Score</th><th>Avg %</th></tr>
    {summary}
  </table>

  <h2>Score Breakdown by Criteria</h2>
  <table>
    <tr><th>Criteria</th>{headers}</tr>
    {crit_rows}
  </table>

  <h2>Prompt-wise Results</h2>
  <table>
    <tr><th>ID</th><th>Category</th><th>Prompt</th><th>Model</th><th>Score</th><th>Response</th></tr>
    {results}
  </table>
</body>
</html>"""

    path = os.path.join(output_dir, f"dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Dashboard saved: {path}")
    webbrowser.open(f"file:///{os.path.abspath(path)}")