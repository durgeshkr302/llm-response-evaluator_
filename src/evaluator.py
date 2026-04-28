import os
import json
import time
from datetime import datetime
from openai import OpenAI
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL", "https://api.openai.com/v1")
)

def load_rubric(rubric_path: str) -> dict:
    with open(rubric_path, "r") as f:
        return json.load(f)

def load_prompts(prompts_path: str) -> list:
    with open(prompts_path, "r") as f:
        return json.load(f)

def generate_response(prompt: str, model: str = "llama-3.1-8b-instant") -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[ERROR] {e}")
        return ""

def score_response(prompt: str, response: str, rubric: dict) -> dict:
    criteria_text = "\n".join(
        f"- {k} (0-{v['max_score']}): {v['description']}"
        for k, v in rubric["criteria"].items()
    )
    user_prompt = f"""
Prompt: \"\"\"{prompt}\"\"\"
Response: \"\"\"{response}\"\"\"
Rubric:
{criteria_text}

Return ONLY JSON:
{{
  "scores": {{"relevance": 0, "coherence": 0, "factual_accuracy": 0, "conciseness": 0, "helpfulness": 0}},
  "rationale": {{"relevance": "reason", "coherence": "reason", "factual_accuracy": "reason", "conciseness": "reason", "helpfulness": "reason"}},
  "overall_notes": "summary"
}}
"""
    try:
        result = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are an LLM evaluator. Return only valid JSON, no extra text."},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        text = result.choices[0].message.content.strip()
        # JSON extract karo agar extra text ho
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception as e:
        print(f"[ERROR] Scoring failed: {e}")
        return {"scores": {}, "rationale": {}, "overall_notes": "Failed"}

def compute_total_score(scores: dict, rubric: dict):
    max_total = sum(v["max_score"] for v in rubric["criteria"].values())
    raw_total = sum(scores.get(k, 0) for k in rubric["criteria"])
    percentage = round((raw_total / max_total) * 100, 2) if max_total else 0
    return raw_total, percentage

def evaluate_prompts(prompts, rubric, models, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    records = []
    for prompt_item in prompts:
        prompt_id = prompt_item["id"]
        prompt_text = prompt_item["prompt"]
        category = prompt_item.get("category", "general")
        print(f"\n{'='*50}")
        print(f"Prompt [{prompt_id}]: {prompt_text[:60]}...")
        for model in models:
            print(f"  → Model: {model}")
            response = generate_response(prompt_text, model=model)
            time.sleep(0.5)
            evaluation = score_response(prompt_text, response, rubric)
            scores = evaluation.get("scores", {})
            rationale = evaluation.get("rationale", {})
            notes = evaluation.get("overall_notes", "")
            raw_total, pct = compute_total_score(scores, rubric)
            record = {
                "prompt_id": prompt_id,
                "category": category,
                "model": model,
                "prompt": prompt_text,
                "response": response,
                "total_score": raw_total,
                "score_pct": pct,
                "overall_notes": notes,
            }
            for criterion in rubric["criteria"]:
                record[f"score_{criterion}"] = scores.get(criterion, 0)
                record[f"rationale_{criterion}"] = rationale.get(criterion, "")
            records.append(record)
    return pd.DataFrame(records)

def save_report(df, output_dir="reports"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"eval_results_{timestamp}.csv")
    json_path = os.path.join(output_dir, f"annotation_report_{timestamp}.json")
    df.to_csv(csv_path, index=False)
    report = {
        "generated_at": timestamp,
        "total_evaluations": len(df),
        "models_evaluated": df["model"].unique().tolist(),
        "summary_by_model": (
            df.groupby("model")["score_pct"]
            .agg(["mean", "min", "max", "count"])
            .round(2)
            .rename(columns={"mean": "avg_pct", "min": "min_pct", "max": "max_pct", "count": "num_prompts"})
            .to_dict(orient="index")
        ),
        "annotations": df.to_dict(orient="records"),
    }
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ CSV saved: {csv_path}")
    print(f"✅ JSON saved: {json_path}")