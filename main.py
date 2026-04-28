from dotenv import load_dotenv
load_dotenv()

import argparse
from src.evaluator import load_rubric, load_prompts, evaluate_prompts, save_report
from src.dashboard import generate_dashboard

def parse_args():
    parser = argparse.ArgumentParser(description="LLM Response Evaluator")
    parser.add_argument("--prompts", default="prompts/sample_prompts.json")
    parser.add_argument("--rubric", default="rubrics/default_rubric.json")
    parser.add_argument("--models", nargs="+", default=["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])
    parser.add_argument("--output", default="reports")
    return parser.parse_args()

def main():
    args = parse_args()
    print("LLM Response Evaluator")
    print(f"Models: {args.models}")

    rubric = load_rubric(args.rubric)
    prompts = load_prompts(args.prompts)
    print(f"Loaded {len(prompts)} prompts")

    df = evaluate_prompts(prompts, rubric, args.models, output_dir=args.output)

    print("\nScore Summary by Model:")
    print(df.groupby("model")[["total_score", "score_pct"]].mean().round(2).to_string())

    save_report(df, output_dir=args.output)
    generate_dashboard(df, output_dir=args.output)

if __name__ == "__main__":
    main()