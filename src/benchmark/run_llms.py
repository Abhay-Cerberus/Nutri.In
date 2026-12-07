"""Batch multimodal LLM benchmark runner (GPT-4o and Gemini, temp=0, JSONL resume)."""

import argparse
import base64
import csv
import json
import mimetypes
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from src.benchmark.metrics import breakdown_by_portion_size, compute_benchmark_metrics
from src.benchmark.parsers import get_prompt, parse_llm_nutrition_response
from src.nutrition.nutrition import compute_nutrition, load_ifct, load_recipes


def _encode_image_base64(image_path: str) -> Tuple[str, str]:
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return mime, b64


def _call_openai_vision(image_path: str, prompt: str, model_name: str) -> Dict[str, Any]:
    from openai import OpenAI

    client = OpenAI()
    mime, b64 = _encode_image_base64(image_path)
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    )
    usage = getattr(resp, "usage", None)
    return {
        "raw_text": resp.choices[0].message.content or "",
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }


def _call_gemini_vision(image_path: str, prompt: str, model_name: str) -> Dict[str, Any]:
    from google import genai
    from google.genai import types
    from PIL import Image

    client = genai.Client()
    with Image.open(image_path) as img:
        resp = client.models.generate_content(
            model=model_name,
            contents=[prompt, img],
            config=types.GenerateContentConfig(temperature=0.0),
        )
    usage = getattr(resp, "usage_metadata", None)
    return {
        "raw_text": getattr(resp, "text", "") or "",
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "completion_tokens": getattr(usage, "candidates_token_count", None),
    }


def call_with_retries(
    provider: str,
    image_path: str,
    prompt: str,
    model_name: str,
    max_retries: int = 3,
    base_delay_sec: float = 2.0,
) -> Dict[str, Any]:
    """Invoke a multimodal LLM API with exponential-backoff retry handling."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            if provider == "openai":
                return _call_openai_vision(image_path, prompt, model_name)
            if provider == "gemini":
                return _call_gemini_vision(image_path, prompt, model_name)
            raise ValueError(f"Unsupported provider: {provider}")
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(base_delay_sec * (2 ** attempt))
    return {"raw_text": "", "api_error": str(last_err), "prompt_tokens": None, "completion_tokens": None}


def _load_existing_ids(jsonl_path: str) -> set:
    done = set()
    if not os.path.isfile(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                done.add(rec["image_id"])
    return done


def run_benchmark(
    test_csv: str,
    images_dir: str,
    provider: str,
    model_name: str,
    prompt_variant: str,
    out_jsonl: str,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run batch evaluation over test_csv, saving raw responses to out_jsonl and reporting metrics."""
    prompt = get_prompt(prompt_variant)
    recipes = load_recipes()
    ifct = load_ifct()

    with open(test_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith("#")))
    if limit is not None:
        rows = rows[:limit]

    done_ids = _load_existing_ids(out_jsonl)
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)

    with open(out_jsonl, "a", encoding="utf-8") as out_f:
        for row in rows:
            image_id = row["image_id"]
            if image_id in done_ids:
                continue
            image_path = os.path.join(images_dir, row["filename"])
            true_grams = float(row["true_cooked_grams"])
            truth = compute_nutrition(row["dish_id"], true_grams, recipes=recipes, ifct=ifct)

            t0 = time.perf_counter()
            api_res = call_with_retries(provider, image_path, prompt, model_name)
            latency_sec = round(time.perf_counter() - t0, 3)

            parsed = parse_llm_nutrition_response(api_res.get("raw_text", ""))
            record = {
                "image_id": image_id,
                "filename": row["filename"],
                "dish_id": row["dish_id"],
                "portion_size": row.get("portion_size", ""),
                "provider": provider,
                "model_name": model_name,
                "prompt_variant": prompt_variant,
                "latency_sec": latency_sec,
                "true_grams": true_grams,
                "true_kcal": truth["kcal"],
                "true_protein_g": truth["protein_g"],
                "true_carbs_g": truth["carbs_g"],
                "true_fat_g": truth["fat_g"],
                "pred_grams": parsed.get("estimated_portion_grams"),
                "pred_kcal": parsed.get("calories_kcal"),
                "pred_protein_g": parsed.get("protein_g"),
                "pred_carbs_g": parsed.get("carbohydrates_g"),
                "pred_fat_g": parsed.get("fat_g"),
                "parsed": parsed,
                "api_error": api_res.get("api_error"),
                "prompt_tokens": api_res.get("prompt_tokens"),
                "completion_tokens": api_res.get("completion_tokens"),
                "raw_text": api_res.get("raw_text", ""),
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()

    all_records: List[Dict[str, Any]] = []
    with open(out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_records.append(json.loads(line))

    return {
        "overall": compute_benchmark_metrics(all_records),
        "by_portion_size": breakdown_by_portion_size(all_records),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5 LLM benchmark on frozen test images.")
    parser.add_argument("--test-csv", default=os.path.join("data", "splits", "weighed_test.csv"))
    parser.add_argument("--images-dir", default=os.path.join("data", "raw", "weighed_photos"))
    parser.add_argument("--provider", choices=["openai", "gemini"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-variant", choices=["A", "B"], default="A")
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    summary = run_benchmark(
        test_csv=args.test_csv,
        images_dir=args.images_dir,
        provider=args.provider,
        model_name=args.model,
        prompt_variant=args.prompt_variant,
        out_jsonl=args.out_jsonl,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

