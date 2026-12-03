
import json
import os
from pathlib import Path
from getpass import getpass
from datetime import datetime, timezone

from groq import Groq, RateLimitError
from time import sleep
import re


# 1. Project configuration

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "inputs"
PROMPT_DIR = BASE_DIR / "prompts"
OUTPUT_DIR = BASE_DIR / "outputs"

MODELS = {
    "gpt_oss_20b": "openai/gpt-oss-20b",
    "qwen_27b": "qwen/qwen3.8-27b",
}

STRATEGIES = {
    "zero_shot": "zero_shot.txt",
    "structured": "structured.txt",
}

TEMPERATURE = 0
MAX_COMPLETION_TOKENS = 4096
REASONING_EFFORT = "medium"

CONFLICT_TYPES = {
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
}

REQUIRED_FIELDS = {
    "conflicting_claim",
    "conflict_type",
    "explanation",
}


# 2. Load input data

def load_inputs():
    paper_pairs = []

    for file_path in sorted(INPUT_DIR.glob("*.json")):
        data = json.loads(
            file_path.read_text(encoding="utf-8-sig")
        )
        paper_pairs.append(data)

    return paper_pairs


# 3. Build the final prompt

def build_prompt(template_name, pair):
    template_path = PROMPT_DIR / template_name

    template = template_path.read_text(
        encoding="utf-8-sig"
    )

    return template.format(
        paper_a_title=pair["paper_a"]["title"],
        paper_a_abstract=pair["paper_a"]["abstract"],
        paper_b_title=pair["paper_b"]["title"],
        paper_b_abstract=pair["paper_b"]["abstract"],
    )


# 4. Call the LLM

def call_model(client, model_id, prompt):
    extra_settings: dict[str, str | bool] = {
        "reasoning_effort": REASONING_EFFORT
}

    if model_id.startswith("openai/"):
        extra_settings["include_reasoning"] = False
    else:
        extra_settings["reasoning_format"] = "hidden"

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        extra_body=extra_settings,
    )

    return response


# 5. Validate the model output

def validate_output(raw_output):
    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError:
        return None, ["Invalid JSON"]

    if not isinstance(result, dict):
        return result, ["Output is not a JSON object"]

    errors = []

    if set(result.keys()) != REQUIRED_FIELDS:
        errors.append("Incorrect JSON fields")

    for field in REQUIRED_FIELDS:
        value = result.get(field)

        if not isinstance(value, str) or not value.strip():
            errors.append(f"Invalid field: {field}")

    conflict_type = result.get("conflict_type")

    if (
        not isinstance(conflict_type, str)
        or conflict_type not in CONFLICT_TYPES
    ):
        errors.append("Invalid conflict type")

    return result, errors


# 6. Run all experiments

def main():
    paper_pairs = load_inputs()

    if len(paper_pairs) != 3:
        raise ValueError("Expected exactly three paper pairs.")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        api_key = getpass("Enter your Groq API key: ")

    client = Groq(api_key=api_key, max_retries=0)

    total = (
        len(MODELS)
        * len(STRATEGIES)
        * len(paper_pairs)
    )

    completed = 0

    print(f"\nTotal experiments: {total}\n")

    for model_name, model_id in MODELS.items():

        for strategy_name, template_name in STRATEGIES.items():

            output_folder = (
                OUTPUT_DIR / strategy_name / model_name
            )

            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            for pair in paper_pairs:

                pair_id = pair["pair_id"]

                output_path = (
                    output_folder / f"{pair_id}.json"
                )

                if output_path.exists():
                    completed += 1
                    print(f"Skipped existing: {output_path.name}")
                    continue

                print(
                    f"Running {completed + 1}/{total}: "
                    f"{model_name} | "
                    f"{strategy_name} | "
                    f"{pair_id}"
                )

                prompt = build_prompt(template_name, pair)

                for attempt in range(5):
                    try:
                        response = call_model(
                            client,
                            model_id,
                            prompt
                        )
                        break

                    except RateLimitError as error:
                        if attempt == 4:
                            raise

                        match = re.search(
                            r"try again in (\d+(?:\.\d+)?)s",
                            str(error)
                        )

                        delay = float(match.group(1)) + 2 if match else 65

                        print(f"Rate limit reached. Retrying in {delay:.1f}s")
                        sleep(delay)

                raw_output = (
                    response.choices[0].message.content or ""
                )

                result, errors = validate_output(raw_output)

                record = {
                    "pair_id": pair_id,
                    "model": model_id,
                    "response_model": response.model,
                    "strategy": strategy_name,
                    "temperature": TEMPERATURE,
                    "reasoning_effort": REASONING_EFFORT,
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "finish_reason": response.choices[0].finish_reason,
                    "usage": (
                        response.usage.model_dump()
                        if response.usage else None
                    ),
                    "raw_output": raw_output,
                    "valid_json_schema": not errors,
                    "validation_errors": errors,
                    "output": result,
                }

                output_path.write_text(
                    json.dumps(
                        record,
                        indent=4,
                        ensure_ascii=False
                    ),
                    encoding="utf-8"
                )

                completed += 1

                print(f"Saved: {output_path.name}")
                print(f"Schema valid: {not errors}\n")

    print(f"Completed: {completed}/{total}")


if __name__ == "__main__":
    main()
