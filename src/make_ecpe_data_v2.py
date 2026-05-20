import argparse
import json
import os
import re
import time
from pathlib import Path

from google import genai
from tqdm import tqdm


TRANSIENT_ERROR_KEYWORDS = [
    "429",
    "503",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "high demand",
    "quota",
    "rate limit",
]


def read_jsonl(path):
    records = []

    if not path.exists():
        return records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                records.append(json.loads(line))
            except Exception:
                continue

    return records


def append_jsonl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def get_success_ids(path):
    return {rec["id"] for rec in read_jsonl(path) if "id" in rec}


def is_transient_error_record(rec):
    error_text = str(rec.get("error", ""))

    for keyword in TRANSIENT_ERROR_KEYWORDS:
        if keyword.lower() in error_text.lower():
            return True

    return False


def get_invalid_ids(path):
    """
    span 검증 실패처럼 진짜로 제외할 샘플만 완료 처리한다.
    429, 503 같은 API 오류 샘플은 다음 실행에서 다시 시도할 수 있게 제외하지 않는다.
    """
    invalid_ids = set()

    for rec in read_jsonl(path):
        if "id" not in rec:
            continue

        if is_transient_error_record(rec):
            continue

        invalid_ids.add(rec["id"])

    return invalid_ids


def clean_json_text(text):
    text = text.strip()

    text = re.sub(r"^```json", "", text)
    text = re.sub(r"^```", "", text)
    text = re.sub(r"```$", "", text)
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and start < end:
        return text[start:end + 1]

    return text


def safe_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return default


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def find_offsets(text, span):
    if not span:
        return -1, -1

    start = text.find(span)

    if start == -1:
        return -1, -1

    end = start + len(span)
    return start, end


def make_prompt(batch):
    items = []

    for rec in batch:
        items.append({
            "id": rec["id"],
            "text": rec["text"],
            "emotion_code": rec.get("emotion_code", "")
        })

    input_json = json.dumps(items, ensure_ascii=False, indent=2)

    prompt = f"""
너는 한국어 감정-원인 span annotation 전문가다.

작업:
아래 JSON 배열의 각 문장에 대해 emotion_span과 cause_span을 추출하라.

중요 규칙:
1. emotion_span은 감정을 직접 드러내는 원문 속 연속 문자열이다.
2. cause_span은 감정이 생긴 이유에 해당하는 원문 속 연속 문자열이다.
3. emotion_span과 cause_span은 반드시 text 안에 실제로 존재해야 한다.
4. 문장에 없는 표현을 새로 만들거나 요약하지 마라.
5. 원인이 명확하지 않으면 cause_span은 빈 문자열로 둔다.
6. 감정 표현이 명확하지 않으면 emotion_span은 빈 문자열로 둔다.
7. 문장 전체를 span으로 잡지 말고 핵심 구간만 선택한다.
8. 반드시 입력 id를 그대로 유지한다.
9. 출력은 반드시 JSON 객체 하나만 작성한다.

입력:
{input_json}

출력 형식:
{{
  "items": [
    {{
      "id": "입력 id",
      "emotion_span": "원문에 있는 감정 표현",
      "cause_span": "원문에 있는 원인 표현",
      "pair_label": 1,
      "confidence": 0.95,
      "reason": "짧은 판단 근거"
    }}
  ]
}}
"""
    return prompt.strip()


def validate_result(record, label, model_name):
    text = record["text"]

    emotion_span = str(label.get("emotion_span", "")).strip()
    cause_span = str(label.get("cause_span", "")).strip()
    pair_label = safe_int(label.get("pair_label", 0), 0)
    confidence = safe_float(label.get("confidence", 0.0), 0.0)
    reason = str(label.get("reason", "")).strip()

    emotion_start, emotion_end = find_offsets(text, emotion_span)
    cause_start, cause_end = find_offsets(text, cause_span)

    errors = []

    if not emotion_span:
        errors.append("empty_emotion_span")

    if emotion_span and emotion_start == -1:
        errors.append("emotion_span_not_in_text")

    if cause_span and cause_start == -1:
        errors.append("cause_span_not_in_text")

    if pair_label == 1 and not cause_span:
        errors.append("pair_label_1_but_empty_cause_span")

    if pair_label == 0 and cause_span:
        errors.append("pair_label_0_but_has_cause_span")

    if len(emotion_span) > max(40, len(text) * 0.7):
        errors.append("emotion_span_too_long")

    if len(cause_span) > max(90, len(text) * 0.85):
        errors.append("cause_span_too_long")

    out = dict(record)
    out["emotion_span"] = emotion_span
    out["cause_span"] = cause_span
    out["pair_label"] = pair_label
    out["confidence"] = confidence
    out["reason"] = reason

    out["emotion_start"] = emotion_start
    out["emotion_end"] = emotion_end
    out["cause_start"] = cause_start
    out["cause_end"] = cause_end

    out["label_source"] = "gemini_batch"
    out["model_name"] = model_name
    out["is_valid"] = len(errors) == 0
    out["validation_errors"] = errors

    return out


def call_gemini(client, model_name, prompt, max_retry=6):
    for retry in range(max_retry):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "response_mime_type": "application/json"
                }
            )
            return response.text

        except Exception as e:
            error_text = repr(e)

            is_transient = any(
                keyword.lower() in error_text.lower()
                for keyword in TRANSIENT_ERROR_KEYWORDS
            )

            if is_transient:
                wait = 60 * (retry + 1)
                print(f"\n[WARN] API 제한 또는 혼잡 발생. {wait}초 대기 후 재시도합니다.")
                time.sleep(wait)
                continue

            raise e

    raise RuntimeError("API 재시도 횟수 초과")


def chunks(records, batch_size):
    for i in range(0, len(records), batch_size):
        yield records[i:i + batch_size]


def count_lines(path):
    if not path.exists():
        return 0

    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True, choices=["train", "valid"])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=25.0)
    parser.add_argument("--model", type=str, default="gemini-2.5-flash-lite")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("[ERROR] GEMINI_API_KEY가 설정되지 않았습니다.")
        return

    input_path = Path(f"data/processed/{args.split}_input.jsonl")
    output_path = Path(f"data/model/{args.split}_ecpe.jsonl")
    failed_path = Path(f"data/model/{args.split}_ecpe_failed.jsonl")
    api_error_path = Path(f"data/model/{args.split}_ecpe_api_error.jsonl")

    records = read_jsonl(input_path)

    if args.limit is not None:
        records = records[:args.limit]

    success_ids = get_success_ids(output_path)
    invalid_ids = get_invalid_ids(failed_path)

    todo = [
        rec for rec in records
        if rec["id"] not in success_ids and rec["id"] not in invalid_ids
    ]

    client = genai.Client(api_key=api_key)

    print("=" * 60)
    print(f"[INFO] split: {args.split}")
    print(f"[INFO] model: {args.model}")
    print(f"[INFO] input: {input_path}")
    print(f"[INFO] output: {output_path}")
    print(f"[INFO] failed: {failed_path}")
    print(f"[INFO] target limit: {args.limit}")
    print(f"[INFO] already success: {len(success_ids)}")
    print(f"[INFO] already invalid: {len(invalid_ids)}")
    print(f"[INFO] remaining todo: {len(todo)}")
    print(f"[INFO] batch_size: {args.batch_size}")
    print(f"[INFO] sleep: {args.sleep} sec")
    print("=" * 60)

    batch_list = list(chunks(todo, args.batch_size))

    for batch_idx, batch in enumerate(tqdm(batch_list, desc=f"label-{args.split}"), start=1):
        try:
            prompt = make_prompt(batch)
            raw_text = call_gemini(client, args.model, prompt)
            json_text = clean_json_text(raw_text)
            parsed = json.loads(json_text)

            result_items = parsed.get("items", [])
            result_map = {
                str(item.get("id", "")): item
                for item in result_items
            }

            for rec in batch:
                label = result_map.get(rec["id"])

                if label is None:
                    api_fail = dict(rec)
                    api_fail["error"] = "missing_result_from_batch"
                    api_fail["batch_idx"] = batch_idx
                    append_jsonl(api_error_path, api_fail)
                    continue

                out = validate_result(rec, label, args.model)

                if out["is_valid"]:
                    append_jsonl(output_path, out)
                else:
                    append_jsonl(failed_path, out)

            print(
                f"\n[STATUS] success={count_lines(output_path)}, "
                f"failed={count_lines(failed_path)}, "
                f"api_error={count_lines(api_error_path)}"
            )

            time.sleep(args.sleep)

        except Exception as e:
            error_text = repr(e)

            print(f"\n[ERROR] batch 실패: {error_text}")

            for rec in batch:
                api_fail = dict(rec)
                api_fail["error"] = error_text
                api_fail["batch_idx"] = batch_idx
                append_jsonl(api_error_path, api_fail)

            time.sleep(60)

    print("=" * 60)
    print("[DONE] 완료")
    print(f"[DONE] 성공 파일: {output_path}")
    print(f"[DONE] 실패 파일: {failed_path}")
    print(f"[DONE] API 오류 로그: {api_error_path}")
    print(f"[DONE] 성공 개수: {count_lines(output_path)}")
    print(f"[DONE] 실패 개수: {count_lines(failed_path)}")
    print(f"[DONE] API 오류 개수: {count_lines(api_error_path)}")
    print("=" * 60)


if __name__ == "__main__":
    main()