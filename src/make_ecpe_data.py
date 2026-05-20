import argparse
import json
import os
import re
import time
from pathlib import Path

from google import genai
from tqdm import tqdm


MODEL_NAME = "gemini-2.5-flash-lite"


def read_jsonl(path):
    records = []
    if not path.exists():
        return records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def append_jsonl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def get_done_ids(path):
    done = set()

    for rec in read_jsonl(path):
        if "id" in rec:
            done.add(rec["id"])

    return done


def clean_json_text(text):
    text = text.strip()
    text = re.sub(r"^```json", "", text)
    text = re.sub(r"^```", "", text)
    text = re.sub(r"```$", "", text)
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and start < end:
        text = text[start:end + 1]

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


def make_prompt(record):
    text = record["text"]
    emotion_code = record.get("emotion_code", "")

    prompt = f"""
너는 한국어 감정-원인 span annotation 전문가다.

작업:
입력 문장에서 감정 표현 span과 원인 span을 추출한다.

반드시 지켜야 할 규칙:
1. emotion_span은 감정을 직접 드러내는 원문 속 연속 문자열이다.
2. cause_span은 그 감정이 생긴 이유에 해당하는 원문 속 연속 문자열이다.
3. emotion_span과 cause_span은 반드시 입력 문장 안에 실제로 존재해야 한다.
4. 문장에 없는 표현을 새로 만들거나 요약하지 마라.
5. 원인이 명확하지 않으면 cause_span은 빈 문자열로 둔다.
6. 감정 표현이 명확하지 않으면 emotion_span은 빈 문자열로 둔다.
7. 문장 전체를 span으로 잡지 말고 핵심 구간만 선택한다.
8. cause_span은 emotion_span보다 앞에 있는 경우가 많지만, 반드시 의미 기준으로 판단한다.
9. 출력은 반드시 JSON 하나만 작성한다.

입력 문장:
{text}

감정 코드:
{emotion_code}

출력 JSON 형식:
{{
  "emotion_span": "원문에 있는 감정 표현",
  "cause_span": "원문에 있는 원인 표현",
  "pair_label": 1,
  "confidence": 0.0,
  "reason": "짧은 판단 근거"
}}

좋은 예시:
입력 문장: "월급이 깎여서 너무 화가 나."
출력:
{{
  "emotion_span": "너무 화가 나",
  "cause_span": "월급이 깎여서",
  "pair_label": 1,
  "confidence": 0.95,
  "reason": "월급이 깎인 사건이 화남의 원인이다."
}}

나쁜 예시:
입력 문장: "월급이 깎여서 너무 화가 나."
잘못된 cause_span: "경제적으로 어려워져서"
이유: 원문에 없는 표현이기 때문이다.
"""
    return prompt.strip()


def validate_label(record, label):
    text = record["text"]

    emotion_span = str(label.get("emotion_span", "")).strip()
    cause_span = str(label.get("cause_span", "")).strip()
    pair_label = safe_int(label.get("pair_label", 0), 0)
    confidence = safe_float(label.get("confidence", 0.0), 0.0)
    reason = str(label.get("reason", "")).strip()

    emotion_start, emotion_end = find_offsets(text, emotion_span)
    cause_start, cause_end = find_offsets(text, cause_span)

    errors = []

    if emotion_span and emotion_start == -1:
        errors.append("emotion_span_not_in_text")

    if cause_span and cause_start == -1:
        errors.append("cause_span_not_in_text")

    if not emotion_span:
        errors.append("empty_emotion_span")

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

    out["label_source"] = "gemini"
    out["model_name"] = MODEL_NAME
    out["is_valid"] = len(errors) == 0
    out["validation_errors"] = errors

    return out


def call_gemini(client, prompt):
    while True:
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "response_mime_type": "application/json"
                }
            )

            return response.text

        except Exception as e:
            err = repr(e)

            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                print("\n[WARN] 무료 API 요청 제한에 걸렸습니다. 60초 기다린 뒤 다시 시도합니다.")
                time.sleep(60)
                continue

            raise e


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True, choices=["train", "valid"])
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--sleep", type=float, default=15.0)
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("[ERROR] GEMINI_API_KEY가 설정되지 않았습니다.")
        return

    input_path = Path(f"data/processed/{args.split}_input.jsonl")
    output_path = Path(f"data/model/{args.split}_ecpe.jsonl")
    failed_path = Path(f"data/model/{args.split}_ecpe_failed.jsonl")

    client = genai.Client(api_key=api_key)

    records = read_jsonl(input_path)

    if args.limit is not None:
        records = records[:args.limit]

    done_ids = get_done_ids(output_path)
    failed_ids = get_done_ids(failed_path)

    todo = [rec for rec in records if rec["id"] not in done_ids and rec["id"] not in failed_ids]

    print(f"[INFO] split: {args.split}")
    print(f"[INFO] input: {input_path}")
    print(f"[INFO] output: {output_path}")
    print(f"[INFO] 목표 개수: {len(records)}")
    print(f"[INFO] 이미 성공: {len(done_ids)}")
    print(f"[INFO] 이미 실패: {len(failed_ids)}")
    print(f"[INFO] 이번 처리: {len(todo)}")
    print(f"[INFO] sleep: {args.sleep}초")

    for record in tqdm(todo, desc=f"label-{args.split}"):
        try:
            prompt = make_prompt(record)
            raw_text = call_gemini(client, prompt)
            json_text = clean_json_text(raw_text)
            label = json.loads(json_text)

            out = validate_label(record, label)

            if out["is_valid"]:
                append_jsonl(output_path, out)
            else:
                append_jsonl(failed_path, out)

            time.sleep(args.sleep)

        except Exception as e:
            fail = dict(record)
            fail["error"] = repr(e)
            append_jsonl(failed_path, fail)

    print("[DONE] 완료")
    print(f"[DONE] 성공 파일: {output_path}")
    print(f"[DONE] 실패 파일: {failed_path}")


if __name__ == "__main__":
    main()