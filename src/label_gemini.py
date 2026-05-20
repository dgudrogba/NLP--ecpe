import json
import os
import time
import re
from pathlib import Path

from google import genai
from tqdm import tqdm


INPUT_PATH = Path("data/processed/train_input.jsonl")
OUTPUT_PATH = Path("data/processed/train_gemini_labeled_30.jsonl")
FAILED_PATH = Path("data/processed/train_gemini_failed_30.jsonl")

MODEL_NAME = "gemini-2.5-flash"
LIMIT = 30
SLEEP_SEC = 1.5


def read_jsonl(path):
    records = []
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


def clean_json_text(text):
    text = text.strip()

    # Gemini가 혹시 ```json ... ``` 형태로 줄 경우 제거
    text = re.sub(r"^```json", "", text)
    text = re.sub(r"^```", "", text)
    text = re.sub(r"```$", "", text)
    text = text.strip()

    # 앞뒤에 설명이 붙은 경우 첫 번째 JSON 객체만 추출
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and start < end:
        text = text[start:end + 1]

    return text


def make_prompt(record):
    text = record["text"]
    emotion_code = record.get("emotion_code", "")

    prompt = f"""
너는 한국어 감정-원인 span annotation 전문가다.

목표:
입력 문장에서 감정 표현 span과 원인 span을 추출한다.

중요 규칙:
1. emotion_span은 감정을 직접 드러내는 원문 속 연속 문자열이다.
2. cause_span은 그 감정이 생긴 이유에 해당하는 원문 속 연속 문자열이다.
3. emotion_span과 cause_span은 반드시 입력 문장 안에 실제로 존재해야 한다.
4. 문장에 없는 표현을 새로 만들거나 요약하지 마라.
5. 원인이 명확하지 않으면 cause_span은 빈 문자열로 둔다.
6. 감정 표현이 명확하지 않으면 emotion_span은 빈 문자열로 둔다.
7. 문장 전체를 span으로 잡지 말고 핵심 구간만 짧게 선택한다.
8. 출력은 반드시 JSON 하나만 작성한다.

입력 문장:
{text}

감정 코드:
{emotion_code}

출력 형식:
{{
  "emotion_span": "원문에 있는 감정 표현",
  "cause_span": "원문에 있는 원인 표현",
  "pair_label": 1,
  "confidence": 0.0,
  "reason": "짧은 판단 근거"
}}

예시:
입력 문장: "월급이 깎여서 너무 화가 나."
출력:
{{
  "emotion_span": "너무 화가 나",
  "cause_span": "월급이 깎여서",
  "pair_label": 1,
  "confidence": 0.95,
  "reason": "월급이 깎인 사건이 화남의 원인이다."
}}
"""
    return prompt.strip()


def span_check(text, span):
    if span == "":
        return True
    return span in text


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("GEMINI_API_KEY가 설정되지 않았습니다.")
        return

    client = genai.Client(api_key=api_key)

    records = read_jsonl(INPUT_PATH)
    records = records[:LIMIT]

    print(f"[INFO] 입력 파일: {INPUT_PATH}")
    print(f"[INFO] 라벨링 개수: {len(records)}")
    print(f"[INFO] 사용 모델: {MODEL_NAME}")

    for record in tqdm(records, desc="Gemini labeling"):
        try:
            prompt = make_prompt(record)

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "response_mime_type": "application/json"
                }
            )

            raw_text = response.text
            json_text = clean_json_text(raw_text)
            label = json.loads(json_text)

            out = dict(record)
            out["emotion_span"] = label.get("emotion_span", "")
            out["cause_span"] = label.get("cause_span", "")
            out["pair_label"] = int(label.get("pair_label", 0))
            out["confidence"] = float(label.get("confidence", 0.0))
            out["reason"] = label.get("reason", "")
            out["label_source"] = "gemini"
            out["model_name"] = MODEL_NAME

            text = out["text"]
            out["emotion_span_in_text"] = span_check(text, out["emotion_span"])
            out["cause_span_in_text"] = span_check(text, out["cause_span"])

            if not out["emotion_span_in_text"] or not out["cause_span_in_text"]:
                out["error"] = "span_not_in_text"
                append_jsonl(FAILED_PATH, out)
            else:
                append_jsonl(OUTPUT_PATH, out)

            time.sleep(SLEEP_SEC)

        except Exception as e:
            fail = dict(record)
            fail["error"] = repr(e)
            append_jsonl(FAILED_PATH, fail)

    print("[DONE] 라벨링 완료")
    print(f"[DONE] 성공 파일: {OUTPUT_PATH}")
    print(f"[DONE] 실패 파일: {FAILED_PATH}")


if __name__ == "__main__":
    main()