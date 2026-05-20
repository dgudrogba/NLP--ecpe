import json
from pathlib import Path


TRAIN_INPUT = Path("data/model/train_ecpe.jsonl")
VALID_INPUT = Path("data/model/valid_ecpe.jsonl")

OUT_DIR = Path("data/exaone_sft")

TRAIN_SFT_OUTPUT = OUT_DIR / "train_sft.jsonl"
VALID_SFT_OUTPUT = OUT_DIR / "valid_sft.jsonl"

TRAIN_GOLD_OUTPUT = OUT_DIR / "train_gold.jsonl"
VALID_GOLD_OUTPUT = OUT_DIR / "valid_gold.jsonl"


SYSTEM_PROMPT = """너는 한국어 감정-원인 쌍 추출 전문가다.
입력 문장에서 감정 표현, 원인 표현, 감정 코드, pair 여부를 추출한다.
반드시 JSON 형식만 출력한다."""


def read_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def is_usable_record(rec):
    text = rec.get("text", "")
    emotion_span = rec.get("emotion_span", "")
    cause_span = rec.get("cause_span", "")

    if rec.get("is_valid") is not True:
        return False

    if not text:
        return False

    if not emotion_span:
        return False

    if not cause_span:
        return False

    if emotion_span not in text:
        return False

    if cause_span not in text:
        return False

    return True


def make_user_prompt(text):
    prompt = f"""다음 한국어 문장에서 감정 표현, 원인 표현, 감정 코드, 감정-원인 pair 여부를 추출하라.

규칙:
1. emotion_span은 감정을 직접 드러내는 원문 속 연속 문자열이어야 한다.
2. cause_span은 감정이 발생한 이유에 해당하는 원문 속 연속 문자열이어야 한다.
3. emotion_span과 cause_span은 반드시 입력 문장 안에 실제로 존재해야 한다.
4. 문장에 없는 표현을 새로 만들거나 요약하지 마라.
5. 출력은 반드시 JSON 하나만 작성하라.
6. JSON 이외의 설명 문장은 출력하지 마라.

출력 JSON 형식:
{{
  "emotion_code": "감정 코드",
  "emotion_span": "원문에 있는 감정 표현",
  "cause_span": "원문에 있는 원인 표현",
  "pair_label": 1
}}

입력 문장:
{text}"""
    return prompt


def make_answer_json(rec):
    answer = {
        "emotion_code": rec.get("emotion_code", ""),
        "emotion_span": rec.get("emotion_span", ""),
        "cause_span": rec.get("cause_span", ""),
        "pair_label": int(rec.get("pair_label", 1)),
    }

    return json.dumps(answer, ensure_ascii=False)


def convert_to_sft(records):
    sft_records = []
    gold_records = []

    for rec in records:
        if not is_usable_record(rec):
            continue

        text = rec["text"]

        sft_rec = {
            "id": rec.get("id", ""),
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": make_user_prompt(text)
                },
                {
                    "role": "assistant",
                    "content": make_answer_json(rec)
                }
            ]
        }

        gold_rec = {
            "id": rec.get("id", ""),
            "text": text,
            "emotion_code": rec.get("emotion_code", ""),
            "emotion_span": rec.get("emotion_span", ""),
            "cause_span": rec.get("cause_span", ""),
            "pair_label": int(rec.get("pair_label", 1)),
            "emotion_start": rec.get("emotion_start", -1),
            "emotion_end": rec.get("emotion_end", -1),
            "cause_start": rec.get("cause_start", -1),
            "cause_end": rec.get("cause_end", -1),
        }

        sft_records.append(sft_rec)
        gold_records.append(gold_rec)

    return sft_records, gold_records


def show_sample(records, title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    if not records:
        print("샘플 없음")
        return

    sample = records[0]
    print(json.dumps(sample, ensure_ascii=False, indent=2))


def main():
    train_records = read_jsonl(TRAIN_INPUT)
    valid_records = read_jsonl(VALID_INPUT)

    train_sft, train_gold = convert_to_sft(train_records)
    valid_sft, valid_gold = convert_to_sft(valid_records)

    write_jsonl(TRAIN_SFT_OUTPUT, train_sft)
    write_jsonl(VALID_SFT_OUTPUT, valid_sft)
    write_jsonl(TRAIN_GOLD_OUTPUT, train_gold)
    write_jsonl(VALID_GOLD_OUTPUT, valid_gold)

    print("[DONE] EXAONE SFT 데이터 변환 완료")
    print(f"원본 train: {len(train_records)}개")
    print(f"사용 train: {len(train_sft)}개")
    print(f"저장 train SFT: {TRAIN_SFT_OUTPUT}")
    print(f"저장 train gold: {TRAIN_GOLD_OUTPUT}")

    print()
    print(f"원본 valid: {len(valid_records)}개")
    print(f"사용 valid: {len(valid_sft)}개")
    print(f"저장 valid SFT: {VALID_SFT_OUTPUT}")
    print(f"저장 valid gold: {VALID_GOLD_OUTPUT}")

    show_sample(train_sft, "EXAONE SFT train 샘플")
    show_sample(valid_gold, "평가용 valid gold 샘플")


if __name__ == "__main__":
    main()
