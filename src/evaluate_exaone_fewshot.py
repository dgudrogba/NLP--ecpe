import json
import re
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "LGAI-EXAONE/EXAONE-4.0-32B"

TRAIN_PATH = Path("data/exaone_sft/train_sft.jsonl")
VALID_PATH = Path("data/exaone_sft/valid_gold.jsonl")

PRED_PATH = Path("outputs/exaone_fewshot_predictions.jsonl")
METRIC_PATH = Path("outputs/exaone_fewshot_metrics.json")


SYSTEM_PROMPT = "너는 한국어 감정-원인 쌍 추출 전문가다. 반드시 JSON만 출력한다."


def read_jsonl(path):
    records = []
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


def safe_json_parse(text):
    try:
        cleaned = clean_json_text(text)
        return json.loads(cleaned), True
    except Exception:
        return {}, False


def char_f1(pred, gold):
    pred = str(pred).strip()
    gold = str(gold).strip()

    if pred == "" and gold == "":
        return 1.0
    if pred == "" or gold == "":
        return 0.0

    pred_chars = list(pred)
    gold_chars = list(gold)

    used = [False] * len(gold_chars)
    overlap = 0

    for pc in pred_chars:
        for i, gc in enumerate(gold_chars):
            if not used[i] and pc == gc:
                used[i] = True
                overlap += 1
                break

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_chars)
    recall = overlap / len(gold_chars)

    return 2 * precision * recall / (precision + recall)


def exact_match(pred, gold):
    return int(str(pred).strip() == str(gold).strip())


def load_fewshot_examples(n=3):
    train_records = read_jsonl(TRAIN_PATH)
    examples = []

    for rec in train_records[:n]:
        messages = rec["messages"]
        user_text = messages[1]["content"]
        answer = messages[2]["content"]

        examples.append((user_text, answer))

    return examples


def make_prompt(text, examples):
    fewshot_text = ""

    for i, (ex_user, ex_answer) in enumerate(examples, 1):
        fewshot_text += f"\n[예시 {i} 입력]\n{ex_user}\n"
        fewshot_text += f"[예시 {i} 출력]\n{ex_answer}\n"

    prompt = f"""다음 한국어 문장에서 감정 표현, 원인 표현, 감정 코드, 감정-원인 pair 여부를 추출하라.

규칙:
1. emotion_span과 cause_span은 반드시 입력 문장 안에 실제로 존재하는 연속 문자열이어야 한다.
2. 문장에 없는 표현을 새로 만들거나 요약하지 마라.
3. 원인 표현은 감정이 발생한 이유에 해당하는 부분이다.
4. 출력은 반드시 JSON 하나만 작성하라.
5. JSON 이외의 설명은 출력하지 마라.
6. emotion_code는 예시처럼 E로 시작하는 코드 형식으로 출력하라.

아래는 정답 출력 예시다.
{fewshot_text}

[평가 입력]
입력 문장:
{text}

[평가 출력]
"""
    return prompt


def generate_one(tokenizer, model, text, examples):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": make_prompt(text, examples)}
    ]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    encoded = {k: v.to(model.device) for k, v in encoded.items() if torch.is_tensor(v)}

    with torch.no_grad():
        outputs = model.generate(
            **encoded,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_len = encoded["input_ids"].shape[-1]
    generated = outputs[0][input_len:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)

    return answer


def main():
    print("[INFO] few-shot 예시 로드")
    examples = load_fewshot_examples(n=3)

    print("[INFO] valid 데이터 로드")
    gold_records = read_jsonl(VALID_PATH)

    print("[INFO] tokenizer 로드")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    print("[INFO] model 로드")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()

    predictions = []

    for gold in tqdm(gold_records, desc="few-shot eval"):
        text = gold["text"]

        raw_output = generate_one(tokenizer, model, text, examples)
        pred_json, parse_ok = safe_json_parse(raw_output)

        pred = {
            "id": gold["id"],
            "text": text,
            "gold": {
                "emotion_code": gold.get("emotion_code", ""),
                "emotion_span": gold.get("emotion_span", ""),
                "cause_span": gold.get("cause_span", ""),
                "pair_label": gold.get("pair_label", 1),
            },
            "raw_output": raw_output,
            "parse_ok": parse_ok,
            "pred": {
                "emotion_code": pred_json.get("emotion_code", ""),
                "emotion_span": pred_json.get("emotion_span", ""),
                "cause_span": pred_json.get("cause_span", ""),
                "pair_label": pred_json.get("pair_label", ""),
            }
        }

        predictions.append(pred)

    write_jsonl(PRED_PATH, predictions)

    n = len(predictions)
    parse_success = sum(1 for x in predictions if x["parse_ok"])

    emo_exact = []
    cause_exact = []
    emo_f1 = []
    cause_f1 = []
    pair_exact = []
    code_acc = []

    for x in predictions:
        g = x["gold"]
        p = x["pred"]

        g_emo = g["emotion_span"]
        p_emo = p["emotion_span"]

        g_cause = g["cause_span"]
        p_cause = p["cause_span"]

        emo_exact.append(exact_match(p_emo, g_emo))
        cause_exact.append(exact_match(p_cause, g_cause))
        emo_f1.append(char_f1(p_emo, g_emo))
        cause_f1.append(char_f1(p_cause, g_cause))
        code_acc.append(exact_match(p["emotion_code"], g["emotion_code"]))

        pair_exact.append(
            int(
                exact_match(p_emo, g_emo) == 1
                and exact_match(p_cause, g_cause) == 1
                and str(p["pair_label"]) == str(g["pair_label"])
            )
        )

    metrics = {
        "num_samples": n,
        "json_parse_success_rate": parse_success / n if n else 0,
        "emotion_code_accuracy": sum(code_acc) / n if n else 0,
        "emotion_span_exact_match": sum(emo_exact) / n if n else 0,
        "cause_span_exact_match": sum(cause_exact) / n if n else 0,
        "emotion_span_char_f1": sum(emo_f1) / n if n else 0,
        "cause_span_char_f1": sum(cause_f1) / n if n else 0,
        "pair_exact_match": sum(pair_exact) / n if n else 0,
    }

    METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRIC_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 80)
    print("EXAONE Few-shot Metrics")
    print("=" * 80)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    print()
    print(f"[DONE] prediction 저장: {PRED_PATH}")
    print(f"[DONE] metric 저장: {METRIC_PATH}")


if __name__ == "__main__":
    main()
