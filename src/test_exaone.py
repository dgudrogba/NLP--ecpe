import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "LGAI-EXAONE/EXAONE-4.0-32B"

def main():
    print("[INFO] tokenizer 로드 중...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    print("[INFO] model 로드 중...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print("[INFO] model 로드 완료")

    messages = [
        {
            "role": "system",
            "content": "너는 한국어 감정-원인 쌍 추출 전문가다. 반드시 JSON만 출력한다."
        },
        {
            "role": "user",
            "content": """다음 한국어 문장에서 감정 표현, 원인 표현, 감정 코드, 감정-원인 pair 여부를 추출하라.

규칙:
1. emotion_span과 cause_span은 반드시 입력 문장 안에 실제로 존재하는 연속 문자열이어야 한다.
2. 문장에 없는 표현을 새로 만들지 마라.
3. JSON 이외의 설명은 출력하지 마라.

출력 JSON 형식:
{
  "emotion_code": "감정 코드",
  "emotion_span": "원문에 있는 감정 표현",
  "cause_span": "원문에 있는 원인 표현",
  "pair_label": 1
}

입력 문장:
이번 프로젝트에서 발표를 하는데 내가 실수하는 바람에 우리 팀이 감점을 받았어. 너무 미안해."""
        }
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

    print()
    print("=" * 80)
    print("EXAONE 출력")
    print("=" * 80)
    print(answer)

if __name__ == "__main__":
    main()
