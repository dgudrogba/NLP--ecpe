# NLP프로젝트-ecpe

EXAONE 4.0 32B와 QLoRA instruction tuning을 활용한 한국어 감정-원인 쌍(Emotion-Cause Pair) 공동 추출 프로젝트입니다.

## 프로젝트 개요

이 프로젝트는 한국어 발화 문장에서 감정 표현, 원인 표현, 감정 코드, 감정-원인 pair 여부를 JSON 형식으로 추출하는 실험을 정리한 저장소입니다. AIHub 감성대화 말뭉치를 기반으로 입력 문장을 구성하고, Gemini를 이용한 pseudo annotation을 거쳐 EXAONE 평가 및 QLoRA fine-tuning을 수행했습니다.

최종 비교 대상은 다음 세 가지입니다.

| 모델 | Valid | JSON Parse | Code Acc | Emotion Exact | Cause Exact | Emotion Char-F1 | Cause Char-F1 | Pair Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EXAONE Zero-shot | 215 | 0.9953 | 0.0000 | 0.7070 | 0.5163 | 0.8728 | 0.8471 | 0.3628 |
| EXAONE Few-shot | 215 | 1.0000 | 0.0047 | 0.7442 | 0.6558 | 0.9035 | 0.8998 | 0.4930 |
| EXAONE QLoRA | 215 | 1.0000 | 0.1488 | 0.7581 | 0.6791 | 0.9076 | 0.9103 | 0.5209 |

QLoRA 모델은 Zero-shot 대비 pair exact match를 0.3628에서 0.5209로 개선했고, cause span exact match도 0.5163에서 0.6791로 상승했습니다.

## 태스크 정의

입력은 한국어 발화 문장 하나이며, 출력은 다음 필드를 포함한 JSON 객체입니다.

```json
{
  "emotion_code": "E31",
  "emotion_span": "감정을 직접 드러내는 원문 내 연속 문자열",
  "cause_span": "감정의 원인이 되는 원문 내 연속 문자열",
  "pair_label": 1
}
```

`emotion_span`과 `cause_span`은 반드시 원문에 실제로 존재하는 연속 부분 문자열이어야 합니다.

## 데이터 파이프라인

1. AIHub 감성대화 말뭉치에서 발화 텍스트와 감정 코드를 추출합니다.
2. `data/processed/train_input.jsonl`, `data/processed/valid_input.jsonl`을 생성합니다.
3. Gemini로 감정 span과 원인 span을 pseudo annotation합니다.
4. span이 원문에 존재하는지 검증하고 실패/오류 케이스를 분리합니다.
5. EXAONE SFT용 messages 형식과 평가용 gold JSONL을 생성합니다.
6. EXAONE zero-shot, few-shot, QLoRA 모델을 평가합니다.

## 저장소 구조

```text
.
├── README.md
├── requirements.txt
├── dataset.py
├── src/
│   ├── preprocess.py
│   ├── make_ecpe_data.py
│   ├── make_ecpe_data_batch.py
│   ├── make_exaone_sft_data.py
│   ├── evaluate_exaone_zeroshot.py
│   ├── evaluate_exaone_fewshot.py
│   ├── train_exaone_lora.py
│   └── evaluate_exaone_lora.py
├── data/
│   ├── raw/
│   ├── processed/
│   ├── model/
│   └── exaone_sft/
├── outputs/
│   ├── *_metrics.json
│   └── *_predictions.jsonl
└── figures/
    └── make_result_figures.py
```

## 실행 방법

가상환경을 만든 뒤 의존성을 설치합니다.

```bash
python -m venv exaone_env
source exaone_env/bin/activate
pip install -r requirements.txt
```

Windows PowerShell에서는 다음처럼 활성화합니다.

```powershell
.\exaone_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

데이터 파일 상태를 확인합니다.

```bash
python dataset.py --check
```

Gemini pseudo annotation을 다시 수행하려면 API key가 필요합니다.

```bash
export GEMINI_API_KEY="YOUR_KEY"
python src/make_ecpe_data_batch.py --split train --limit 1200 --batch_size 5 --sleep 90
python src/make_ecpe_data_batch.py --split valid --limit 400 --batch_size 5 --sleep 90
```

EXAONE SFT 데이터를 생성합니다.

```bash
python src/make_exaone_sft_data.py
```

EXAONE 평가와 QLoRA 학습/평가를 실행합니다.

```bash
python src/evaluate_exaone_zeroshot.py
python src/evaluate_exaone_fewshot.py
python src/train_exaone_lora.py
python src/evaluate_exaone_lora.py
```

결과 그래프를 생성합니다.

```bash
python figures/make_result_figures.py
```

## 결과 해석

Zero-shot은 별도 예시 없이도 span extraction에서 일정 수준의 성능을 보였지만, 감정 코드 정확도와 pair exact match는 낮았습니다. Few-shot은 예시를 프롬프트에 추가하면서 cause span exact match와 pair exact match가 개선되었습니다. QLoRA instruction tuning은 세 모델 중 가장 높은 pair exact match와 cause span 성능을 보였고, 특히 character-level F1이 0.91 수준까지 올라 exact match 기준보다 안정적인 span 유사도를 보였습니다.

Exact match는 span 경계가 조금만 달라도 실패로 계산되기 때문에 엄격한 지표입니다. 반면 character-level F1은 예측 span과 gold span의 부분 겹침을 반영하므로, 모델이 원인 구간을 대체로 잘 찾았는지 확인하는 보조 지표로 활용했습니다.

## 주의 사항

- `data/raw/`에는 AIHub 원본 데이터가 포함되어 있습니다.
- Gemini API key, Hugging Face token, `.env` 파일은 커밋하지 않습니다.
- JSONL 데이터와 대용량 모델 파일은 Git LFS로 추적하도록 설정했습니다.
- 최종 보고서와 발표 자료는 아직 포함하지 않았으며, 완성 후 `report/`, `presentation/` 디렉터리에 추가할 예정입니다.
