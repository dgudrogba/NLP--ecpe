import argparse
import json
from pathlib import Path


REQUIRED_FILES = [
    Path("data/raw/감성대화말뭉치(최종데이터)_Training.json"),
    Path("data/raw/감성대화말뭉치(최종데이터)_Validation.json"),
    Path("data/processed/train_input.jsonl"),
    Path("data/processed/valid_input.jsonl"),
    Path("data/model/train_ecpe.jsonl"),
    Path("data/model/valid_ecpe.jsonl"),
    Path("data/exaone_sft/train_sft.jsonl"),
    Path("data/exaone_sft/valid_sft.jsonl"),
    Path("data/exaone_sft/train_gold.jsonl"),
    Path("data/exaone_sft/valid_gold.jsonl"),
]


def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 파싱 실패: {exc}") from exc
    return records


def check_required_files():
    missing = [path for path in REQUIRED_FILES if not path.exists()]
    if missing:
        print("[FAIL] 누락된 파일")
        for path in missing:
            print(f"  - {path}")
        return False

    print("[OK] 필수 데이터 파일이 모두 존재합니다.")
    return True


def check_gold_spans(path):
    records = read_jsonl(path)
    invalid = []

    for rec in records:
        text = rec.get("text", "")
        emotion_span = rec.get("emotion_span", "")
        cause_span = rec.get("cause_span", "")

        errors = []
        if emotion_span and emotion_span not in text:
            errors.append("emotion_span_not_in_text")
        if cause_span and cause_span not in text:
            errors.append("cause_span_not_in_text")

        if errors:
            invalid.append((rec.get("id", ""), errors))

    print(f"[INFO] {path}: {len(records)}개 레코드")

    if invalid:
        print(f"[FAIL] span 검증 실패: {len(invalid)}개")
        for rec_id, errors in invalid[:10]:
            print(f"  - {rec_id}: {', '.join(errors)}")
        return False

    print(f"[OK] {path}: 모든 span이 원문에 존재합니다.")
    return True


def show_counts():
    targets = [
        Path("data/processed/train_input.jsonl"),
        Path("data/processed/valid_input.jsonl"),
        Path("data/model/train_ecpe.jsonl"),
        Path("data/model/valid_ecpe.jsonl"),
        Path("data/exaone_sft/train_sft.jsonl"),
        Path("data/exaone_sft/valid_sft.jsonl"),
        Path("data/exaone_sft/train_gold.jsonl"),
        Path("data/exaone_sft/valid_gold.jsonl"),
    ]

    print()
    print("[INFO] JSONL 레코드 수")
    for path in targets:
        if path.exists():
            print(f"  - {path}: {len(read_jsonl(path))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="데이터 파일과 gold span을 검증합니다.")
    args = parser.parse_args()

    if not args.check:
        parser.print_help()
        return

    ok = check_required_files()
    if ok:
        ok = check_gold_spans(Path("data/exaone_sft/train_gold.jsonl")) and ok
        ok = check_gold_spans(Path("data/exaone_sft/valid_gold.jsonl")) and ok
        show_counts()

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
