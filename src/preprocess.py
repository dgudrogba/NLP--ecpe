import json
import re
import zipfile
from pathlib import Path


RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")


def clean_text(value):
    if value is None:
        return ""
    value = str(value).strip()
    value = re.sub(r"\s+", " ", value)
    return value


def find_file(split):
    if split == "train":
        keywords = ["Training", "training", "Train", "train"]
    else:
        keywords = ["Validation", "validation", "Valid", "valid"]

    candidates = []

    for file in RAW_DIR.iterdir():
        if file.suffix.lower() not in [".json", ".zip"]:
            continue

        if any(keyword in file.name for keyword in keywords):
            candidates.append(file)

    if not candidates:
        raise FileNotFoundError(f"{split} 파일을 찾지 못했습니다. data/raw 폴더를 확인하세요.")

    json_files = [f for f in candidates if f.suffix.lower() == ".json"]
    if json_files:
        return json_files[0]

    return candidates[0]


def load_json(path):
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            json_files = [name for name in zf.namelist() if name.endswith(".json")]

            if not json_files:
                raise FileNotFoundError(f"zip 안에 json 파일이 없습니다: {path}")

            json_name = json_files[0]
            with zf.open(json_name) as f:
                return json.loads(f.read().decode("utf-8-sig"))

    raise ValueError(f"지원하지 않는 파일 형식입니다: {path}")


def convert_split(split):
    file_path = find_file(split)
    print(f"[INFO] {split} 파일 읽는 중: {file_path}")

    data = load_json(file_path)
    print(f"[INFO] 원본 데이터 개수: {len(data)}")

    records = []

    for i, item in enumerate(data):
        profile = item.get("profile", {})
        emotion = profile.get("emotion", {})

        talk = item.get("talk", {})
        talk_id = talk.get("id", {})
        content = talk.get("content", {})

        text = clean_text(content.get("HS01", ""))

        if not text:
            continue

        record = {
            "id": talk_id.get("talk-id", f"{split}_{len(records):06d}"),
            "profile_id": talk_id.get("profile-id", ""),
            "text": text,
            "emotion_code": emotion.get("type", ""),
            "emotion_id": emotion.get("emotion-id", ""),
            "situation_code": emotion.get("situation", []),
            "source_index": i
        }

        records.append(record)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{split}_input.jsonl"

    with open(out_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[DONE] {split} 저장 완료: {out_path}")
    print(f"[DONE] 저장 개수: {len(records)}")


def main():
    convert_split("train")
    convert_split("valid")


if __name__ == "__main__":
    main()