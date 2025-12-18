import os
import csv
import json
import soundfile as sf
from tqdm import tqdm

DATA_ROOT = "/media/trandat/DataVoice/datasetbud"

SPLITS = {
    "validation": {
        "csv": "validation.csv",
        "out": "val_manifest.json"
    }
}


def get_duration(audio_path):
    audio, sr = sf.read(audio_path)
    return len(audio) / sr


def build_manifest(split_name, csv_path, out_path):
    print(f"\n▶ Processing {split_name}")

    samples = 0

    with open(csv_path, "r", encoding="utf-8") as f_csv, \
         open(out_path, "w", encoding="utf-8") as f_out:

        reader = csv.DictReader(f_csv)

        # breakpoint()

        # Tự động tìm cột path
        if "file_name" in reader.fieldnames:
            audio_key = "file_name"
        elif "path" in reader.fieldnames:
            audio_key = "path"
        else:
            raise ValueError(f"CSV {csv_path} thiếu cột audio path")

        text_key = "transcription"

        for row in tqdm(reader):
            rel_audio = row[audio_key]
            rel_audio = rel_audio.replace(".wav", ".flac")  # xử lý đường dẫn trên Windows
            text = row[text_key].strip()

            if not text:
                continue

            audio_path = os.path.join(DATA_ROOT, rel_audio)

            if not os.path.exists(audio_path):
                print(f"WARNING: missing audio {audio_path}")
                continue

            try:
                duration = get_duration(audio_path)
            except Exception as e:
                print(f"ERROR reading {audio_path}: {e}")
                continue

            item = {
                "audio_filepath": rel_audio,
                "duration": duration,
                "text": text
            }

            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            samples += 1

    print(f"✔ Saved {samples} samples → {out_path}")


if __name__ == "__main__":
    for split, cfg in SPLITS.items():
        csv_path = os.path.join(DATA_ROOT, cfg["csv"])
        out_path = os.path.join(DATA_ROOT, cfg["out"])

        build_manifest(split, csv_path, out_path)
