- download vivos-dataset

- create train_manifest.json
```bash
python3 create_manifest.py
```

- tạo tokenizer (SentencePiece hoặc WordPiece) từ text.
```bash
python process_asr_text_tokenizer.py \
  --manifest=train_manifest.json \
  --data_root=tokenizer \
  --vocab_size=1024 \
  --tokenizer=spe \
  --spe_type=bpe
```

fineturn 
```bash
python3 speech_to_text_finetune.py 
```
