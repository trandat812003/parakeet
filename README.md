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
python3 speech_to_text_rnnt_bpe.py \
  --config-path="/home/jovyan/datnt/nim" \
  --config-name="config_rnnt" \
  model.train_ds.manifest_filepath=train_manifest.json \
  model.validation_ds.manifest_filepath=val_manifest.json \
  model.tokenizer.dir=/home/jovyan/datnt/nim/tokenizer/tokenizer_spe_bpe_v1024/ \
  model.tokenizer.type=bpe \
  trainer.devices=-1 \
  trainer.accelerator="gpu" \
  trainer.strategy="ddp" \
  trainer.max_epochs=100 \
  model.optim.name="adamw" \
  model.optim.lr=0.0001 \
  model.optim.betas=[0.9,0.98] \
  model.optim.weight_decay=0.001 \
  model.optim.sched.warmup_steps=0
```
