create link download model tdt from ngc 
```python
import requests
headers = {
    "Authorization": f"Bearer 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"
}

url = "https://api.ngc.nvidia.com/v2/org/nim/team/nvidia/models/parakeet-tdt-0.6b-v2/ofl-rmir-25.10.3/files"
url = "https://api.ngc.nvidia.com/v2/org/nim/team/nvidia/models/parakeet-ctc-0.6b-es/str-rmir-25.08.5/files"
url = "https://api.ngc.nvidia.com/v2/org/nim/team/nvidia/models/parakeet-0-6b-ctc-riva/ofl-silero-sortformer-rmir-25.08.3/files"

resp = requests.get(url, headers=headers)
print(resp.json())
```

convert model tdt.nemo to tdt.riva
```bash
CUDA_VISIBLE_DEVICES="" nemo2riva --key tlt_encode --out parakeet-tdt-0.6b-v2.riva --format nemo parakeet-tdt-0.6b-v2.nemo
```

convert model tdt.riva to tdt.rmir
```bash
riva-build speech_recognition \
  /opt/nim/workspace/parakeet-tdt-0.6b-v2-ofl-rmir-25.10.3/asr-parakeet-tdt-0.6b-en-US-offline-nemo.rmir \
  /home/jovyan/datnt/nim/parakeet-tdt-0.6b-v2.riva \
   --profane_words_file=<txt_profane_words_file> \
   --offline \
   --name=parakeet-tdt-0.6b-v2-asr-offline \
   --return_separate_utterances=True \
   --featurizer.use_utterance_norm_params=False \
   --featurizer.precalc_norm_time_steps=0 \
   --featurizer.precalc_norm_params=False \
   --ms_per_timestep=80 \
   --language_code=en-US \
   --nn.fp16_needs_obey_precision_pass \
   --unified_acoustic_model \
   --chunk_size=8.0 \
   --left_padding_size=0 \
   --right_padding_size=0 \
   --featurizer.max_batch_size=256 \
   --featurizer.max_execution_batch_size=256 \
   --max_batch_size=128 \
   --nn.opt_batch_size=128 \
   --endpointing_type=niva \
   --endpointing.stop_history=0 \
   --decoder_type=nemo
```

test http request offline
```bash
curl -s http://0.0.0.0:9000/v1/audio/transcriptions -F language=en-US -F file="@/home/jovyan/datnt/nim/python-clients/data/examples/es-US_sample.wav"
```

test grpo reqest offline
```bash
python3 python-clients/scripts/asr/transcribe_file_offline.py --server 0.0.0.0:50051 --language-code en-US --input-file /home/jovyan/datnt/nim/python-clients/data/examples/en-US_sample.wav
```

check model
```bash
python3 python-clients/scripts/asr/transcribe_file_offline.py --server 0.0.0.0:50051 --list-models
```
