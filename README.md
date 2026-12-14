---
title: Khmer Spark TTS
sdk: gradio
sdk_version: 5.49.1
python_version: '3.11'
app_file: app.py
---

# Khmer Spark-TTS deployment

This is inference-only, for the full fine-tuned LLM in the supplied notebook. It never substitutes the original pretrained LLM. The compatible BiCodec and wav2vec2 assets are downloaded from the notebook's base repository. Source is pinned to the same Spark-TTS commit as the training notebook. A first request loads the model; subsequent requests reuse it. CUDA is preferred, CPU is supported as a fallback but unbenchmarked and likely slower.

## 1. Export your model (in the training runtime)

Confirm that `outputs/khmer_sparktts/final` exists and has a full `config.json`, tokenizer files and model weights. Alternatively, if the trained model is still in memory, run:

```python
model.save_pretrained('khmer_sparktts_finetuned', safe_serialization=True)
tokenizer.save_pretrained('khmer_sparktts_finetuned')
```

Upload this folder to a **new** Hugging Face model repository (or preserve it on Drive). Do not upload only the notebook. Example:

```python
from huggingface_hub import HfApi, notebook_login
notebook_login()
repo_id = 'YOUR_USERNAME/khmer-sparktts-0.5b'
api = HfApi()
api.create_repo(repo_id, repo_type='model', private=True, exist_ok=True)
api.upload_folder(repo_id=repo_id, repo_type='model', folder_path='khmer_sparktts_finetuned')
```

If all checkpoint files were lost when your training runtime disconnected, recover them from Drive/Hub or resume/retrain. The notebook itself contains no usable model checkpoint. Use a model card documenting the original model and dataset licenses, training steps, limitations, and derivative status. The Unsloth base repo lists CC BY-NC-SA 4.0: check all applicable licenses before publication or commercial use.

## 2. Run locally / on a GPU server

Python 3.11 and Git are recommended. Install matching PyTorch/CUDA wheels for your host if the default install does not detect your NVIDIA GPU. On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export FINETUNED_MODEL_ID='YOUR_USERNAME/khmer-sparktts-0.5b'
# OR export FINETUNED_MODEL_PATH='/absolute/path/to/full/checkpoint'
# For private repositories: authenticate with `hf auth login` or inject HF_TOKEN securely.
python app.py
```

Visit http://localhost:7860. Do not expose the port publicly without appropriate authentication and rate limits. An optional `SPARK_CODEC_PATH` points to an existing complete base codec directory; `SPARK_SOURCE_DIR` points to the matching cloned source. The model and dependencies require several GB of storage. The first request can take time to download/load.

## 3. Hugging Face Spaces

Create a Gradio Space at https://huggingface.co/new-space, then upload `app.py`, `inference.py`, `requirements.txt`, `packages.txt`, `README.md`. In Settings → Variables and secrets, add `FINETUNED_MODEL_ID` as a variable. For a private model, add a read-scoped `HF_TOKEN` as a secret. Select a dedicated GPU if available; CPU can be slow. This app is not configured for ZeroGPU. CPU hardware can have no hourly charge but a compute Space may require a paid subscription. Verify current plan availability. See https://huggingface.co/docs/hub/en/spaces-overview.

## 4. Test

Generate at least 10 unseen Khmer sentences, short and long. Listen for correct pronunciation, intelligibility, omissions, and voice consistency. Check the 32 global tokens and complete semantic sequence. The original training output showed 60 steps and loss 6.5115 despite the edited 600-step configuration. More training may be necessary. The app exposes Gradio's named `tts` endpoint via its API page; this is not a hardened production API.

## Verification limits

Code syntax checked, but no end-to-end inference run was possible without the actual fine-tuned checkpoint and dependencies. Versions are selected from the original notebook and upstream requirements with matched torch/torchaudio and modern Gradio, not a fully tested lockfile. The strict block checks may reject outputs that the original regex-only notebook decoded. No live Space has been created.
