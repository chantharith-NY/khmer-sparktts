"""Inference only: load the user's full fine-tuned checkpoint, never fall back to base LLM."""
import os
import re
import sys
import subprocess
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_REPO = 'unsloth/Spark-TTS-0.5B'
SPARK_COMMIT = '2f1ea9082400547242641f5271b6f941c9f439d1'
ROOT = Path(__file__).resolve().parent


def spark_source():
    path = Path(os.getenv('SPARK_SOURCE_DIR', str(ROOT / 'Spark-TTS'))).resolve()
    if not (path / 'sparktts').is_dir():
        subprocess.run(['git', 'clone', 'https://github.com/SparkAudio/Spark-TTS.git', str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--quiet', SPARK_COMMIT], check=True)
    sys.path.insert(0, str(path))


def resolve_checkpoint():
    local = os.getenv('FINETUNED_MODEL_PATH', '').strip()
    repo = os.getenv('FINETUNED_MODEL_ID', '').strip()
    if local:
        path = Path(local).expanduser().resolve()
        if not path.is_dir():
            raise RuntimeError(f'Fine-tuned checkpoint folder not found: {path}')
    elif repo:
        if repo.lower() in {BASE_REPO.lower(), 'sparkaudio/spark-tts-0.5b'}:
            raise RuntimeError('Set FINETUNED_MODEL_ID to your own trained checkpoint, not the base repository.')
        path = Path(snapshot_download(repo_id=repo, token=os.getenv('HF_TOKEN') or None,
                                      revision=os.getenv('FINETUNED_MODEL_REVISION') or None))
    else:
        raise RuntimeError('Set FINETUNED_MODEL_ID or FINETUNED_MODEL_PATH to your trained checkpoint.')
    if not (path / 'config.json').exists():
        raise RuntimeError(f'No full LLM config.json in {path}. Export the full trained model first.')
    if (path / 'adapter_config.json').exists():
        raise RuntimeError('This deployment expects a full checkpoint, not a LoRA adapter.')
    if not any(path.glob('*.safetensors')) and not any(path.glob('pytorch_model*.bin')):
        raise RuntimeError(f'No model weight files found in {path}.')
    return path


class KhmerTTS:
    def __init__(self):
        self.checkpoint = resolve_checkpoint()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        spark_source()
        from sparktts.models.audio_tokenizer import BiCodecTokenizer
        codec_path = os.getenv('SPARK_CODEC_PATH') or snapshot_download(
            BASE_REPO, allow_patterns=['config.yaml', 'BiCodec/*', 'wav2vec2-large-xlsr-53/*'])
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint))
        # Float32 matches the notebook; use only inference libraries, not Unsloth/TRL.
        self.model = AutoModelForCausalLM.from_pretrained(str(self.checkpoint), torch_dtype=torch.float32).to(self.device).eval()
        self.codec = BiCodecTokenizer(str(codec_path), self.device)
        self.codec.model.eval()
        self.codec.feature_extractor.eval()
        self.sample_rate = int(self.codec.config.get('sample_rate', 16000))
        self.context = int(os.getenv('MAX_CONTEXT_TOKENS', '2048'))
        self.lock = Lock()
        print(f'Fine-tuned checkpoint loaded: {self.checkpoint}; device={self.device}', flush=True)

    @torch.inference_mode()
    def generate(self, text, temperature=0.8, top_k=50, top_p=1.0, max_audio_tokens=1024):
        text = str(text or '').strip()
        if not text or len(text) > 500 or '<|' in text:
            raise ValueError('Enter 1–500 text characters without special token markers.')
        prompt = '<|task_tts|><|start_content|>' + text + '<|end_content|><|start_global_token|>'
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        input_len = inputs.input_ids.shape[1]
        budget = min(int(max_audio_tokens), self.context - input_len)
        if budget < 100:
            raise ValueError('Text is too long for the model context. Use a shorter sentence.')
        last_error = 'No usable token sequence'
        with self.lock:
            for _ in range(5):
                ids = self.model.generate(**inputs, max_new_tokens=budget, do_sample=True,
                    temperature=float(temperature), top_k=int(top_k), top_p=float(top_p),
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
                out = self.tokenizer.decode(ids[0, input_len:], skip_special_tokens=False)
                # Match the exact protocol used in the training notebook.
                global_part, sep, semantic_part = out.partition('<|end_global_token|>')
                if not sep or '<|start_semantic_token|>' not in semantic_part:
                    last_error = 'Missing global/semantic block delimiters'; continue
                semantic_part = semantic_part.split('<|start_semantic_token|>', 1)[1]
                if '<|end_semantic_token|>' not in semantic_part:
                    last_error = 'Incomplete speech block; try a shorter sentence or larger token limit'; continue
                semantic_part = semantic_part.split('<|end_semantic_token|>', 1)[0]
                g = [int(v) for v in re.findall(r'<\|bicodec_global_(\d+)\|>', global_part)]
                s = [int(v) for v in re.findall(r'<\|bicodec_semantic_(\d+)\|>', semantic_part)]
                if len(g) != 32 or not s:
                    last_error = f'Expected 32 global tokens and nonempty semantic tokens; got {len(g)} and {len(s)}'; continue
                try:
                    wav = self.codec.detokenize(torch.tensor([g], dtype=torch.long, device=self.device),
                                               torch.tensor([s], dtype=torch.long, device=self.device))
                except (IndexError, RuntimeError) as exc:
                    if 'mat1 and mat2 shapes cannot be multiplied' not in str(exc):
                        raise
                    last_error = 'Codec token shape mismatch'; continue
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                if wav.size and np.isfinite(wav).all():
                    return self.sample_rate, wav
                last_error = 'Invalid reconstructed waveform'
        raise RuntimeError(f'Generation failed after 5 attempts: {last_error}. Try shorter text or different settings; additional training may be needed.')
