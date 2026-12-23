# Kokoroe 心聲

One Aiko voice profile for English, Japanese, and Mandarin, forked from Kokoro-82M.

## Unified voice

Aiko is one shared style vector, blended from the closest female voices:

- `af_bella` 0.4 (English)
- `jf_alpha` 0.4 (Japanese)
- `zf_xiaoyi` 0.2 (Mandarin)

Build it:

```bash
python examples/make_aiko_voice.py voices-v1.0.bin
```

With kokoro-onnx, pass the generated `voices-kokoroe.bin` and voice `aiko`.
With the PyTorch `KPipeline`, load the vector and pass the tensor itself —
the string `'aiko'` would make it look for `voices/aiko.pt` upstream:

```python
import numpy as np
import torch
from kokoro import KPipeline

aiko = torch.from_numpy(np.load("aiko.npy"))
text = "こんにちは、わたしはアイコです。"
pipeline = KPipeline(lang_code="j")  # "a"/"b" English, "j" Japanese, "z" Mandarin
for _, _, audio in pipeline(text, voice=aiko):
    ...
```

The speaker identity stays one vector; only G2P/pronunciation changes by language.
This is a blend, not a clone. True cloning needs StyleTTS2 training data/code,
because Kokoro releases no speaker encoder.

## Cantonese (yue) plan

Kokoro has no Cantonese voice or Jyutping G2P, so `yue` cannot be a blend alone.
Route:

1. G2P: Hanzi -> Jyutping (onset/rime/tone), English code-switch kept as English.
2. Data: WenetSpeech-Yue / Common Voice yue subset, single female speaker first.
3. Train: StyleTTS2 fine-tune from Kokoro weights with Jyutping phoneme input,
   or distill from an existing Cantonese TTS teacher where its license allows.
4. Export ONNX, add `yue` pipeline, keep the same `aiko` style vector target.

Existing Cantonese TTS can be a teacher/reference, but its voice cannot simply be
copied into Kokoro: different architecture/phoneme space. Training is required.
