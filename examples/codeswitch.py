"""One-pass code-switching for Kokoroe.

Split text into language segments, phonemize each segment with its own G2P,
join the phonemes, and run the model ONCE with the shared `aiko` voice.
Gemma (or any LLM) only needs to output text; this returns one audio array.
"""
import re

# Kana -> ja, Han -> zh (Mandarin G2P), Latin -> en. Kanji-only Japanese
# should be written in kana or tagged explicitly, e.g. [ja]私は[/ja].
SEGMENT = re.compile(
    r"\[(\w+)\](.*?)\[/\1\]"
    r"|([\u3040-\u30ff]+)"
    r"|([\u4e00-\u9fff]+)"
    r"|([A-Za-z][A-Za-z' ]*)"
    r"|(\d+(?:[.,]\d+)*)"
    r"|(\s+|[^\w\s])",
    re.S,
)
LANG = {"ja": "ja", "en": "en-us", "zh": "cmn", "yue": "yue"}


def segments(text):
    out = []
    for m in SEGMENT.finditer(text):
        tag, tagged, kana, han, latin, digits, other = m.groups()
        if tag:
            out.append((tagged, LANG.get(tag, tag)))
        elif kana:
            out.append((kana, "ja"))
        elif han:
            out.append((han, "cmn"))
        elif latin and latin.strip():
            out.append((latin.strip(), "en-us"))
        elif digits:
            # Numbers: keep with the previous segment's language so its G2P
            # reads them in context; standalone numbers default to English.
            if out:
                out[-1] = (out[-1][0] + " " + digits, out[-1][1])
            else:
                out.append((digits, "en-us"))
        elif other and out:
            out[-1] = (out[-1][0] + other, out[-1][1])
    return [(t, l) for t, l in out if t.strip()]


def speak_one_pass(kokoro, text, voice="aiko", speed=1.0):
    """kokoro: kokoro_onnx.Kokoro loaded with voices-kokoroe.bin."""
    phonemes = " ".join(
        kokoro.tokenizer.phonemize(t, lang) for t, lang in segments(text)
    )
    return kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)


if __name__ == "__main__":
    import sys
    import soundfile as sf
    from kokoro_onnx import Kokoro

    text = sys.argv[1] if len(sys.argv) > 1 else "わたしは Aiko, 你好"
    kokoro = Kokoro("kokoro-v1.0.int8.onnx", "voices-kokoroe.bin")
    print("segments:", segments(text))
    samples, sample_rate = speak_one_pass(kokoro, text)
    sf.write("kokoroe-onepass.wav", samples, sample_rate)
    print(f"wrote kokoroe-onepass.wav ({len(samples) / sample_rate:.2f}s)")
