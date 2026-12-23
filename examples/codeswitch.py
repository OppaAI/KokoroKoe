"""One-pass code-switching for Kokorokoe.

Split text into language segments, phonemize each segment with its own G2P,
join the phonemes, and run the model ONCE with the shared `aiko` voice.
Gemma (or any LLM) only needs to output text; this returns one audio array.
"""
import re
import unicodedata

# Kana+Kanji -> ja, Latin -> en. zh dropped: kanji must not route to Mandarin.
SEGMENT = re.compile(
    r"\[(\w+)\](.*?)\[/\1\]"
    r"|([\u3040-\u30ff\u4e00-\u9fff\u3005]+)"
    r"|([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ' ]*)"
    r"|(\d+(?:[.,]\d+)*)"
    r"|([^\W\u3040-\u30ff\u4e00-\u9fff\u3005A-Za-zÀ-ÖØ-öø-ÿ]+)"
    r"|(\s+|[^\w\s])",
    re.S,
)
LANG = {"ja": "ja", "en": "en-us", "yue": "yue"}


def segments(text):
    text = unicodedata.normalize("NFKC", text)
    out = []
    pending = ""
    for m in SEGMENT.finditer(text):
        tag, tagged, japanese, latin, digits, word, other = m.groups()
        if tag:
            out.append((pending + tagged, LANG.get(tag, tag))); pending = ""
        elif japanese:
            out.append((pending + japanese, "ja")); pending = ""
        elif latin and latin.strip():
            out.append((pending + latin.strip(), "en-us")); pending = ""
        elif digits:
            # Numbers: keep with the previous segment's language so its G2P
            # reads them in context; standalone numbers default to English.
            if out:
                out[-1] = (out[-1][0] + " " + digits, out[-1][1])
            else:
                out.append((pending + digits, "en-us")); pending = ""
        elif word:
            # Non-lossy fallback: keep unmatched word characters with the
            # previous segment, or start an English segment.
            if out:
                out[-1] = (out[-1][0] + word, out[-1][1])
            else:
                out.append((pending + word, "en-us")); pending = ""
        elif other:
            if out:
                out[-1] = (out[-1][0] + other, out[-1][1])
            elif other.strip():
                pending += other
    return [(t, l) for t, l in out if t.strip()]


_ja_g2p = None


def phonemize(kokoro, t, lang):
    global _ja_g2p
    if lang == "ja":
        if _ja_g2p is None:
            from misaki import ja

            _ja_g2p = ja.JAG2P()
        phonemes = _ja_g2p(t)[0]
        # misaki drops sentence punctuation; keep it for pause/tone.
        trail = t.rstrip()
        punct = {"。": ".", "、": ",", "！": "!", "？": "?"}
        if trail and trail[-1] in punct and not phonemes.rstrip().endswith(punct[trail[-1]]):
            phonemes = phonemes.rstrip() + punct[trail[-1]]
        return phonemes
    return kokoro.tokenizer.phonemize(t, lang)


def speak_one_pass(kokoro, text, voice="aiko", speed=1.0):
    """kokoro: kokoro_onnx.Kokoro loaded with voices-kokorokoe.bin."""
    phonemes = " ".join(phonemize(kokoro, t, lang) for t, lang in segments(text))
    if len(phonemes) > 510:
        raise ValueError(
            f"{len(phonemes)} phonemes exceeds the 510 single-run limit; "
            "split the text by sentence and call once per chunk"
        )
    return kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)


if __name__ == "__main__":
    import sys
    import soundfile as sf
    from kokoro_onnx import Kokoro

    text = sys.argv[1] if len(sys.argv) > 1 else "私はAikoです。"
    kokoro = Kokoro("kokoro-v1.0.int8.onnx", "voices-kokorokoe.bin")
    print("segments:", segments(text))
    samples, sample_rate = speak_one_pass(kokoro, text)
    sf.write("kokorokoe-onepass.wav", samples, sample_rate)
    print(f"wrote kokorokoe-onepass.wav ({len(samples) / sample_rate:.2f}s)")
