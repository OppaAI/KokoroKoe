"""Build Aiko's unified Kokoroe voice from Kokoro voice tensors.

Input: voices-v1.0.bin (kokoro-onnx release) or an .npz with the same keys.
Output: voices-kokoroe.bin with an extra `aiko` voice, plus aiko.npy.
"""
import argparse
import numpy as np

BLEND = {"af_bella": 0.4, "jf_alpha": 0.4, "zf_xiaoyi": 0.2}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voices", help="voices-v1.0.bin / .npz")
    ap.add_argument("--out", default="voices-kokoroe.bin")
    args = ap.parse_args()
    src = np.load(args.voices)
    missing = [k for k in BLEND if k not in src.files]
    if missing:
        raise SystemExit(f"missing voices: {missing}")
    for k in BLEND:
        if src[k].shape != (510, 1, 256):
            raise SystemExit(f"{k} has shape {src[k].shape}, expected (510, 1, 256)")
    aiko = sum(src[k] * w for k, w in BLEND.items()).astype(np.float32)
    assert aiko.shape == (510, 1, 256), aiko.shape
    np.save("aiko.npy", aiko)
    out = {k: src[k] for k in src.files}
    out["aiko"] = aiko
    # np.savez appends .npz; write through a file handle to keep .bin name.
    with open(args.out, "wb") as f:
        np.savez(f, **out)
    print(f"wrote {args.out} and aiko.npy, blend={BLEND}")

if __name__ == "__main__":
    main()
