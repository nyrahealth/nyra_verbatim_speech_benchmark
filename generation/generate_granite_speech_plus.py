#!/usr/bin/env python3
"""Generate raw predictions with IBM Granite Speech 4.1 2B Plus (local, transformers>=5.19).

Uses the model card's ASR prompt with greedy decoding. ``repetition_penalty``
stays at 1.0: the card recommends 2.0, but ``generate`` also applies it to the
prompt tokens (including end-of-text), which made the model run on past the
end of the speech in our runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from common import add_common_args, generate_raw_predictions, languages_from_arg


MODEL_ID = "granite_speech_plus"
MODEL_NAME = "ibm-granite/granite-speech-4.1-2b-plus"
SYSTEM_PROMPT = (
    "Knowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\n"
    "You are Granite, developed by IBM. You are a helpful AI assistant"
)
ASR_PROMPT = "<|audio|> can you transcribe the speech into a written format?"
SAMPLE_RATE = 16000


def build_transcriber(model_name: str, device: str):
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    tokenizer = processor.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name, device_map=device, dtype=torch.bfloat16
    ).eval()
    chat = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ASR_PROMPT},
    ]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def transcribe(audio_path: Path, language: str) -> Optional[str]:
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            from scipy.signal import resample_poly

            audio = resample_poly(audio, SAMPLE_RATE, sr).astype("float32")
        wav = torch.from_numpy(audio)[None]
        inputs = processor(prompt, wav, device=device, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max(256, int(12 * wav.shape[-1] / SAMPLE_RATE)),
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
        )
        new = out[0, inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(new, add_special_tokens=False, skip_special_tokens=True).strip()

    return transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    transcribe = build_transcriber(args.model, args.device)
    for language in languages_from_arg(args.language):
        path = generate_raw_predictions(
            model_id=MODEL_ID,
            language=language,
            splits=args.splits,
            max_samples=args.max_samples,
            output_path=Path(args.output_path) if args.output_path else None,
            resume=not args.no_resume,
            transcribe=transcribe,
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
