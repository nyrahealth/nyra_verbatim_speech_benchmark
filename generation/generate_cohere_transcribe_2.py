#!/usr/bin/env python3
"""Generate raw predictions with Cohere Transcribe 2.0 (pre-release checkpoints).

Needs a ``transformers`` build that ships the Cohere Transcribe 2.0 model class
and access to the checkpoints. Pass the Hugging Face repository (and optionally
a revision) of the checkpoint to use:

    python generation/generate_cohere_transcribe_2.py --repo <org/model> --language all
    python generation/generate_cohere_transcribe_2.py --nano --repo <org/model> --language all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from common import add_common_args, generate_raw_predictions, languages_from_arg


def build_transcriber(repo: str, revision: Optional[str], transcript_mode: str):
    processor = AutoProcessor.from_pretrained(repo, revision=revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo, revision=revision, dtype=torch.bfloat16, device_map="cuda"
    )

    def transcribe(audio_path: Path, language: str) -> Optional[str]:
        inputs = processor.apply_transcription_request(
            str(audio_path), language=language, transcript_mode=transcript_mode
        ).to(model.device, dtype=model.dtype)
        with torch.no_grad():
            outputs = model.generate(**inputs)
        # audio_chunk_index joins the chunks of recordings longer than 35 s.
        texts = processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        return texts[0].strip() if texts else ""

    return transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--nano", action="store_true", help="Write results as the Nano model.")
    parser.add_argument("--repo", required=True, help="Hugging Face repository of the checkpoint.")
    parser.add_argument("--revision", default=None, help="Optional revision to pin.")
    parser.add_argument("--transcript_mode", choices=["verbatim", "clean"], default="verbatim")
    args = parser.parse_args()

    model_id = "cohere_transcribe_2_nano" if args.nano else "cohere_transcribe_2"
    transcribe = build_transcriber(args.repo, args.revision, args.transcript_mode)
    for language in languages_from_arg(args.language):
        path = generate_raw_predictions(
            model_id=model_id,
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
