#!/usr/bin/env python3
"""Generate raw predictions with Gemini Transcribe 1 (Interactions API).

Runs each sample through the model twice:

- ``verbatim`` transcription mode -> ``raw_verbatim_prediction``
- ``smart`` transcription mode    -> ``raw_intended_prediction``

Shares its implementation with ``generate_gemini_35_transcribe.py``; only the
served model name and the benchmark model id differ.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from common import add_common_args, languages_from_arg
from generate_gemini_35_transcribe import build_transcriber, generate_language


MODEL_ID = "gemini_transcribe_1"
GEMINI_MODEL = "gemini-transcribe-1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--api_key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api_key or GEMINI_API_KEY is required")

    transcribe_both = build_transcriber(args.api_key, gemini_model=GEMINI_MODEL)
    for language in languages_from_arg(args.language):
        path = generate_language(
            language=language,
            splits=args.splits,
            max_samples=args.max_samples,
            output_path=Path(args.output_path) if args.output_path else None,
            resume=not args.no_resume,
            workers=args.workers,
            transcribe_both=transcribe_both,
            model_id=MODEL_ID,
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
