#!/usr/bin/env python3
"""Generate raw predictions with Microsoft MAI-Transcribe-2.5 via OpenRouter."""

from __future__ import annotations

import argparse
import base64
import os
import time
from pathlib import Path
from typing import Optional

import requests

from common import add_common_args, generate_raw_predictions, languages_from_arg


MODEL_ID = "mai_transcribe_25"
API_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
MODEL = "microsoft/mai-transcribe-2.5"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}


def build_transcriber(api_key: str):
    def transcribe(audio_path: Path, language: str) -> Optional[str]:
        payload = {
            "model": MODEL,
            "input_audio": {
                "data": base64.b64encode(audio_path.read_bytes()).decode("ascii"),
                "format": audio_path.suffix.lstrip(".").lower() or "wav",
            },
            "language": language,
            # "verbatim" keeps fillers and false starts ("clean" drops them).
            "provider": {
                "options": {
                    "azure": {
                        "enhancedMode": {
                            "modelOptions": {"transcribeStyle": "verbatim"}
                        }
                    }
                }
            },
        }
        delay = 2.0
        for attempt in range(6):
            try:
                response = requests.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                    timeout=300,
                )
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            if response.ok:
                data = response.json()
                if "text" not in data:
                    raise RuntimeError(str(data.get("error", data))[:300])
                return data["text"]
            if response.status_code not in RETRY_STATUS or attempt == 5:
                response.raise_for_status()
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        return None

    return transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--api_key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api_key or OPENROUTER_API_KEY is required")

    transcribe = build_transcriber(args.api_key)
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
