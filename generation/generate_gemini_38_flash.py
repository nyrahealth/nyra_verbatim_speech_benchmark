#!/usr/bin/env python3
"""Generate raw predictions with Gemini 3.8 Flash (prompted transcription).

Runs each sample through the model twice with explicit instructions:

- verbatim prompt (benchmark conventions) -> ``raw_verbatim_prediction``
- intended/cleaned prompt                 -> ``raw_intended_prediction``
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from common import (
    add_common_args,
    iter_dataset_rows,
    languages_from_arg,
    load_existing,
    raw_record,
    resolve_generation_config,
    sample_id,
    wav_path,
    write_json,
)


MODEL_ID = "gemini_38_flash"
GEMINI_MODEL = "gemini-3.8-flash"

LANGUAGE_NAMES = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
}

VERBATIM_PROMPT = """\
Transcribe the {language} audio exactly as spoken, word for word (true verbatim).

Rules:
- Keep every filler, repetition, false start, and self-correction. Do not clean anything up.
- Write hesitation fillers as [UH] (uh / eh / er / ah / äh sounds) and [UM] (um / uhm / ähm / mm sounds).
- Write non-speech vocal sounds as bracketed tags, choosing from: [laughter], [cough], [breath], [lipsmack], [sniff], [sigh], [throatclearing], [yawn], [noise].
- If a word is interrupted or left unfinished, write the spoken fragment with a trailing hyphen, e.g. "wor-".
- Write numbers, dates, and amounts as spoken words, not digits.
- Output only the transcript. No headings, quotation marks, notes, or markdown."""

INTENDED_PROMPT = """\
Transcribe the {language} audio, producing the clean intended version of what the speaker meant to say.

Rules:
- Remove hesitation fillers (uh, um, äh, ähm, ...) and non-speech sounds (laughter, coughs, ...).
- Collapse repetitions and stutters to a single occurrence.
- Resolve false starts and self-corrections, keeping only the final corrected wording.
- Drop unfinished word fragments.
- Use standard punctuation and capitalization.
- Output only the transcript. No headings, quotation marks, notes, or markdown."""

MAX_ATTEMPTS = 5


def build_transcriber(api_key: str):
    from google import genai

    client = genai.Client(api_key=api_key)

    def interact(audio_file, prompt: str) -> str:
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "audio",
                    "uri": audio_file.uri,
                    "mime_type": audio_file.mime_type,
                },
            ],
        )
        return (interaction.output_text or "").strip()

    def transcribe_both(audio_path: Path, language: str) -> Tuple[str, str]:
        language_name = LANGUAGE_NAMES[language]
        last_error: Optional[Exception] = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                audio_file = client.files.upload(file=str(audio_path))
                try:
                    verbatim = interact(
                        audio_file, VERBATIM_PROMPT.format(language=language_name)
                    )
                    intended = interact(
                        audio_file, INTENDED_PROMPT.format(language=language_name)
                    )
                finally:
                    try:
                        client.files.delete(name=audio_file.name)
                    except Exception:
                        pass
                return verbatim, intended
            except Exception as error:  # noqa: BLE001 - retry any API failure
                last_error = error
                time.sleep(min(2 ** attempt * 2, 60))
        raise RuntimeError(f"Gemini transcription failed: {last_error}")

    return transcribe_both


def generate_language(
    *,
    language: str,
    splits,
    max_samples: int,
    output_path: Optional[Path],
    resume: bool,
    workers: int,
    transcribe_both,
) -> Path:
    out_path, effective_splits, dataset_name = resolve_generation_config(
        model_id=MODEL_ID,
        language=language,
        splits=splits,
        output_path=output_path,
    )
    rows = load_existing(out_path) if resume else []
    rows = [
        row
        for row in rows
        if row.get("raw_verbatim_prediction") and row.get("raw_intended_prediction")
    ]
    done = {str(row.get("id")) for row in rows}
    lock = threading.Lock()
    completed = 0

    def worker(sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sid = sample_id(sample)
        try:
            with wav_path(sample) as audio_path:
                verbatim, intended = transcribe_both(audio_path, language)
        except Exception as error:  # noqa: BLE001 - keep going, resume refetches
            print(f"[{language}] FAILED {sid}: {error}", flush=True)
            return None
        return raw_record(
            sample,
            dataset_name=dataset_name,
            language=language,
            model_id=MODEL_ID,
            prediction=verbatim,
            intended_prediction=intended,
        )

    pending = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:

        def drain(block_until_below: int) -> None:
            nonlocal completed
            while len(pending) > block_until_below:
                future = pending.pop(0)
                record = future.result()
                if record is not None:
                    with lock:
                        rows.append(record)
                        completed += 1
                        if completed % 10 == 0:
                            write_json(out_path, rows)
                            print(
                                f"[{language}] {len(rows)} predictions cached",
                                flush=True,
                            )

        for sample in iter_dataset_rows(
            language, splits=effective_splits, max_samples=max_samples
        ):
            if sample_id(sample) in done:
                continue
            pending.append(pool.submit(worker, sample))
            drain(workers * 2)
        drain(0)

    write_json(out_path, rows)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--api_key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api_key or GEMINI_API_KEY is required")

    transcribe_both = build_transcriber(args.api_key)
    for language in languages_from_arg(args.language):
        path = generate_language(
            language=language,
            splits=args.splits,
            max_samples=args.max_samples,
            output_path=Path(args.output_path) if args.output_path else None,
            resume=not args.no_resume,
            workers=args.workers,
            transcribe_both=transcribe_both,
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
