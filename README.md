<div align="center">

# Nyra Verbatim Speech Benchmark

**Does a speech recognition system write down what was actually said?**<br>
24 ASR models and speech APIs scored on fillers, repetitions, cut-off words and vocal sounds,
in English and German.

<p>
  <a href="https://github.com/nyrahealth/nyra_verbatim_speech_benchmark/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/nyrahealth/nyra_verbatim_speech_benchmark?style=flat&logo=github&label=stars&color=e8590c"></a>
  <img alt="24 systems" src="https://img.shields.io/badge/systems-24-2f46ff">
  <img alt="Languages: English, German" src="https://img.shields.io/badge/languages-English%20%7C%20German-2f46ff">
  <a href="https://github.com/nyrahealth/nyra_verbatim_speech_benchmark/commits/main"><img alt="Last update" src="https://img.shields.io/github/last-commit/nyrahealth/nyra_verbatim_speech_benchmark?label=last%20update&color=555"></a>
  <a href="https://huggingface.co/spaces/nyralabs/verbatim-speech-benchmark"><img alt="Leaderboard on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20leaderboard-Hugging%20Face%20Space-ffd21e"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-555"></a>
  <a href="#-add-your-system"><img alt="New systems welcome" src="https://img.shields.io/badge/new%20systems-welcome-1a7f37"></a>
</p>

<p>
  <a href="https://huggingface.co/spaces/nyralabs/verbatim-speech-benchmark">🤗 Interactive leaderboard</a> ·
  <a href="#-leaderboard">🏆 Leaderboard</a> ·
  <a href="#-what-is-measured">🔍 What is measured</a> ·
  <a href="#-add-your-system">📤 Add your system</a> ·
  <a href="#-quick-start">💻 Quick start</a> ·
  <a href="docs/METHOD.md">📐 Method</a> ·
  <a href="#-citation">📝 Citation</a>
</p>

</div>

> **On word error rate these systems are 7 points apart. On keeping what was actually said, they are 85 points apart.**

One clip from the English set, with each system's raw output (the disfluencies it kept are
highlighted).
🔊 **[Listen to the clip](https://nyralabs-verbatim-speech-benchmark.static.hf.space/index.html#example)**
on the leaderboard page, or download the [recording](docs/audio/example_clip.mp3).

| | Transcript |
| --- | --- |
| **Reference** | **`[UH]` His `fi*` last appeal `was` was denied two days before his sentence was up `[laughter]`.** |
| CrisperWhisper2.0 | `[UH]` his `f-` last appeal `was` was denied two days before his sentence was up. `[laughter]` |
| ElevenLabs Scribe v2 | `Uh`, his `f-` last appeal `was`, was denied two days before his sentence was up |
| MAI-Transcribe-2.5 | `Uh`, his last appeal `was` was denied two days before his sentence was up. |
| Deepgram Nova-3 | His last appeal `was` was denied two days before his sentence was up. |
| Whisper Large v3 | `Uh`, his last appeal was denied two days before his sentence was up. |
| NVIDIA Canary 1B v2 | His last appeal was denied two days before his sentence was up. |

The filler, the cut-off word, the repetition and the laughter are noise for a meeting summary.
They are the signal for clinical speech assessment, conversation analytics, speech-science
research, natural-sounding TTS training data and subtitles that match the audio. Ordinary WER
does not show which systems keep them; this benchmark does.

## 🏆 Leaderboard

Sorted by **Disfluency F1**: how well a system finds the fillers, vocal sounds, cut-off words
and repetitions in the reference (precision and recall combined). The four columns after it
score each type on its own. **vWER** is the word error rate against the verbatim reference,
lower is better. All values are percentages.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/disfluency_profile_dark.png">
    <img src="docs/img/disfluency_profile_light.png" alt="Heat map of disfluency F1 and the F1 for fillers, vocal sounds, cut-off words and repetitions for every system on the English set" width="860">
  </picture>
</p>

<details>
<summary><b>🇬🇧 English: 4,957 clips, the numbers of the chart as a table (click to open)</b></summary>

| # | System | Disfluency F1 | Filler F1 | Vocal sound F1 | Cutoff F1 | Repetition F1 | vWER |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | CrisperWhisper2.0 pro | 93.2 | 95.7 | 94.8 | 90.7 | 88.3 | 3.0 |
| 2 | CrisperWhisper2.0 | 90.7 | 94.3 | 83.5 | 89.3 | 87.8 | 3.6 |
| 3 | ElevenLabs Scribe v2 | 90.3 | 95.5 | 83.4 | 80.1 | 87.9 | 3.2 |
| 4 | Gemini 3.8 Flash (gemini-3.8-flash, prompted) † (n=4954) | 89.2 | 94.5 | 81.8 | 81.8 | 86.7 | 3.5 |
| 5 | ElevenLabs Scribe v3 (scribe_v3) | 88.8 | 95.0 | 85.9 | 67.8 | 87.3 | 3.1 |
| 6 | Cohere Transcribe 2.0 (pre-release checkpoint) | 84.7 | 96.3 | 0.0 | 87.3 | 86.9 | 3.4 |
| 7 | Inworld STT (inworld/inworld-stt-1) | 84.4 | 95.2 | 10.7 | 84.8 | 86.8 | 4.0 |
| 8 | Cohere Transcribe 2.0 Nano (pre-release checkpoint) | 84.4 | 95.2 | 0.0 | 89.8 | 87.0 | 4.0 |
| 9 | MAI-Transcribe-1.5 (Microsoft, mai-transcribe-1.5) | 84.0 | 95.8 | 0.0 | 83.3 | 86.8 | 3.6 |
| 10 | xAI Grok Speech-to-Text | 73.9 | 84.4 | 0.0 | 60.3 | 83.4 | 4.7 |
| 11 | CrisperWhisper 1.0 (nyrahealth/CrisperWhisper) | 71.4 | 81.8 | 0.0 | 81.1 | 67.9 | 6.2 |
| 12 | AssemblyAI Universal-3 Pro (universal-3-pro, Prompt 2) | 67.9 | 90.8 | 2.8 | 27.9 | 82.7 | 4.5 |
| 13 | AssemblyAI Universal-3 Pro (universal-3-pro, Prompt 1) † (n=249) | 65.8 | 92.5 | 0.0 | 28.6 | 79.7 | 3.8 |
| 14 | Gemini 3.5 Transcribe (gemini-3.5-transcribe) | 59.2 | 56.2 | 0.0 | 59.7 | 80.8 | 6.0 |
| 15 | Deepgram Nova-3 (nova-3) | 57.3 | 45.7 | 0.0 | 72.2 | 83.2 | 6.3 |
| 16 | Fish Audio ASR | 49.7 | 30.5 | 0.0 | 60.1 | 82.1 | 5.9 |
| 17 | MAI-Transcribe-2.5 (Microsoft, mai-transcribe-2.5) | 44.3 | 41.8 | 0.0 | 57.8 | 57.7 | 5.9 |
| 18 | Gemini Transcribe 1 (gemini-transcribe-1) | 40.2 | 7.7 | 0.0 | 51.3 | 79.4 | 6.5 |
| 19 | Gradium ASR | 34.0 | 13.7 | 0.0 | 57.5 | 61.3 | 9.7 |
| 20 | IBM Granite Speech 4.1 2B Plus (ibm-granite/granite-speech-4.1-2b-plus) | 29.0 | 31.6 | 0.0 | 41.2 | 32.8 | 9.4 |
| 21 | NVIDIA Canary 1B v2 (nvidia/canary-1b-v2) | 26.6 | 26.7 | 0.0 | 48.9 | 30.5 | 9.0 |
| 22 | Cohere Transcribe (CohereLabs/cohere-transcribe-03-2026) | 17.6 | 15.8 | 0.0 | 45.0 | 18.9 | 9.9 |
| 23 | Whisper Large v3 (openai/whisper-large-v3) | 9.7 | 9.4 | 0.0 | 31.4 | 6.4 | 10.2 |
| 24 | Cartesia Ink-Whisper (ink-whisper) | 7.6 | 6.0 | 0.0 | 32.5 | 3.7 | 10.4 |

† Scored on a subset of the clips.

</details>

<details>
<summary><b>🇩🇪 German: 202 clips (click to open)</b></summary>

| # | System | Disfluency F1 | Filler F1 | Vocal sound F1 | Cutoff F1 | Repetition F1 | vWER |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | CrisperWhisper2.0 pro | 96.0 | 98.2 | 94.5 | 94.9 | 91.5 | 3.7 |
| 2 | Gemini 3.8 Flash (gemini-3.8-flash, prompted) | 92.5 | 96.4 | 86.6 | 90.4 | 90.9 | 5.1 |
| 3 | CrisperWhisper2.0 | 89.9 | 97.5 | 85.4 | 82.2 | 87.6 | 5.8 |
| 4 | ElevenLabs Scribe v3 (scribe_v3) | 89.9 | 97.7 | 84.9 | 78.2 | 89.7 | 4.2 |
| 5 | ElevenLabs Scribe v2 | 89.3 | 98.5 | 80.4 | 77.7 | 88.1 | 4.2 |
| 6 | MAI-Transcribe-1.5 (Microsoft, mai-transcribe-1.5) | 85.0 | 97.5 | 0.0 | 89.5 | 88.9 | 6.6 |
| 7 | MAI-Transcribe-2.5 (Microsoft, mai-transcribe-2.5) | 84.6 | 98.0 | 0.0 | 96.3 | 68.6 | 6.1 |
| 8 | Cohere Transcribe 2.0 Nano (pre-release checkpoint) | 68.7 | 93.6 | 0.0 | 22.9 | 86.7 | 11.1 |
| 9 | Cohere Transcribe 2.0 (pre-release checkpoint) | 68.6 | 94.0 | 0.0 | 24.1 | 83.7 | 11.3 |
| 10 | CrisperWhisper 1.0 (nyrahealth/CrisperWhisper) | 58.3 | 69.6 | 0.0 | 61.9 | 60.5 | 15.2 |
| 11 | Inworld STT (inworld/inworld-stt-1) | 46.9 | 63.0 | 17.2 | 18.0 | 67.7 | 15.9 |
| 12 | Gemini 3.5 Transcribe (gemini-3.5-transcribe) | 40.3 | 55.5 | 0.0 | 10.5 | 73.0 | 16.5 |
| 13 | xAI Grok Speech-to-Text | 34.4 | 49.1 | 0.9 | 14.2 | 54.1 | 18.2 |
| 14 | AssemblyAI Universal-3 Pro (universal-3-pro, Prompt 1) | 26.2 | 7.8 | 0.0 | 34.4 | 70.9 | 18.8 |
| 15 | AssemblyAI Universal-3 Pro (universal-3-pro, Prompt 2) | 23.4 | 3.2 | 0.9 | 23.9 | 79.9 | 18.8 |
| 16 | Deepgram Nova-3 (nova-3) | 20.4 | 1.0 | 0.0 | 14.1 | 79.8 | 19.2 |
| 17 | Gemini Transcribe 1 (gemini-transcribe-1) | 19.1 | 6.6 | 0.0 | 7.3 | 75.7 | 19.2 |
| 18 | Fish Audio ASR | 13.1 | 0.0 | 0.0 | 6.4 | 63.5 | 20.3 |
| 19 | Cohere Transcribe (CohereLabs/cohere-transcribe-03-2026) | 4.0 | 5.4 | 0.0 | 1.5 | 10.3 | 28.2 |
| 20 | Gradium ASR | 3.4 | 0.0 | 0.0 | 6.4 | 13.7 | 23.5 |
| 21 | IBM Granite Speech 4.1 2B Plus (ibm-granite/granite-speech-4.1-2b-plus) | 3.4 | 0.0 | 0.0 | 4.9 | 16.8 | 23.9 |
| 22 | NVIDIA Canary 1B v2 (nvidia/canary-1b-v2) | 1.0 | 0.7 | 0.0 | 1.5 | 2.7 | 24.4 |
| 23 | Cartesia Ink-Whisper (ink-whisper) | 0.7 | 0.0 | 0.0 | 1.0 | 4.1 | 24.1 |
| 24 | Whisper Large v3 (openai/whisper-large-v3) | 0.6 | 0.0 | 0.0 | 0.5 | 4.0 | 24.2 |

</details>

<p align="center">
  ⭐ <b><a href="https://github.com/nyrahealth/nyra_verbatim_speech_benchmark">Star the repository</a> to follow new systems as we add them.</b>
</p>

**Cutoff F1** is the lenient score: a cut-off word in the reference counts as found when the
system writes any token at that position, because systems spell fragments differently
(`fi*`, `f-`, `f`). Stricter variants and all other metrics are in the per-system reports;
see [Method](docs/METHOD.md#metrics).

## 🆕 Latest additions

| Date | What changed |
| --- | --- |
| 14 Dec 2026 | Google Gemini Transcribe 1, Gemini 3.5 Transcribe and Gemini 3.8 Flash (prompted) added for English and German. |
| 7 Dec 2026 | IBM Granite Speech 4.1 2B Plus (open weights, run locally) added for English and German. |
| 7 Dec 2026 | Cohere Transcribe 2.0 and 2.0 Nano added for English and German. |
| 4 Dec 2026 | MAI-Transcribe-2.5 (Microsoft, via OpenRouter) added for English and German. |
| 11 Nov 2026 | ElevenLabs Scribe v3 added for English and German. |

Missing a system? [Open an issue](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark/issues/new?template=benchmark-request.yml) or see
[Add your system](#-add-your-system).

## 🔍 What is measured

| Type | In the audio | In the reference |
| --- | --- | --- |
| **Filler** | "uh", "um" | `[UH]`, `[UM]` |
| **Repetition** | "was was denied" | the repeated words, written as spoken |
| **Cut-off word** | "fi- last appeal" | the fragment, marked with `*`: `fi*` |
| **Vocal sound** | laughter, a cough, a breath | `[laughter]`, `[cough]`, `[breath]` and six more tags |

Every clip has two references: a **verbatim** transcript (what was said) and an **intended**
transcript (what the speaker meant, without the disfluencies).

1. **Labels come from the two references.** The verbatim reference is aligned to the intended
   one; whatever has no counterpart is a disfluency, and its form gives its type. No manual
   tagging is needed.
2. **The prediction is aligned to the verbatim reference**, so every labelled token is either
   found or missed, and everything the system adds is counted against it.
3. **Scores are reported per type** and combined into Disfluency F1, next to the word error
   rate against the verbatim reference (vWER) and against the intended one (iWER).

System output is normalised before scoring (`uh` and `[UH]`, `f-` and `fi*`, `[laughs]` and
`[laughter]` count as the same), so no system is penalised for its spelling conventions. The
full procedure with worked examples is in [docs/METHOD.md](docs/METHOD.md) and
[docs/normalization.md](docs/normalization.md).

## 📤 Add your system

Every system on the leaderboard is scored from predictions stored in this repository, and
yours can be too:

1. Write the raw transcripts to `predictions/raw/<model_id>/<language>.json`
   (the scripts in [`generation/`](generation/) are templates for local models and hosted APIs).
2. Add an entry to `benchmark/models.json`.
3. Convert, validate and score:

```bash
python scripts/convert_outputs.py --skip_import --model <model_id>
python scripts/validate_predictions.py
python scripts/evaluate_all_cached.py --model <model_id>
python scripts/print_leaderboard.py --plain
```

Then open a pull request. The full schema and checklist are in
[docs/adding_a_model.md](docs/adding_a_model.md). If you would rather have us run a system,
[open an issue](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark/issues/new?template=benchmark-request.yml).

## 💻 Quick start

Score every cached system again, without running any model:

```bash
pip install -r requirements.txt
python scripts/reproduce_results.py
```

This writes `results/cached/leaderboard.md`, `results/cached/summary.json` and a full report
per system and language. To score one prediction file:

```bash
python evaluate.py \
    --predictions predictions/normalized/elevenlabs/en.jsonl \
    --use_prediction_gold \
    --output_dir results/elevenlabs_english
```

More options are in [docs/reproducing_results.md](docs/reproducing_results.md).

## 📚 Datasets

- [`nyralabs/disfluency_speech_english`](https://huggingface.co/datasets/nyralabs/disfluency_speech_english): 4,957 clips
- [`nyralabs/disfluency_speech_german`](https://huggingface.co/datasets/nyralabs/disfluency_speech_german): 202 clips

Any Hugging Face audio dataset with `id`, `audio`, `verbatim_transcript` and
`intended_transcript` columns can be scored the same way.

## 📝 Citation

```bibtex
@misc{nyra_verbatim_speech_benchmark,
  title        = {Nyra Verbatim Speech Benchmark},
  author       = {Wagner, Laurin},
  organization = {nyra labs},
  year         = {2026},
  howpublished = {\url{https://github.com/nyrahealth/nyra_verbatim_speech_benchmark}}
}
```

## License

[MIT](LICENSE)
