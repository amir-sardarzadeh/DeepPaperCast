# DeepPaperCast

Turn a research PDF into a two-host podcast, then edit the transcript and render it again with the same voices.

## Project layout

| Path | Contents |
| --- | --- |
| `papers/` | Source PDFs. The CLI accepts filenames from this folder or a PDF path. |
| `podcast/` | Shared CLI, PDF extraction, editorial prompts, voice rendering, and LaTeX explainer. |
| `config/` | Example configuration and local API keys. |
| `Final/<episode>/` | Source PDF copy, transcript, MP3, voice cache, and processing log. |
| `legacy/` | The alternate-provider workflow for OpenRouter, OpenAI-compatible models, and ElevenLabs. |
| `.local/` | Local scratch files and historical logs. |

## Setup

Use Python 3.10 or later and install ffmpeg for audio. Install Poppler if you want the CLI to use `pdftotext` for layout extraction. LaTeX export also needs `pdflatex`.

```powershell
python -m pip install -r requirements.txt
```

Copy the relevant example file in `config/` to the name in the table and fill in your key. You can also set the corresponding environment variable.

| Configuration file | Key | Used for |
| --- | --- | --- |
| `config/apiv.txt` | `OPENAI_API_KEY` | OpenAI transcript writing or OpenAI speech |
| `config/apit.txt` | `ANTHROPIC_API_KEY` | Claude transcript writing, Grok delivery tags, or LaTeX |
| `config/xapi.txt` | `XAI_API_KEY` | Grok speech |

The default workflow uses OpenAI for writing and Grok for speech. Grok uses Ara and Eve by default. Its optional delivery tags use Claude when credentials are available. Use `--no-emotion` for plain delivery or `--tts-provider openai` for OpenAI voices. Key files and generated episodes are ignored by Git.

## Make an episode

```powershell
python -m podcast --pdf "your-paper.pdf" --episode-name "Your Episode"
```

`Default` targets an 8-minute overview, `Medium` an 18-minute walkthrough, and `High` a 48-minute tutorial. High teaches the background, the prior approaches, the method, the derivation, the implementation, the results, and the limitations in seven sections. It checks each section's spoken word count before saving the transcript. Set `--minutes` for a different target and `--dialogue-turns` for the approximate number of spoken turns. The final runtime depends on the voices and delivery settings. The prompts live in `podcast/prompts.py`.

## Edit or rebuild audio

Write the transcript first with `--skip-tts`. Edit its `Host A:` and `Host B:` turns, then use it directly.

```powershell
python -m podcast --pdf "your-paper.pdf" --episode-name "Your Episode" --skip-tts
python -m podcast --transcript "Final/Your Episode/Your Episode.txt" --episode-name "Your Episode" --no-emotion
```

Rendering from a transcript only needs the selected voice provider. Identical voice requests reuse their cached clips. The ordered playlist in `voice_segments/` lets ffmpeg rebuild the episode locally. The MP3 is mastered as mono speech with a target of −19 LUFS.

```powershell
python stitch_audio.py --segments-dir "Final/Your Episode/voice_segments"
```

## Other entry points

- `python main.py` runs the same CLI as `python -m podcast`.
- `python script_only.py --pdf "your-paper.pdf"` runs the shared writer in transcript-only mode with Claude defaults.
- `python openi.py --pdf "your-paper.pdf"` uses the OpenAI writer and voice defaults.
- `python latex.py --pdf "your-paper.pdf"` writes and compiles an explainer under `Final/<paper filename>/`.
- `python paper_to_podcast.py --help` lists the alternate-provider workflow. It uses environment variables or a project-root `.env` and needs the optional `pydub` package.
