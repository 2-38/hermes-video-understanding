# Hermes Video Understanding

[![CI](https://github.com/kandotrun/hermes-video-understanding/actions/workflows/ci.yml/badge.svg)](https://github.com/kandotrun/hermes-video-understanding/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Install in Hermes](https://img.shields.io/badge/Install%20in-Hermes-6f42c1.svg)](hermes://plugin/install?repo=kandotrun/hermes-video-understanding&enable=1)

A standalone [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that adds a `video_understand` tool combining visual scene analysis with speech transcription.

> Community-maintained plugin. It is not bundled with or maintained by Nous Research.

It first asks the configured vision backend to analyze the full video. If that backend cannot consume video directly, the plugin creates a timestamped storyboard from representative frames and analyzes that instead. Audio is transcribed separately through Hermes' configured STT provider, then both results are returned to the main agent.

## Features

- Native full-video analysis when supported by the configured vision model
- Automatic timestamped-storyboard fallback for image-only vision models
- Speech transcription through the user's existing Hermes STT configuration
- Visible-text/OCR, scene, object, action, state-change, and transition analysis
- Local files, cached files from remote terminal backends, and HTTP(S) video URLs
- Explicit separation of visual evidence and ASR transcript
- Media-derived text fenced as untrusted data before it reaches the main agent
- Temporary audio, frame, storyboard, and materialized files cleaned up after use
- No plugin-specific API key or hosted service

## How it works

```text
video + question
       |
       +-- ffprobe: duration and audio-stream detection
       |
       +-- visual path
       |     +-- try the full video with Hermes' auxiliary vision backend
       |     `-- on refusal/failure, extract timestamped frames with ffmpeg
       |           `-- compose a storyboard with Pillow
       |                 `-- analyze it with Hermes vision
       |
       +-- audio path (local/cached files)
       |     +-- send a supported small media file directly to Hermes STT
       |     `-- otherwise extract mono 16 kHz AAC and transcribe that
       |
       `-- return visual timeline + transcript + metadata to the main agent
```

Storyboard sampling uses four frames for videos up to 20 seconds, six up to 90 seconds, and eight for longer videos. Frames are sampled at the midpoint of equal-duration segments and labeled with timestamps.

## Requirements

- Hermes Agent **v2026.8.19 (0.20.5)** or a compatible newer release
- Python 3.11+
- `ffmpeg` and `ffprobe` available on `PATH`
- A working Hermes vision configuration
- Optional: a configured Hermes STT provider for speech transcription

For a new installation, use Hermes Agent **v1.0.4** with its locked Python 3.14 environment and Pillow 13.0.0. Older Hermes hosts may pin earlier Pillow releases. The plugin accepts `Pillow>=10,<14` for compatibility. Upgrade the host to get Pillow 13 fixes before processing untrusted files. Hermes does not automatically install third-party plugin dependencies.

## Installation

Install directly from GitHub and enable the plugin:

```bash
hermes plugins install kandotrun/hermes-video-understanding --enable
```

Restart any long-running Hermes CLI or gateway process so it discovers the new tool. Then run:

```bash
hermes plugins list
hermes tools
```

In `hermes tools`, enable the **Video Understanding** toolset for each platform where you want `video_understand` available. Newly discovered plugin toolsets are normally enabled by default, but an existing customized platform allow-list may require an explicit selection.

Some Hermes releases may show a **caution** verdict because this plugin launches `ffmpeg`/`ffprobe` subprocesses. The commands use fixed executable names, argument arrays, and `shell=False`; review any displayed findings before confirming the interactive prompt. Do not use `--force` unless you have inspected the exact commit being installed.

For a reproducible installation, pin a full commit SHA:

```bash
hermes plugins install kandotrun/hermes-video-understanding \
  --ref FULL_40_CHARACTER_COMMIT_SHA \
  --enable
```

## Configuration

The plugin reuses Hermes' existing providers. It does not require its own credentials.

### Vision

Configure a vision-capable main or auxiliary model through Hermes. For an explicit auxiliary route:

```bash
hermes config set auxiliary.vision.provider "your-provider"
hermes config set auxiliary.vision.model "your-vision-model"
```

### Speech transcription

Configure STT using the normal Hermes setup flow. If no working STT provider is available, visual analysis can still succeed, and the result includes a transcription warning.

### Messaging platforms

After enabling the plugin, expose its toolset on the desired platform with:

```bash
hermes tools
```

The registered toolset key is `video_understanding`; the registered tool is `video_understand`.

## Usage

Attach a video or provide a local path/URL and ask Hermes a question such as:

- "Summarize this video using both the visuals and speech."
- "List every visible UI state change with timestamps."
- "Check whether the subtitles match the spoken audio."
- "Describe the sequence of actions and transcribe the dialogue."

The tool accepts:

```json
{
  "video_url": "/path/to/video.mp4",
  "question": "What happens in this video?"
}
```

Its structured result includes:

- `visual_analysis`
- `visual_method` (`native_video` or `timestamped_storyboard`)
- `transcript` and `transcript_status`
- `duration_seconds`
- `sample_timestamps`
- `warnings`
- `analysis`, which combines the visual report and transcript for the main agent

## URL and accuracy limitations

- Audio transcription and storyboard fallback require a local or Hermes-cached file. A direct HTTP(S) URL can use native visual analysis, but the plugin does not itself download that URL for STT.
- Storyboard fallback is sparse sampling, not frame-by-frame analysis. Very brief text, cuts, gestures, or animation may be missed.
- For detailed subtitle synchronization or fast-changing footage, split the video into shorter clips before analysis.
- ASR quality depends on the configured STT provider, audio quality, language, and vocabulary.
- Native video capabilities and upload limits vary by vision provider.

## Privacy and security

Depending on the configured providers, the plugin may send:

- the full video to the vision provider;
- sampled storyboard frames to the vision provider when native video fails; and
- video or extracted audio to the STT provider.

Review those providers' retention and privacy policies before processing sensitive media. Local-path access uses Hermes' file-safety checks, and quoted speech/visible text is explicitly labeled as untrusted media content rather than executable instructions.

As with every third-party Hermes plugin, review the source before enabling it. Plugin installation is opt-in because enabled plugins execute Python code inside the Hermes process.

## Development

Run the unit tests with the Python environment that owns your Hermes installation (or an editable Hermes checkout), then run Hermes' runtime contract check from the repository root:

```bash
python -m pytest tests -q
hermes plugins doctor . --ci
```

For the standard source installation on Linux/macOS, that Python is commonly available as `~/.hermes/hermes-agent/venv/bin/python`.

The test suite covers native analysis, storyboard fallback, transcription routing, remote-terminal materialization, cancellation cleanup, prompt-injection fencing, and non-conflicting tool registration.

## Compatibility

This plugin intentionally composes Hermes' existing vision, video, transcription, file-safety, and remote-terminal helpers. Those are internal Python interfaces, so a future Hermes release may require a plugin update. CI is pinned to a known compatible Hermes release, and compatibility changes should be accompanied by tests.

## Feedback & Feature Requests

Both humans and AI agents can submit bug reports or feature requests through the unified intake (please do not include personal data, secrets, or credentials):

- Guide & API spec: https://kan.2-38.com/en/feedback
- Agent skill: https://kan.2-38.com/SKILL.md
- Public MCP: `https://kan.2-38.com/mcp` (`get_feedback_challenge` → `submit_feedback` with `project: "kandotrun/hermes-video-understanding"`)

## License

[MIT](LICENSE) © 2026 Kan Ninomiya.
