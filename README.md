# tone-detector

Audio tone sequence detector that listens on a microphone, matches a trained frequency pattern, and fires configurable alerts — built for monitoring an alarm chime in another room.

## Why

The server room has a chime that signals specific events, but there's no way to hear it from the rest of the house. Rather than running a camera or proprietary sensor, this listens on a cheap USB mic, extracts tone fingerprints via FFT, and sends a Mattermost notification when the sequence is detected — along with a timestamped recording of the event.

## How it works

1. **Train**: record or supply an example WAV, detect tone events via windowed FFT, select the subsequence that forms the target signature, save a `profile.json`.
2. **Detect**: continuous microphone monitoring; each 50ms chunk is FFT'd to find the dominant frequency; a state machine matches the tone sequence with gap-timeout reset; on match, fires all registered alert handlers and saves a pre/post-roll WAV clip.

The sequence matcher ignores unrelated tones between target tones and only resets on gap timeout, making it robust against chimes that include "filler" notes.

## Modes

```bash
# List available audio input devices
python tone_detector.py list-devices

# Build a profile from an existing recording
python tone_detector.py train --file example.wav --profile chime.json

# Build a profile from live microphone input (15s recording)
python tone_detector.py train --profile chime.json --device 0

# Run continuous detection
python tone_detector.py detect --profile chime.json \
    --log-file detections.log \
    --mattermost-url https://chat.example.com \
    --mattermost-token $BOT_TOKEN \
    --mattermost-channel-id abc123
```

## Alert handlers

Two built-in handlers — `FileLogHandler` (appends timestamped lines to a log file) and `MattermostHandler` (posts to a channel via the REST API). Both are wired in `register_handlers()` at the bottom of the script. Adding a new handler is a one-function addition.

Environment variable alternatives to CLI flags: `MATTERMOST_URL`, `MATTERMOST_BOT_TOKEN`, `MATTERMOST_CHANNEL_ID`.

## Profile format

```json
{
  "name": "chime",
  "tones": [
    {"freq_hz": 2240.0, "min_duration_ms": 200, "tolerance_pct": 7.0},
    {"freq_hz": 1860.0, "min_duration_ms": 175, "tolerance_pct": 7.0},
    {"freq_hz": 2000.0, "min_duration_ms": 100, "tolerance_pct": 7.0},
    {"freq_hz": 2240.0, "min_duration_ms": 100, "tolerance_pct": 7.0}
  ],
  "max_gap_ms": 1000
}
```

## Install

```bash
pip install sounddevice numpy requests
```

Requires ALSA or PortAudio on Linux (`apt install portaudio19-dev`).

## Deployment

Runs as a systemd service (`argus.service`) on a dedicated Debian LXC with USB microphone passthrough via ALSA cgroup device allow-listing and `/dev/snd` bind-mount. No inbound network exposure needed — outbound-only to Mattermost.
