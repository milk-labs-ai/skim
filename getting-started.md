# Getting started

Get your first transcript in about two minutes.

## 1. Subscribe

Open the pricing tab and pick a plan. **BASIC is free** and includes 60 credits a month: 1 hour of audio with Skim, or 30 minutes with One Percent.

RapidAPI then shows your key in the `X-RapidAPI-Key` header on the endpoints tab. The examples below read it from an environment variable:

```bash
export RAPIDAPI_KEY="your key"
```

## 2. Transcribe a sample

This uses a public 11-second clip, so you can paste it as is:

```bash
curl -X POST "https://skim-transcription.p.rapidapi.com/v1/transcribe" \
  -H "X-RapidAPI-Key: $RAPIDAPI_KEY" \
  -H "X-RapidAPI-Host: skim-transcription.p.rapidapi.com" \
  -H "Content-Type: application/json" \
  -d '{"audio_url": "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav", "model": "one-percent"}'
```

You get back:

```json
{
  "model": "one-percent",
  "mode": "verbatim",
  "language": "en",
  "duration_seconds": 11.0,
  "text": "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
  "segments": [
    {"start": 0.0, "end": 11.0, "text": "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}
  ]
}
```

The first request after a quiet period usually takes 5 to 30 seconds while a GPU starts, and sometimes longer. Set your client's timeout to 180 seconds.

## 3. Send your own file

Uploads can be up to 50 MB: WAV, FLAC, MP3, M4A, OGG, WebM or MP4.

**curl**

```bash
curl -X POST "https://skim-transcription.p.rapidapi.com/v1/transcribe" \
  -H "X-RapidAPI-Key: $RAPIDAPI_KEY" \
  -H "X-RapidAPI-Host: skim-transcription.p.rapidapi.com" \
  -F "file=@meeting.mp3" \
  -F "model=one-percent"
```

**Python**

```python
import os
import requests

with open("meeting.mp3", "rb") as audio:
    resp = requests.post(
        "https://skim-transcription.p.rapidapi.com/v1/transcribe",
        headers={
            "X-RapidAPI-Key": os.environ["RAPIDAPI_KEY"],
            "X-RapidAPI-Host": "skim-transcription.p.rapidapi.com",
        },
        files={"file": audio},
        data={"model": "skim"},
        timeout=180,
    )
resp.raise_for_status()
result = resp.json()
print(result["text"])
for word in result["words"]:
    print(word["start"], word["end"], word["text"])
```

**JavaScript (Node 20 or later)**

```javascript
import { openAsBlob } from "node:fs";

const form = new FormData();
form.append("file", await openAsBlob("meeting.mp3"), "meeting.mp3");
form.append("model", "one-percent");
form.append("mode", "clean");

const resp = await fetch("https://skim-transcription.p.rapidapi.com/v1/transcribe", {
  method: "POST",
  headers: {
    "X-RapidAPI-Key": process.env.RAPIDAPI_KEY,
    "X-RapidAPI-Host": "skim-transcription.p.rapidapi.com",
  },
  body: form,
});
if (!resp.ok) throw new Error(await resp.text());
console.log((await resp.json()).text);
```

Call the API from your server, not from a web page, so visitors can't see your key.

## Pick a model

| | One Percent | Skim |
| --- | --- | --- |
| `model` | `one-percent` | `skim` (default) |
| Best for | Accuracy | Word timings, lowest price |
| Average word error rate | 4.39% | 5.08% |
| Timestamps | Segments | Words and segments |
| Clean mode | Yes | No |
| Credits per started minute | 2 | 1 |

## Options

| Field | Values |
| --- | --- |
| `mode` | `verbatim` (default), or `clean` to drop fillers and repeated words (One Percent only) |
| `timestamps` | `words` (Skim only), `segments`, `none` |
| `format` | `json` (default), `text`, `srt`, `vtt` |

## Long recordings

One request handles up to 60 minutes of audio. For anything up to 4 hours, start a job with a link to the file:

```bash
curl -X POST "https://skim-transcription.p.rapidapi.com/v1/jobs" \
  -H "X-RapidAPI-Key: $RAPIDAPI_KEY" \
  -H "X-RapidAPI-Host: skim-transcription.p.rapidapi.com" \
  -H "Content-Type: application/json" \
  -d '{"audio_url": "https://example.com/podcast.mp3", "model": "one-percent"}'
```

It returns a `job_id`. Check on it until `status` is `completed` or `failed`:

```bash
curl "https://skim-transcription.p.rapidapi.com/v1/jobs/JOB_ID" \
  -H "X-RapidAPI-Key: $RAPIDAPI_KEY" \
  -H "X-RapidAPI-Host: skim-transcription.p.rapidapi.com"
```

Checking costs no credits. The job is charged once, the first time you read the finished transcript. Transcripts are kept for 24 hours. Add a `webhook_url` to be told when the job ends.

## If something goes wrong

Errors from the API look like `{"error": {"code": "...", "message": "..."}}` and cost no credits.

| Status | What to do |
| --- | --- |
| 400 | Check the option named in `message`, or that the link opens without a login |
| 413 | The file is over 50 MB or the audio is too long. Send a link, or use a job |
| 415 | The file couldn't be read as audio. Try WAV or MP3 |
| 422 | No clear speech was found |
| 429 | You've reached your plan's limit. Wait, or move up a plan |

## Help

Email support@milklabs.dev. Privacy policy: https://milklabs.dev/privacy
