# Local transcription API

The tray app serves an OpenAI-compatible API on `127.0.0.1:7770` by default.
Set `api_port` to change the port or `api_enabled = false` to disable it.
Set `api_token` to require `Authorization: Bearer <token>` for transcription.
Open the Voclaude window's API tab for the address and copyable examples.

## Command line

```text
voclaude transcribe meeting.mp4
voclaude transcribe --json a.wav b.m4a
voclaude transcribe --verbose-json lecture.mkv
```

The client sends local paths to the running tray app and prints results to
stdout. It exits with 1 if any file failed and 2 for usage errors. Use
`--port N` to override the port.

## HTTP

Set the OpenAI client's base URL to `http://127.0.0.1:7770/v1`.

`POST /v1/audio/transcriptions` accepts a multipart `file` part, a JSON
object with a local `path`, or a raw audio body with an optional
`X-Filename` header for the extension. `POST /transcribe` is an alias.

```text
curl -F file=@clip.wav http://127.0.0.1:7770/v1/audio/transcriptions
```

The tray decodes supported formats with Symphonia and tries `ffmpeg` on
`PATH` if decoding fails. Long files use pause-based chunks of up to 90 s.
The API shares the inference worker with dictation.

| Option | Values and behavior |
|---|---|
| `response_format` | `json` (default, includes text and duration), `text`, or `verbose_json` (includes per-chunk timestamps). Also accepts a query parameter. |
| `path` | Local path in a JSON body or query parameter. |
| `history` | Defaults to true. Use `history=false` in the query, JSON body or multipart form, or send `X-Voclaude-History: false`, to skip the Dictations entry and unsure-word log. |

`GET /health` (also `GET /`) reports the model, version and configured GPU
preference. `GET /v1/models` lists the configured model.

Errors use `{"error":{"message":"..."}}`. Common codes are 400 for bad input,
401 for a missing or invalid token, 413 for a body over 2 GiB, 415 for an
undecodable file, 500 for inference failure, 503 during shutdown, and 504
when a chunk times out.
