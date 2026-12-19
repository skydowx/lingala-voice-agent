# Lingala voice interviewer

A short, voluntary interview about vaccines. The agent asks for consent, checks that the caller is at least 18 and asks two open questions in Lingala. You can mix in French, interrupt a follow-up or say “stop” to leave.

**[Download the walkthrough (MP4, 3 min 14 sec)](https://github.com/skydowx/lingala-voice-agent/releases/download/v1.0.0/Walkthrough.mp4)** · [Release notes](https://github.com/skydowx/lingala-voice-agent/releases/tag/v1.0.0)

The synthetic caller interrupts at 1:08. Listen for how the agent handles the correction and changes its next question.

[Read a complete call](sample/interview.json) · [See how the timing works](docs/performance.md) · [Try the demo script](docs/walkthrough.md)

## Run it locally

Use Python 3.11 through Docker Compose on Linux. On Docker Desktop, enable host networking. You'll need internet access, a [Gladia key](https://us.app.gladia.io/) and a [Gemini key](https://aistudio.google.com/apikey). Use fictional answers. The providers receive audio or text and may charge for use.

1. Run `cp .env.example .env`. Add both keys. Set `GLADIA_REGION` to match your account (`us`, `eu` or `classic`).
2. Run `docker compose up --build`.
3. Open [Pipecat's browser client](http://127.0.0.1:7860/client/). Wear headphones, allow microphone access and connect.
4. Let the greeting finish. Try “Nandimi” for consent and “J’ai 24 ans” for age. Then answer in your own words.
5. Read the record in `calls/`. Run `docker compose down` when you're done.

Each fresh call uses synthesis quota. For the sample scenario you can [prepare three questions](docs/performance.md#try-it-yourself) before the call.

To run without Docker, create a Python 3.11 virtual environment, install `requirements.txt` and run `python bot.py --host 127.0.0.1`.

## Check it without keys

Run `python3 -m unittest -q` for the interview rules. For all checks, including a Pipecat replay that interrupts real audio queues with silent test audio, use the following commands.

```sh
docker build -t interview-test .
docker run --rm --network none interview-test python -m tests
```

## How it works

```mermaid
flowchart LR
  A[Browser] --> B[Pipecat and Silero]
  B --> C[Gladia transcription]
  C --> D[Python interview]
  D <-->|Topic| E[Gemini]
  D --> F[Speech synthesis]
  F --> A
  F --> G[Call record]
```

- [Interview rules](agent/interview.py) handle screening, withdrawal and corrections. The model never decides eligibility. Declined, underage and withdrawn calls omit transcripts and answers.
- [Audio pipeline](bot.py) stops playback on speech onset. Gemini Live can start on partial text after screening. The final transcript determines what the caller hears. A changed answer can trigger a fresh lookup.
- [Providers](agent/providers.py) use a small set of neutral questions. A repeated topic gets a different question. For unclear topics Gemini can suggest a clarification quoting the caller. Python checks the wording. Flash-Lite handles classification if Live can't connect.

Gemini also voices the questions. To use ElevenLabs, set `TTS_PROVIDER=elevenlabs` and add its key. If you hit a limit, check provider quota before retrying. A Gladia authentication error can mean a region mismatch.

For a second transcript, set `REVIEW_TRANSCRIPTS=1` with Gladia. This sends eligible answer audio to Gemini in the background and may use extra quota. The record flags disagreements in `second_pass`. The live dialogue still uses Gladia. This option is off by default.

The [sample](sample/interview.json) uses synthetic voices and live services. It includes an interruption, a correction and five live synthesis requests. Recognition can merge or mishear words. The raw transcript preserves those errors. This is a demo and still needs a fluent speaker's review.
