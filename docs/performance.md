# What the caller waits for

In [this local WebRTC call](../sample/interview.json), the caller interrupted a question about concerns and switched to French to explain that travel was the problem. Playback went quiet in 518 ms. The travel question started 847 ms after the corrected answer ended.

| Stage | Samples | P50 | P95 |
| --- | ---: | ---: | ---: |
| Gladia transcription | 6 | 728 ms | 860 ms |
| Gemini topic label | 3 | 586 ms | 640 ms |
| Gemini speech | 5 | 2,466 ms | 4,392 ms |
| Voice to voice | 6 | 906 ms | 1,226 ms |

The median of the middle pair was 936 ms. The JSON uses nearest rank for percentiles, so P50 takes the lower middle value. P95 is the maximum with so few samples. The interrupted question stays in the transcript and is excluded from the summary.

## Why the times overlap

Gladia gets streaming audio. The sample used a 320 ms silence threshold. The current version asks for a final transcript after 416 ms to avoid splitting words. The agent waits at least 800 ms from the estimated end of speech, with longer waits for screening or fragments. A short correction or brief opening phrase can take 1,300 ms. Resuming speech cancels the pending reply.

In a follow-up test, a synthetic caller paused for about 0.7 seconds during a correction and nearly a second before switching languages. The agent kept both answers intact and stopped its interrupted question in about 510 ms. Median server latency was 980.5 ms across six completed turns with cached speech. The median gap between voices on the recorded audio tracks was about 1.21 seconds, including transport and playback. One background topic request timed out after playback had started. The agent used the explicit topic cue.

STT ends when the final text arrives. LLM time runs from the request to the first output token. Simple cues can trigger a reply while the label runs in the background. TTS ends at the first audio bytes. Gemini returns a complete clip. The agent can prepare the next fixed question while speaking.

Voice to voice runs from the estimated end of speech to the first outgoing frame. Browser buffering and leading silence add time before you hear it. The greeting counts toward TTS only. Three follow-ups in this call used prepared files and didn't issue new synthesis requests.

## Try it yourself

To prepare the three follow-ups used here, run `docker compose run --rm --no-deps interview python -m agent.prepare_probes --demo`. Omit `--demo` for all eight standard follow-ups. Use `--include-script` for those eight plus the core lines and local close. This spends quota. With a fully warm cache you may see zero live TTS samples. New prompts still need an available provider.

For a paid synthetic call run `python -m benchmarks.live_check` from a configured virtual environment. It saves both tracks under `calls/`. The saved example reused synthetic caller clips from an earlier ElevenLabs run. New caller clips use Gemini and may sound different.

## Earlier timing experiment

Run `python3 -m benchmarks.score_overlap` to check the [saved trials](../benchmarks/results/overlap/). Four mixed-language recordings played four times each. Overlapping Gemini Live with Gladia reduced the median from 1,960.5 to 848 ms. All 16 questions matched the expected topic, 10 started within a second and the slowest took 3,601 ms. All four extra pause and correction tests passed. These runs used cached ElevenLabs follow-ups. They test topic choice and timing. Fluency needs separate evaluation.
