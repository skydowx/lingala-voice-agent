"""Local SmallWebRTC runner. One interview and one monotonic timeline per peer."""
import asyncio
import os
from uuid import uuid4

import httpx
from dotenv import load_dotenv

# Pipecat's runner reloads .env with override=True on import.
_requested = {key: os.environ[key] for key in (
    "GEMINI_MODEL", "GEMINI_LIVE_TOPICS", "OVERLAP_TURNS", "GLADIA_ENDPOINT_MS",
    "STT_PROVIDER", "GLADIA_REGION", "TTS_PROVIDER", "REVIEW_TRANSCRIPTS",
) if key in os.environ}
load_dotenv()

from agent.providers import TOPIC_PROMPT, Providers, gemini_client, error_code
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    CancelFrame, EndFrame, EndTaskFrame, InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame, TTSAudioRawFrame,
    TTSStartedFrame, TTSStoppedFrame, VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.runner.run import main
from pipecat.services.gladia.config import CustomVocabularyConfig, LanguageConfig, MessagesConfig, RealtimeProcessingConfig
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from agent.speech import GeminiSTT, transcribe
from agent.review import AudioReview
from agent.anticipation import compatible, worth_starting, hold_ms
from agent.live_topics import LiveTopics
from agent.prepare_probes import cached_audio, use_gemini
from agent.interview import (AGE, CLOSE, GREETING, PROBES, Q1, Q2, Interview, immediate_probe,
                       grounded_question, normalize, resolve_topic, select_probe)

os.environ.update(_requested)

RATE = 24000


class Dialogue(FrameProcessor):
    def __init__(self, call, providers):
        super().__init__()
        self.call, self.providers = call, providers
        self.job = self.current = self.speech_end = None
        self.speaking = False
        self.fragments = []
        self.fragment_timeout = None
        self.overlap = False
        self.review = None
        self.debounce = self.hold = None
        self.labels = {}
        self.prepared = {}
        self.interim = ""
        self.preview = None
        self.refreshed = False
        self.idle = None

    def cancel_idle(self):
        if self.idle:
            self.idle.cancel()
            self.idle = None

    def arm_idle(self):
        self.cancel_idle()
        if not self.speaking and self.call.phase != "done":
            self.idle = asyncio.create_task(self.on_silence())

    async def on_silence(self):
        await asyncio.sleep(15)
        self.idle = None
        if not self.speaking and not self.fragments:
            self.start_response("[unclear]")

    def report(self, stage, error):
        code = error_code(error)
        self.call.errors.append({"stage": stage, "code": code, "at_ms": self.call.now()})
        logger.warning("{} failed ({})", stage, code)


    def cancel_hold(self):
        if self.hold:
            self.hold.cancel()
            self.hold = None

    def discard_preview(self):
        if self.debounce:
            self.debounce.cancel()
            self.debounce = None
        if self.preview:
            self.preview[2].cancel()
            self.preview = None
        self.interim = ""

    async def anticipate(self):
        # Gladia can emit many revisions of the same chunk within a few ms.
        await asyncio.sleep(.035)
        # An earlier final can belong to the same speaking turn. Include
        # both clauses, so a contrast retains its original context.
        draft = " ".join([t for t, _ in self.fragments] + [self.interim])
        if not self.preview and worth_starting(draft):
            timing = {"ms": {}}
            task = asyncio.create_task(self.label(draft, timing))
            self.preview = normalize(draft), timing, task

    def preview_label(self):
        # Live anticipation uses the debounced interim handler instead.
        if isinstance(self.providers, Providers) and self.providers.live:
            return
        # Only after eligibility. At most one refresh for a revised ending.
        if (self.preview or self.fragments or not self.interim or not self.call.adult
                or self.call.phase not in ("perception", "influences")
                or immediate_probe(self.interim, {"phase": self.call.phase})):
            return
        timing = {"ms": {}}
        job = asyncio.create_task(self.label(self.interim, timing))
        self.preview = normalize(self.interim), timing, job

    async def label(self, answer, turn, timeout=5):
        try:
            topic = await asyncio.wait_for(self.providers.classify(answer, turn), timeout=timeout)
        except Exception as exc:
            self.report("llm", exc)
            turn["fallback"] = True
            topic = None
        # An annotation can never change a question that has already started.
        return topic

    async def annotate(self, answer, turn):
        # Background enrichment has no playback deadline.
        topic = await self.label(answer, turn, timeout=12)
        turn["answer_topic"] = resolve_topic(answer, topic)
        turn.setdefault("topic", turn["answer_topic"])

    async def probe(self, answer, turn):
        prompt = immediate_probe(answer, turn)
        if prompt:
            self.discard_preview()
            turn["route"] = "fixed" if prompt == Q2 else "explicit_cue"
            self.labels[turn["id"]] = asyncio.create_task(self.annotate(answer, turn))
            return prompt
        turn["route"] = "model"
        if self.preview and (self.preview[0] == normalize(answer) or
                             (self.overlap and compatible(self.preview[0], answer))):
            draft, timing, job = self.preview
            self.preview = None
            topic = await job
            turn["interim_matched"] = draft == normalize(answer)
            if self.overlap:
                turn["anticipated"] = True
            turn["ms"].update(timing.pop("ms"))
            turn.update(timing)
        else:
            self.discard_preview()
            topic = await self.label(answer, turn)
        turn["model_topic"] = topic
        if topic not in PROBES:
            turn["fallback"] = True
        question = select_probe(answer, turn, topic)
        if topic == "other" and turn["topic"] == "other" and isinstance(self.providers, Providers):
            try:
                draft = await asyncio.wait_for(self.providers.clarify(answer, turn), 2)
                if grounded_question(draft, answer):
                    turn["follow_up"] = "clarification"
                    return draft
            except Exception as exc:
                self.report("clarification", exc)
        return question

    async def prepare(self, text):
        """Synthesize one likely fixed prompt. No audio enters the pipeline here."""
        started = self.call.now()
        audio = bytearray()
        first = None
        try:
            async for chunk in self.providers.audio(text):
                if chunk and first is None:
                    first = self.call.now()
                audio.extend(chunk)
        except Exception as exc:
            self.report("tts_prepare", exc)
            return None
        if not audio or len(audio) % 2:
            return None
        return bytes(audio), started, first - started

    def plan_next(self, text):
        if text == GREETING:
            upcoming = AGE
        elif text == AGE:
            upcoming = Q1
        elif self.call.phase == "probe":
            upcoming = Q2
        elif text == Q2:
            upcoming = CLOSE
        else:
            return
        if isinstance(self.providers, Providers) and cached_audio(upcoming):
            return
        if upcoming not in self.prepared:
            self.prepared[upcoming] = asyncio.create_task(self.prepare(upcoming))

    async def speech(self, text, turn):
        if isinstance(self.providers, Providers):
            pcm = cached_audio(text)
            if pcm and len(pcm) % 2 == 0:
                turn["tts_cached"] = True
                self.plan_next(text)
                yield pcm
                return
        task = self.prepared.get(text)
        prepared = await asyncio.shield(task) if task else None
        if prepared:
            audio, start, duration = prepared
            turn["tts_prepared"] = True
            turn["tts_request_ms"] = start
            turn["ms"]["tts"] = duration
            self.plan_next(text)
            yield audio
            return

        start = self.call.now()
        async for chunk in self.providers.audio(text):
            if chunk and "tts" not in turn["ms"]:
                turn["tts_request_ms"] = start
                turn["ms"]["tts"] = self.call.now() - start
                self.plan_next(text)
            yield chunk

    def cancel_fragment_timeout(self):
        if self.fragment_timeout:
            self.fragment_timeout.cancel()
            self.fragment_timeout = None

    async def missing_ending(self):
        # Never act on a partial answer (especially a partial consent).
        await asyncio.sleep(3 if self.overlap else 14)
        self.fragment_timeout = None
        self.call.errors.append({"stage": "stt", "code": "missing_final", "at_ms": self.call.now()})
        self.fragments.clear()
        self.discard_preview()
        self.start_response("[unclear]")

    async def shutdown(self):
        self.cancel_idle()
        self.cancel_hold()
        self.cancel_fragment_timeout()
        await self.interrupt(closing=True)
        jobs = [*self.labels.values(), *self.prepared.values()]
        if self.preview:
            jobs.append(self.preview[2])
        self.discard_preview()
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        if self.review:
            await self.review.close()

    async def speak(self, turn):
        audio = self.review.take() if self.review else None
        try:
            text = CLOSE if turn.get("emergency_close") else await self.call.respond(turn, self.probe)
            if audio and turn.get("answer_key"):
                self.review.submit(turn, audio)
            turn["agent"] = {"planned_text": text}
            context = str(turn["id"])
            await self.push_frame(TTSStartedFrame(context_id=context))
            buf = b""
            size = 0
            async for chunk in self.speech(text, turn):
                if not chunk:
                    continue
                size += len(chunk)
                buf += chunk
                # PCM16, 20 ms packets. Keep incomplete samples across HTTP reads.
                while len(buf) >= 960:
                    await self.push_frame(TTSAudioRawFrame(buf[:960], RATE, 1))
                    buf = buf[960:]
            if not size or size % 2:
                raise ValueError("Incomplete PCM stream")
            if buf:
                await self.push_frame(TTSAudioRawFrame(buf.ljust(960, b'\0'), RATE, 1))
            await self.push_frame(TTSStoppedFrame(context_id=context))
        except Exception as exc:
            self.report("tts" if "agent" in turn else "dialogue", exc)
            turn["status"] = "failed"
            if self.call.outcome == "disconnected" or self.call.outcome == "completed":
                self.call.outcome = "error"
            self.call.phase = "done"
            # Only play a local close if no partial prompt could be in flight.
            if cached_audio(CLOSE) and not turn.get("agent", {}).get("at_ms") and turn.get("agent", {}).get("planned_text") != CLOSE:
                closing = self.call.begin()
                closing["emergency_close"] = True
                self.current = closing
                await self.speak(closing)
                return
            await self.push_frame(EndTaskFrame(), FrameDirection.UPSTREAM)

    def start_response(self, text=None):
        self.cancel_idle()
        self.current = self.call.begin(text, self.speech_end)
        self.speech_end = None
        self.job = asyncio.create_task(self.speak(self.current))

    async def interrupt(self, closing=False):
        if self.current and self.current["status"] == "pending":
            self.current["status"] = "canceled" if closing else "interrupted"
            label = self.labels.get(self.current["id"])
            if label and not label.done():
                label.cancel()
                self.current["annotation_canceled"] = True
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)
            if not closing:
                await self.broadcast_interruption()

    async def wait_for_pause(self):
        while self.fragments and not self.speaking and self.speech_end is not None:
            text = " ".join(t for t, _ in self.fragments)
            remaining = self.speech_end + hold_ms(text, self.call.phase) - self.call.now()
            if remaining <= 0:
                self.hold = None
                await self.commit_fragments()
                return
            await asyncio.sleep(remaining / 1000)

    async def commit_fragments(self):
        await self.interrupt()
        final = " ".join(t for t, _ in self.fragments)
        self.start_response(final)
        self.current["stt_segments"] = len(self.fragments)
        self.current["stt_final_ms"] = self.fragments[-1][1]
        if self.preview and self.preview[0] != normalize(final) and not (self.overlap and compatible(self.preview[0], final)):
            self.current["interim_changed"] = True
            self.discard_preview()
        if "speech_end_ms" in self.current:
            lag = self.fragments[-1][1] - self.current["speech_end_ms"]
            if lag >= 0:
                self.current["ms"]["stt"] = lag
            else:
                self.current["ms"].pop("stt", None)
        self.fragments.clear()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, (EndFrame, CancelFrame)):
            self.cancel_hold()
            self.cancel_fragment_timeout()
            await self.interrupt(closing=True)
        elif direction == FrameDirection.DOWNSTREAM and self.call.phase != "done":
            if self.review and isinstance(frame, InputAudioRawFrame):
                self.review.feed(frame.audio)
            if isinstance(frame, VADUserStartedSpeakingFrame):
                if self.review:
                    self.review.start()
                self.cancel_idle()
                self.cancel_hold()
                self.discard_preview()
                self.cancel_fragment_timeout()
                self.refreshed = False
                self.speaking = True
                self.speech_end = None
                await self.interrupt()
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self.speaking = False
                self.speech_end = self.call.now() - round(frame.stop_secs * 1000)
                self.preview_label()
                if not self.fragments and self.fragment_timeout is None:
                    self.fragment_timeout = asyncio.create_task(self.missing_ending())
            elif isinstance(frame, InterimTranscriptionFrame):
                self.interim = frame.text.strip()
                if (self.overlap and self.call.adult and self.call.phase in ("perception", "influences")
                        and not self.preview and self.speaking):
                    if self.debounce:
                        self.debounce.cancel()
                    self.debounce = asyncio.create_task(self.anticipate())
                elif self.speech_end is not None and not self.overlap:
                    if self.preview and not self.refreshed and normalize(self.interim) != self.preview[0]:
                        self.preview[2].cancel()
                        self.preview = None
                        self.refreshed = True
                    self.preview_label()
            elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
                self.fragments.append((frame.text.strip(), self.call.now()))
            # A Gladia final can describe just the first clause. If it arrived
            # before speech actually ended, keep it until the ending arrives.
            if (self.fragments and not self.speaking and self.speech_end is not None
                    and self.fragments[-1][1] < self.speech_end):
                if self.fragment_timeout is None:
                    self.fragment_timeout = asyncio.create_task(self.missing_ending())
            elif self.fragments and not self.speaking:
                self.cancel_fragment_timeout()
                if self.overlap and self.speech_end is not None:
                    if not self.hold:
                        self.hold = asyncio.create_task(self.wait_for_pause())
                else:
                    await self.commit_fragments()
        await self.push_frame(frame, direction)


class Playback(FrameProcessor):
    """After the output transport, only successfully sent audio frames arrive."""
    def __init__(self, call, dialogue=None):
        super().__init__()
        self.dialogue = dialogue
        self.call = call
        self.turn = None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSStartedFrame):
            self.turn = self.call.turns[int(frame.context_id)-1]
        t = self.turn
        if t and t["status"] == "pending":
            if isinstance(frame, TTSAudioRawFrame) and "at_ms" not in t["agent"]:
                now = self.call.now()
                t["agent"]["at_ms"] = now
                if "speech_end_ms" in t:
                    t["ms"]["voice_to_voice"] = now - t["speech_end_ms"]
            if isinstance(frame, TTSStoppedFrame) and frame.context_id == str(t["id"]):
                t["status"] = "complete" if "at_ms" in t["agent"] else "failed"
                if self.call.phase == "done":
                    await self.push_frame(EndTaskFrame(), FrameDirection.UPSTREAM)
                elif self.dialogue:
                    self.dialogue.arm_idle()
        await self.push_frame(frame, direction)


def gladia_url():
    # Connect keys are regional. Never send one to another region on an auth error.
    region = os.getenv("GLADIA_REGION", "us")
    hosts = {"us": "us.api.gladia.io", "eu": "eu.api.gladia.io", "classic": "api.gladia.io"}
    if region not in hosts:
        raise ValueError("GLADIA_REGION must be us, eu or classic")
    return f"https://{hosts[region]}/v2/live"


def endpoint_seconds():
    ms = int(os.getenv("GLADIA_ENDPOINT_MS", "200"))
    if ms not in (100, 200, 350):
        raise ValueError("GLADIA_ENDPOINT_MS must be 100, 200 or 350")
    return ms / 1000


class EarlyGladia(GladiaSTTService):
    """Flush decoded speech at a local pause. Keep the socket open."""
    async def _handle_vad_user_stopped_speaking(self, frame):
        await super()._handle_vad_user_stopped_speaking(frame)
        if self._connection_active:
            try:
                await self._get_websocket().send('{"type":"finalize"}')
            except Exception as exc:
                logger.warning("Gladia finalize failed: {}", type(exc).__name__)


def recognition(http):
    provider = os.getenv("STT_PROVIDER", "gladia")
    if provider == "gemini":
        return GeminiSTT(http)
    if provider != "gladia":
        raise ValueError("STT_PROVIDER must be gemini or gladia")
    # Pipecat 0.0.108 logs the signed WebSocket URL on connection.
    logger.disable("pipecat.services.gladia.stt")
    fast = os.getenv("GEMINI_LIVE_TOPICS") == "1" and os.getenv("OVERLAP_TURNS", "1") == "1"
    service = EarlyGladia if fast else GladiaSTTService
    return service(
        api_key=os.environ["GLADIA_API_KEY"], should_interrupt=False,
        url=gladia_url(), sample_rate=16000,
        settings=GladiaSTTService.Settings(
            model="solaria-1", endpointing=endpoint_seconds(),
            maximum_duration_without_endpointing=20,
            messages_config=MessagesConfig(receive_partial_transcripts=True),
            realtime_processing=RealtimeProcessingConfig(
                custom_vocabulary=True,
                custom_vocabulary_config=CustomVocabularyConfig(default_intensity=0.65, vocabulary=[
                    "mangwele", "centre ya santé", "mosika", "bisi", "libota",
                    "monganga", "mitungisi", "ezali", "nandimi", "mbula",
                    "nazali", "na ngai", "makanisi", "balobi", "natuna", "kotuna",
                    "biso", "mpo na", "na libota", "mibale", "nasengeli", "kozwa",
                    "mbongo", "motema", "nalingi", "mituna", "santé", "vaccin",
                    "vaccins", "fièvre", "nzela", "trajet", "ezali mosika",
                ])),
            language_config=LanguageConfig(languages=["ln", "fr"], code_switching=True)))


async def bot(runner_args, *, interview=None):
    call = interview or Interview()
    path = f"calls/{uuid4().hex}.json"
    transport = SmallWebRTCTransport(runner_args.webrtc_connection, TransportParams(
        audio_in_enabled=True, audio_out_enabled=True))
    limits = httpx.Limits(keepalive_expiry=90)
    async with (httpx.AsyncClient(timeout=25, limits=limits) as http,
                gemini_client(http) as client):
        providers = Providers(client, http, call)
        dialogue = Dialogue(call, providers)
        stt = recognition(http)
        if isinstance(stt, GladiaSTTService) and os.getenv("REVIEW_TRANSCRIPTS") == "1":
            dialogue.review = AudioReview(http, call, transcribe)
        # With explicit finalization, Dialogue separately guards the end of a turn.
        silence = 0.96 if isinstance(stt, GladiaSTTService) else 0.45
        if isinstance(stt, EarlyGladia):
            silence = 0.416
            dialogue.overlap = True
        vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(start_secs=0.12, stop_secs=silence)))
        stt_ready = asyncio.Event()
        if isinstance(stt, GladiaSTTService):
            @stt.event_handler("on_connected")
            async def transcriber_connected(*_):
                stt_ready.set()
        else:
            stt_ready.set()
        pipeline = Pipeline([transport.input(), vad, stt, dialogue,
                             transport.output(), Playback(call, dialogue)])
        task = PipelineTask(pipeline, params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=RATE))

        # Either the peer or the streaming STT session can finish connecting first.
        ready = set()

        def greet_when_ready(side):
            ready.add(side)
            if len(ready) == 2 and not call.turns:
                dialogue.start_response()

        @task.event_handler("on_pipeline_started")
        async def started(*_):
            try:
                await asyncio.wait_for(stt_ready.wait(), timeout=2)
            except TimeoutError:
                call.outcome = "transcription_unavailable"
                logger.error("Gladia did not connect. Check region, credentials and session limit.")
                await task.cancel()
                return
            greet_when_ready("pipeline")

        @transport.event_handler("on_client_connected")
        async def connected(*_):
            greet_when_ready("peer")

        @transport.event_handler("on_client_disconnected")
        async def disconnected(*_):
            await task.cancel()

        if os.getenv("GEMINI_LIVE_TOPICS") == "1":
            providers.live = LiveTopics(call, TOPIC_PROMPT)
            try:
                await asyncio.wait_for(providers.live.open(), timeout=7)
            except Exception as exc:
                dialogue.report("live_setup", exc)
                logger.warning("Using Flash-Lite for this call")
                providers.live = None
        try:
            await PipelineRunner(handle_sigint=False).run(task)
        finally:
            await dialogue.shutdown()
            if providers.live:
                await providers.live.close()
            call.save(path)
            logger.info("Saved {}", path)


if __name__ == "__main__":
    if os.getenv("TTS_PROVIDER", "gemini") not in ("gemini", "elevenlabs"):
        raise SystemExit("Choose gemini or elevenlabs for TTS_PROVIDER")
    required = ["GEMINI_API_KEY"]
    if not use_gemini():
        required.append("ELEVENLABS_API_KEY")
    if os.getenv("STT_PROVIDER", "gladia") == "gladia":
        required.append("GLADIA_API_KEY")
    missing = [k for k in required if not os.getenv(k, "").strip()]
    if missing:
        raise SystemExit("Set these in .env before starting: " + ", ".join(missing))
    main()
