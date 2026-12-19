"""Interview rules and the call record. Independent of transport and providers."""
import json
import re
import math
from pathlib import Path
from time import monotonic

GREETING = ("Mbote! Nazali mosungi ya ordinatɛrɛ. Tolingi koyeba makanisi na yo na ntina ya mangwele. "
            "Tokokoma mpe kobomba biyano na yo. Okoki kotika na ntango nyonso. Ondimi kosolola na ngai?")
AGE = "Ozali na mbula zomi na mwambe to koleka?"
Q1 = "Ntango oyoki liloba mangwele, nini eyaka na makanisi na yo?"
Q2 = "Nini esali ete ozala na makanisi wana mpo na mangwele?"
CLOSE = "Matɔndi mingi mpo na ntango na yo. Lekisá mokolo malamu!"

PROBES = {
    "travel": "Nzela ya kokende na centre ya santé ezali ndenge nini mpo na yo?",
    "family": "Libota na yo elobaka nini mpo na mangwele?",
    "concern": "Okoki koyebisa ngai makambo mosusu mpo na mitungisi yango?",
    "trust": "Nini esalaka ete otya motema na nsango ya mangwele?",
    "cost": "Okoki koyebisa ngai makambo mosusu mpo na mbongo yango?",
    "experience": "Okoki koyebisa ngai ndenge likambo yango elekaki?",
    "information": "Oyokaki nsango yango wapi?",
    "other": "Okoki koyebisa ngai makambo mosusu na ntina na yango?",
}
SECOND_PROBES = {
    "family": "Makanisi ya libota na yo esalaka nini na ekateli na yo?",
    "travel": "Ndenge ya kokende kuna esalaka nini na ekateli na yo?",
    "concern": "Nini esalaka ete omitungisa ndenge wana?",
    "cost": "Mbongo yango esalaka nini na ekateli na yo?",
    "trust": "Nini esalisaka yo oyeba soki nsango ezali ya solo?",
    "experience": "Likambo yango ebongolaki makanisi na yo ndenge nini?",
    "information": "Nsango yango esalaki nini na makanisi na yo?",
}
YES = {"ɛɛ", "ee", "ɛ", "iyo", "oui"}
CONSENT_YES = YES | {"oui je consens", "nandimi", "oui nandimi"}
AGE_YES = YES | {"oui je suis majeur", "oui je suis majeure", "oui j ai plus de 18 ans"}
NO = {"te", "non", "non merci", "naboyi", "nandimi te", "ɛɛ te"}
STOP = {"stop", "arrête", "arrêtez", "tika", "tokata", "natiki", "on arrête",
        "je veux arrêter", "je ne veux plus continuer", "nalingi kotika"}
METRICS = ("stt", "llm", "tts", "voice_to_voice")


def valid_question(text):
    """Reject multi-sentence replies before they reach speech synthesis."""
    return (2 <= len(text.split()) <= 15 and len(text) <= 150
            and re.fullmatch(r"[^.!?…\r\n]+\?", text) is not None)


def grounded_question(question, answer):
    # Accept only a short, verbatim quotation inside a fixed neutral question.
    match = re.fullmatch(r"Ntango olobi «([^«»]+)», olingi koloba nini\?", question)
    if not match or not valid_question(question):
        return False
    phrase = match[1]
    words = phrase.split()
    return (2 <= len(words) <= 5 and len(phrase) <= 48
            and all(w.isalpha() and w.islower() for w in words)
            and re.search(r"\b" + re.escape(phrase) + r"\b", answer) is not None
            and not set(words) & (QUALIFIERS | STOP))


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def starts_correction(text):
    return normalize(text).startswith((
        "non ", "te ", "pardon ", "je voulais dire ", "nalobi ",
        "je me corrige ", "je veux dire ", "excusez moi je voulais ",
    ))


def topic_cues(answer):
    words = set(normalize(answer).split())
    cues = {
        "travel": {"bisi", "bus", "trajet", "mosika", "transport", "distance"},
        "family": {"libota", "famille"},
        "concern": {"mitungisi", "inquiétude", "peur"},
        "cost": {"mbongo", "argent", "prix", "coût", "cher"},
    }
    return [topic for topic, terms in cues.items() if words & terms]


QUALIFIERS = {"non", "ne", "pas", "te", "mais", "kasi", "sauf", "sans", "soki", "jamais", "plus", "aucun", "ni", "plutôt"}


def immediate_probe(answer, turn):
    """Only commit to narrow, affirmative cues. Leave nuance to the model."""
    if turn.get("answer_key", turn["phase"]) == "probe" and "corrects" not in turn:
        return Q2
    text = normalize(answer)
    if "corrects" in turn:
        text = text.removeprefix("non ").removeprefix("te ")
    if set(text.split()) & QUALIFIERS:
        return None
    cues = topic_cues(text)
    if len(cues) == 1 and len(text.split()) <= 12:
        return select_probe(answer, turn, cues[0])
    return None


def resolve_topic(answer, prediction=None):
    """Use explicit cues if inference fails or infers a price from transport."""
    matches = topic_cues(answer)
    if set(normalize(answer).split()) & QUALIFIERS:
        # A single keyword may be the issue the caller explicitly ruled out.
        return prediction if prediction in PROBES else "other"
    if prediction == "cost" and "travel" in matches and "cost" not in matches:
        prediction = "travel"
    if prediction not in PROBES or prediction == "other":
        prediction = matches[0] if len(matches) == 1 else "other"
    return prediction


def select_probe(answer, turn, prediction=None):
    prediction = resolve_topic(answer, prediction)
    turn["topic"] = prediction
    if turn.get("answer_key", turn["phase"]) == "probe" and "corrects" not in turn:
        return Q2
    return PROBES[prediction]


def decision(text, age):
    if text in NO:
        return False
    if text in (AGE_YES if age else CONSENT_YES):
        return True
    if age:
        m = re.fullmatch(r"(?:(?:oui j ai|nazali na mbula|j ai|mbula) )?(\d{1,3})(?: ans)?", text)
        if m and int(m[1]) <= 120:
            return int(m[1]) >= 18
    return None


def summary(turns):
    result = {}
    for stage in METRICS:
        values = sorted(t["ms"][stage] for t in turns if stage in t["ms"]
                        and t["status"] == "complete")
        if values:
            result[stage] = {"n": len(values), **{
                f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95)}}
        else:
            result[stage] = {"n": 0, "p50": None, "p95": None}
    return result


class Interview:
    def __init__(self, clock=monotonic, source="live"):
        self.clock, self.start = clock, clock()
        self.source = source
        self.phase = "consent"
        self.outcome = "disconnected"
        self.consent = self.adult = None
        self.retry = False
        self.turns = []
        self.answers = {}
        self.errors = []
        self.unclear = 0

    def now(self):
        return round((self.clock() - self.start) * 1000)

    def begin(self, text=None, speech_end=None):
        turn = dict(id=len(self.turns)+1, phase=self.phase, status="pending", ms={})
        if text is not None:
            turn["caller"] = {"at_ms": self.now(), "text": text}
            if speech_end is not None:
                turn["speech_end_ms"] = speech_end
                turn["ms"]["stt"] = self.now() - speech_end
        self.turns.append(turn)
        return turn

    def finish(self, reason):
        self.phase, self.outcome = "done", reason
        return CLOSE

    async def respond(self, turn, generate):
        if "caller" not in turn:
            return GREETING
        raw = turn["caller"]["text"]
        if raw == "[unclear]":
            turn["stt_unclear"] = True
            turn["ms"].pop("stt", None)
        text = normalize(raw)
        if any(re.search(r"\b" + phrase + r"\b", text) for phrase in STOP):
            return self.finish("withdrawn")
        if self.phase in ("consent", "age"):
            value = decision(text, self.phase == "age")
            if value is not False and len(self.turns) > 1 and self.turns[-2]["status"] == "interrupted":
                # Never infer agreement from speech over an unfinished disclosure.
                return AGE if self.phase == "age" else GREETING
            if value is None:
                if self.retry:
                    return self.finish("unconfirmed")
                self.retry = True
                return "Yanola ɛɛ to te, nabondeli yo. " + (AGE if self.phase == "age" else "Ondimi kosolola na ngai?")
            self.retry = False
            if self.phase == "consent":
                self.consent = value
                if not value:
                    return self.finish("declined")
                self.phase = "age"
                return AGE
            self.adult = value
            if not value:
                return self.finish("ineligible")
            self.phase = "perception"
            return Q1

        if raw == "[unclear]":
            self.unclear += 1
            if self.unclear >= 2:
                return self.finish("unconfirmed")
            return "Bolimbisi, okoki kozongela?"
        self.unclear = 0
        if self.phase == "done":
            return CLOSE
        previous = self.turns[-2] if len(self.turns) > 1 else {}
        prior_key = previous.get("answer_key", previous.get("phase"))
        interrupted = (previous.get("status") == "interrupted" and
                       prior_key in self.answers and
                       self.answers[prior_key]["turn_id"] == previous["id"])
        correction = interrupted and starts_correction(text)
        # Speech before the first outgoing frame cannot answer an unheard
        # question. Keep the raw turns and join only the extracted answer.
        continuation = interrupted and not correction and "at_ms" not in previous.get("agent", {})
        key = prior_key if correction or continuation else self.phase
        turn["answer_key"] = key
        if continuation:
            turn["continues"] = previous["id"]
            raw = self.answers[key]["text"] + " " + raw
        self.answers[key] = {"turn_id": turn["id"], "text": raw}
        if correction:
            turn["corrects"] = previous["id"]
        if key == "detail":
            return self.finish("completed")
        if key in ("perception", "influences"):
            reply = await generate(raw, turn)
            # Only count prompts that actually finished playing.
            previous_questions = {t.get("agent", {}).get("planned_text") for t in self.turns[:-1]
                                  if t["status"] == "complete"}
            if reply in previous_questions:
                reply = next(q for q in (SECOND_PROBES.get(turn.get("topic")), PROBES["other"],
                                          "Nini mosusu olingi koyebisa ngai na likambo yango?")
                             if q and q not in previous_questions)
                turn["follow_up"] = "alternate"
            self.phase = "probe" if key == "perception" else "detail"
            return reply
        reply = await generate(raw, turn)
        self.phase = "influences"
        return reply

    def record(self):
        data = dict(source=self.source, outcome=self.outcome, consent=self.consent, adult=self.adult)
        if self.errors:
            data["errors"] = self.errors
        if self.adult and self.outcome != "withdrawn":
            data.update(transcript=self.turns, answers=self.answers, latency_ms=summary(self.turns))
        return data

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.record(), ensure_ascii=False, indent=2) + "\n")
