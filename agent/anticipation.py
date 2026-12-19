"""Conservative reuse rules for provisional topic selection on eligible speech."""
from agent.interview import normalize, QUALIFIERS, topic_cues, starts_correction

# Only use these as evidence that a provisional request is worth starting.
# The model still selects the label, and the interview acts on finals only.
GUARDS = QUALIFIERS | set((
    "pardon seulement pourtant cependant contraire correction vraiment faux erreur nini "
    "lisusu nzokande mpe nde no not never instead actually sauf rien aucunement plutôt "
    "malgré finalement trompé trompée nalingi naboyi erreur en revanche"
).split())
EXTRA = {
    "trust": {"confiance", "croire", "motema", "crédibilité"},
    "experience": {"expérience", "vécu"},
    "information": {"radio", "journal", "télévision"},
}
OPEN_ENDINGS = {"et", "que", "parce", "si", "pour", "de", "le", "la", "les",
                "donc", "avec", "na", "ya", "mpo", "po", "oyo", "lokola"}


def cues(text):
    words = set(text.split())
    return set(topic_cues(text)) | {k for k, terms in EXTRA.items() if words & terms}


def worth_starting(text):
    text = normalize(text)
    words = text.split()
    topics = cues(text)
    # Don't infer a replacement from a rejected topic or unfinished contrast.
    if len(words) < 5 or not topics or words[-1] in GUARDS:
        return False
    if len(topics) > 1:
        return True
    return ("trust" in topics or "family" in topics or
            (len(words) >= 7 and not GUARDS.intersection(words)) or "surtout" in words)


def compatible(draft, final):
    a, b = normalize(draft), normalize(final)
    if not a or not b:
        return False
    if a == b:
        return True
    if not b.startswith(a + " ") or cues(a) != cues(b):
        return False
    tail = b[len(a):].split()
    return (len(tail) <= 7 and not GUARDS.intersection(tail)
            and not {"ou", "soit", "to", "dire", "fait", "arrête", "stop", "tika", "tokata"}.intersection(tail))


def hold_ms(text, phase):
    # Short answers can be followed by a self-correction. Screening always
    # receives the longer pause window, even if an early transcript is ready.
    words = normalize(text).split()
    if phase in ("consent", "age") or not words or words[-1] in GUARDS | OPEN_ENDINGS:
        return 1180
    # The revised subject often precedes an explanation in another language.
    # Allow for speech onset detection as well as the actual pause.
    if len(words) <= 8 and starts_correction(text):
        return 1300
    if phase in ("perception", "influences") and len(words) <= 3:
        return 1300
    # A brief answer to the final probe needs no topic decision. Allow
    # more time than a long answer, retaining the full guard for fragments.
    if phase == "detail" and len(words) == 2 and sum(map(len, words)) >= 12:
        return 920
    # Short first impressions are especially likely to be revised. After
    # a probe, a complete phrase can advance to a fixed prompt.
    if len(words) < 3 or (phase == "perception" and len(words) < 7):
        return 1180
    if len(words) < 7 and phase == "influences" and not cues(" ".join(words)):
        return 1180
    return 800
