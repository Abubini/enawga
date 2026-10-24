"""Fast, free detection of social messages (hi, how are you, thanks, bye ...) so they never trigger document search."""
import difflib
import re
import unicodedata

# Each group lists whole phrases. Matching is done on the normalized message (lowercase, no punctuation/emoji).
_GROUPS: list[tuple[str, list[str]]] = [
    ("how_are_you", [
        "how are you", "how are you doing", "how are you today", "how are u", "how r u", "how r you", "hw are you", "how u doing", "how you doing", "how are you doin", "how is it going",
        "how's it going", "hows it going", "how do you do", "how have you been",
        "እንደምን ነህ", "እንደምን ነሽ", "እንደምን ነዎት", "እንደምን አለህ", "እንደምን አለሽ", "እንደምን አለዎት",
        "እንዴት ነህ", "እንዴት ነሽ", "እንዴት ነዎት", "እንደምን አደርክ", "እንደምን ዋልክ",
        "akkam jirta", "akkam jirtu", "akkam jirtan", "akkam bulte", "akkam oolte",
    ]),
    ("greeting", [
        "hi", "hello", "hey", "hiya", "howdy", "yo", "hola", "greetings", "hay", "hai", "helo", "hallo", "heya", "hullo", "good morning", "good afternoon",
        "good evening", "good day", "morning", "what's up", "whats up", "wassup", "wsup", "sup", "selam", "salam",
        "ሰላም", "ሀሎ", "ሃይ", "ሄሎ", "ታዲያስ", "akkam", "nagaa", "nagaadhaa",
    ]),
    ("thanks", [
        "thanks", "thank you", "thankyou", "thank u", "thanx", "thnx", "tnx", "tks", "thx", "ty", "many thanks", "much appreciated", "i appreciate it",
        "appreciate it", "cheers",
        "አመሰግናለሁ", "አመሰግናለው", "አመሰግናለን", "አመሰግንሃለሁ", "አመሰግንሻለሁ", "ተባረክ", "ተባረኪ",
        "galatoomaa", "galatoomi", "galatoma",
    ]),
    ("goodbye", [
        "bye", "bye bye", "cya", "goodbye", "good bye", "see you", "see you later", "see you soon", "see ya",
        "take care", "have a nice day", "have a great day", "good night", "goodnight", "ciao",
        "ቻው", "ደህና ሁን", "ደህና ሁኚ", "ደህና ሁኑ", "ደና ሁን", "nagaatti", "nagaan",
    ]),
    ("identity", [
        "who are you", "what are you", "what is your name", "what's your name", "whats your name", "your name",
        "who is this", "who am i talking to", "are you a bot", "are you a robot", "are you human",
        "are you real", "are you ai", "are you an ai",
        "ማን ነህ", "ማን ነሽ", "ማን ነዎት", "ስምህ ማነው", "ስምሽ ማነው", "ስምዎ ማነው", "ati eenyu", "maqaan kee eenyu",
    ]),
    ("capability", [
        "what can you do", "what do you do", "how can you help", "how can you help me", "can you help me",
        "can you help", "help", "help me", "i need help", "what can i ask", "what can i ask you",
        "what should i ask", "how does this work", "what are you for", "what is this",
    ]),
    ("ack", [
        "ok", "okay", "okey", "oky", "k", "kk", "alright", "all right", "got it", "i see", "great", "cool", "nice", "perfect",
        "awesome", "good", "fine", "sure", "understood", "makes sense", "sounds good", "wow", "noted",
        "ኦኬ", "እሺ", "ጥሩ", "ገባኝ", "tole",
    ]),
]

# Words that may appear around a social phrase but carry no request ("thanks so much", "hello there")
_FILLERS = [
    "there", "everyone", "everybody", "team", "friend", "my friend", "assistant", "bot", "sir", "madam", "buddy",
    "dear", "so much", "very much", "a lot", "a ton", "again", "for your help", "for the help", "for that",
    "for everything", "for your time", "please",
]


def _compile(phrases: list[str]) -> re.Pattern:
    ordered = sorted(phrases, key=len, reverse=True)  # longest first: "good morning" before "good"
    return re.compile(r"^(?:" + "|".join(re.escape(p) for p in ordered) + r")(?=\s|$)")


def _squeeze(text: str) -> str:
    """'hellooo' -> 'helo': collapse repeated letters so stretched words still match."""
    return re.sub(r"(.)\1+", r"\1", text)


_PIECES = [(name, _compile(words)) for name, words in _GROUPS]
_FILLER = _compile(_FILLERS)
_SQUEEZED_PIECES = [(name, _compile([_squeeze(w) for w in words])) for name, words in _GROUPS]
_SQUEEZED_FILLER = _compile([_squeeze(w) for w in _FILLERS])
_STRETCHED = re.compile(r"(.)\1+")
_FUZZY_PHRASES = {phrase: name for name, words in _GROUPS for phrase in words if len(phrase) >= 5}
_FUZZY_CUTOFF = 0.86
_FUZZY_MAX_WORDS = 4
_MAX_WORDS = 8


def _normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^\w\s']", " ", t, flags=re.UNICODE)   # punctuation and emoji -> space
    return re.sub(r"\s+", " ", t).strip()


def _parse(t: str, pieces, filler) -> list[str] | None:
    """Split a message into known social phrases. None when anything in it is not social chatter."""
    found: list[str] = []
    while t:
        for name, pattern in pieces:
            match = pattern.match(t)
            if match:
                found.append(name)
                t = t[match.end():].strip()
                break
        else:
            match = filler.match(t)
            if not match:
                return None
            t = t[match.end():].strip()
    return found or None


def classify_smalltalk(text: str, history: list[dict] | None = None) -> list[str] | None:
    """
    Returns the kinds of social message found (e.g. ['greeting', 'how_are_you']) when the WHOLE message is
    small talk, otherwise None. A message that mixes small talk with a real question ("hi, what is the price?")
    is NOT small talk - it goes through normal document search.
    Tolerates stretched letters ("hellooo", "heyyy") and small typos ("how are yuo", "gud morning").
    """
    t = _normalize(text)
    if not t or len(t.split()) > _MAX_WORDS:
        return None

    found = _parse(t, _PIECES, _FILLER)
    if found is None and _STRETCHED.search(t):
        found = _parse(_squeeze(t), _SQUEEZED_PIECES, _SQUEEZED_FILLER)
    if found is None and len(t.split()) <= _FUZZY_MAX_WORDS:
        close = difflib.get_close_matches(t, list(_FUZZY_PHRASES), n=1, cutoff=_FUZZY_CUTOFF)
        if close:
            found = [_FUZZY_PHRASES[close[0]]]
    if not found:
        return None

    # "ok" / "sure" right after the assistant asked something is an ANSWER, not small talk
    if found == ["ack"] and history:
        last_assistant = next((m["content"] for m in reversed(history) if m.get("role") == "assistant"), "")
        if last_assistant.rstrip().endswith("?"):
            return None
    return found


_LEADING_SOCIAL = re.compile(
    r"^\s*(?:(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening)|greetings|selam|ሰላም|akkam|thanks|thank you|ok|okay|great)"
    r"[\s,!.:;\-]+)+",
    re.IGNORECASE,
)


def strip_leading_social(text: str) -> str:
    """'Hi, what is your refund policy?' -> 'what is your refund policy?' (better search + better cache hits)."""
    stripped = _LEADING_SOCIAL.sub("", text, count=1).strip()
    return stripped if len(stripped.split()) >= 2 else text