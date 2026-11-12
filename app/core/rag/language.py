"""
Language detection: fastText lid.176 plus script / vocabulary rules for the languages it cannot tell apart.

The lid.176 model has NO Tigrinya and NO Oromo. In practice it reports
  * Tigrinya as Amharic (both are written in the Ge'ez script), and
  * Oromo as Finnish (!).
A wrong language breaks everything downstream (translation, keyword search, the language the assistant answers in),
so those two are recognised here with vocabulary rules, and Amharic vs Tigrinya is decided on word choice.
"""
import logging
import re
import unicodedata

from app.config import settings

_model = None
logger = logging.getLogger(__name__)


def _get_model():
    global _model
    if _model is None:
        try:
            import fasttext
            _model = fasttext.load_model(settings.FASTTEXT_MODEL_PATH)
        except Exception as e:
            logger.warning(f"fastText model not loaded: {e}. Defaulting to 'en'.")
    return _model


def _fasttext(text: str) -> tuple[str, float]:
    model = _get_model()
    if model is None:
        return "en", 0.5
    clean = text.replace("\n", " ")[:500]  # fastText works best on shorter text
    try:
        labels, probs = model.predict(clean, k=1)
        return labels[0].replace("__label__", ""), float(probs[0])
    except ValueError:
        # numpy 2 breaks the python wrapper's predict(); call the C++ binding directly
        prob, label = model.f.predict(clean + "\n", 1, 0.0, "strict")[0]
        return label.replace("__label__", ""), float(prob)


# ── Ge'ez script: Amharic vs Tigrinya ─────────────────────────────────────────────

_ETHIOPIC = r"\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F"
_ETHIOPIC_WORD = re.compile(f"[{_ETHIOPIC}]+")
_ETHIOPIC_CHAR = re.compile(f"[{_ETHIOPIC}]")

# Common words that are clearly Tigrinya and are not Amharic
_TIGRINYA = set("""
እዩ እዮም እየ ኢዩ ኢየ እዚ እዚኣ እቲ እታ እቶም ኣብ ኣብዚ ካብ ናብ ናይ ንሱ ንሳ ንሕና ንስኻ ንስኺ ኣነ ኣይ ኣይኮነን ዘሎ ዝኾነ ዝኾኑ ዝተኸፈለ
እንታይ እንታዎይ ከመይ ብኸመይ ኣበይ ኣየናይ ክንደይ ክንደይ መዓስ መን ስለምንታይ ንምንታይ ብዛዕባ ኣለኒ ኣለዎ ኣለኹም ኣለኻ ኣለኺ ኣሎ ኣለዉ
ኩሉ ሓደ ክልተ ሰለስተ ኣርባዕተ ሕጂ ሎሚ ጽቡቕ ምስ ድማ ከኣ እውን እምበር እንተ ድዩ ድዮም ኮይኑ ኮይኖም ክኸውን ክትከውን
ተሌፎን ዓማዊል ዓማዊልና ብጃኹም በጃኹም ምስጋና የቐንየልና የቐንየለይ መልሲ ምምላስ ኣገልግሎት ንዓና ንዓይ ንዓኻ ንዓኹም ክንከውን ኢሎም ኢሉ ኢላ
ከምዚ ከምኡ ክሳብ ኣብ ውሽጢ ኣብ ልዕሊ ኣብ ትሕቲ ብዘይ ኣብቲ ናይቲ ናይዚ ዝበለ ዝብል ዝገብር ዝኾነ ዘለዉ ዘለዎ ይኽእል ይኽእሉ ክኽእል ክእኽል ኣይክእልን
""".split())

# Common words that are clearly Amharic and are not Tigrinya
_AMHARIC = set("""
ነው ናቸው ነበር ነበሩ ነዎት ነህ ነሽ ምን ምንድን ምንድነው ምንድናቸው እንዴት እንደምን ስንት የት መቼ ማን ለምን ውስጥ ይህ ይህን ይህች ያ ያን እና ወይም ወይስ ግን
አለ አሉ አለው የለም የለውም እባክዎ እባክህ እባክሽ አመሰግናለሁ አመሰግናለው ሁሉ አንድ ሁለት ሶስት ጥሩ እኔ አንተ አንቺ እሱ እሷ እኛ እናንተ እነሱ
ላይ ከ በ ለ የ ወደ ጋር ስለ ብቻ ደግሞ እንኳን እንጂ ከዚያ በኋላ በፊት አሁን ዛሬ ነገ ትላንት ሰላም አገልግሎት ስልክ ደንበኞች ደንበኛ
ይችላል ይችላሉ እችላለሁ ይቻላል አይቻልም መሆን ይሆናል ይሆናሉ አይደለም አይደሉም ነገር ነገሮች ሰዎች ሰው
""".split())

_TIGRINYA_PREFIX_BOOST = ("ኣ",)  # Tigrinya writes the plain 'a' with ኣ far more often than Amharic does


def _ethiopic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ETHIOPIC_CHAR.match(c)) / len(letters)


def _geez_language(text: str) -> tuple[str, float]:
    """Tigrinya or Amharic? Decided by which language's common words appear in the text."""
    words = _ETHIOPIC_WORD.findall(text)
    ti_hits = sum(1 for w in words if w in _TIGRINYA)
    am_hits = sum(1 for w in words if w in _AMHARIC)
    ti_hits += 0.5 * sum(1 for w in words if len(w) > 2 and w.startswith(_TIGRINYA_PREFIX_BOOST) and w not in _AMHARIC)
    if ti_hits > am_hits:
        return "ti", min(0.95, 0.6 + 0.1 * (ti_hits - am_hits))
    if am_hits > 0:
        return "am", min(0.95, 0.6 + 0.1 * (am_hits - ti_hits))
    fast, conf = _fasttext(text)
    return ("am", conf) if fast == "am" else ("am", 0.5)   # Ge'ez text with no clues: Amharic is by far the commoner


# ── Latin-script languages fastText mislabels: Afaan Oromoo and Somali ───────────────

_WORD = re.compile(r"[a-z']+")

# Words that essentially only occur in the language (worth 2 points each)
_OROMO_STRONG = set("""
maal maali maaliif maaf maaltu eessa eessatti eessaa eenyu meeqa yoom akkam akkamitti akkamiin maaloo galatoomaa galatoomi afaan
oromoo oromiyaa oromiffaa keessan keessa keessatti keenya isaaf nuuf naaf isiniif dandeessa dandeessaa dandeenya danda'a danda'u
barbaada barbaadu jedhu jedhan jedhama qabu qaba qabdu irra irraa irratti dhaan waliin waan yeroo malee garuu immoo illee jira
jiru jirta jirtu jirtan miti ta'e ta'a ta'u ykn isaa isaanii isaaniif ishee koo kee keetii kiyya kootii gaarii baay'ee waa'ee
tajaajila tajaajilli maamila maamiltoota maamiltoonni haqi hin deebii deebisa deebisanii dhaaf kaffaltii maallaqa maallaqaa
oomisha oomishni guyyaa bara galmee erga booda kam argama argamu argamaa gaaffii gaaffiin dubbii barnoota hojii mana bakka
sababa kanaaf kanaafuu akkasumas magaalaa magaalaawwan
""".split())
_OROMO_WEAK = set("kan kana sana yoo dha fi ni ani ati inni isheen nuti isin isaan kun akka".split())

_SOMALI_STRONG = set("""
waa maxay maxaa sidee halkee goorma ayaa ayaan iyo lacagta lacag fadlan mahadsanid waxaa waxaan waxay soo celinta siyaasadaada
alaabta alaabtan rakibi karaa karaan kuu noo igu adiga anigu annagu iska haddii laakiin sababtoo markaa hadda maanta berri
shaqada adeegga adeegyada macaamiisha macmiilka ruqsad dhaqan ama
""".split())

_LEXICONS = {"om": (_OROMO_STRONG, _OROMO_WEAK), "so": (_SOMALI_STRONG, set())}


def _tokens(text: str) -> list[str]:
    raw = _WORD.findall(unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'"))
    return [t.strip("'") for t in raw if t.strip("'")]


def _lexicon_language(text: str) -> tuple[str, float] | None:
    """Oromo or Somali, when the vocabulary clearly says so (works for short questions too)."""
    tokens = _tokens(text)
    if not tokens:
        return None
    best = None
    for code, (strong, weak) in _LEXICONS.items():
        strong_hits = sum(1 for t in tokens if t in strong)
        score = 2 * strong_hits + sum(1 for t in tokens if t in weak)
        share = score / len(tokens)
        enough = (score >= 3 and share >= 0.4) or (strong_hits >= 1 and score >= 2 and share >= 0.5)
        if enough and (best is None or score > best[1]):
            best = (code, score)
    return (best[0], min(0.95, 0.6 + 0.05 * best[1])) if best else None


# Labels fastText gives to Latin-script local languages it does not know
_LOCAL_CONFUSABLE = {"fi", "et", "hu", "sw", "so", "tr", "id", "ms", "la", "eo", "ceb", "tl"}


def detect_language(text: str) -> tuple[str, float]:
    """Returns (language_code, confidence). Falls back to 'en' if nothing can be said."""
    text = (text or "").strip()
    if not text:
        return "en", 0.0
    try:
        if _ethiopic_ratio(text) >= 0.4:
            return _geez_language(text)

        lang, conf = _fasttext(text)
        if conf < 0.9 or lang in _LOCAL_CONFUSABLE:
            found = _lexicon_language(text)
            if found:
                return found
        return lang, conf
    except Exception as e:
        logger.error(f"Language detection failed: {e}")
        return "en", 0.0


def detect_language_candidates(text: str) -> list[tuple[str, float]]:
    """
    Best guess first. When the text is in Ge'ez script and we can't tell Amharic from Tigrinya, BOTH are returned,
    so the question can be translated from each (a translation from the wrong one is harmless: it just scores low).
    """
    primary = detect_language(text)
    if _ethiopic_ratio((text or "").strip()) >= 0.4 and primary[1] < 0.7:
        other = "ti" if primary[0] == "am" else "am"
        return [primary, (other, 0.5)]
    return [primary]