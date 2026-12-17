"""Spoken lead-ins before a call ("Let me check that for you.", "Moment, ich schaue nach.").

The first-token decision (v2_tools) sometimes lets the model start with words and only then write the call. Without
ToolConfig.promise_call the call is dropped and the turn ends with the words. With it, v2_tools uses one test:

* lead_in(text): the words spoken before a <tool_call> that appeared after speech had started are a lead-in (a promise of a
  lookup, a bare acknowledgement, or a reply whose last clause promises the lookup after at most a statement of what the
  assistant cannot do), so the call that follows is taken.

Words that already answer something (a digit, a sentence or clause with content, a hedge) are not a lead-in; a few words before
the promise are allowed ("Nine, let me check."): the model has already decided to call. English, German and Chinese. No model.
"""
import re

# a promise to look something up (anywhere in a short reply)
PROMISE = re.compile(
    r"\b(?:"
    # English
    r"let me (?:just |quickly |quick(?:ly)? )?(?:check|look|see|find|search|get|pull|ask)"
    r"|i'?ll (?:just |quickly )?(?:check|look|find|search|get|pull|ask)"
    r"|i(?: will| am going to|'m going to) (?:check|look|find|search|ask)"
    r"|i(?:'d| would|'ll| will)? (?:need|have) to (?:quickly |just )?(?:check|look|find|search|ask|verify)"
    r"|i(?:'d| would) (?:have|need) to (?:check|look)"
    r"|i can (?:quickly |also )?(?:check|look (?:it |that |this )?up|find out|search)"
    r"|(?:ich kann|kann ich) (?:\S+\s+){0,3}?(?:nachschauen|nachsehen|nachgucken|prüfen|nachfragen)"
    r"|(?:i'?m |i am |(?<![a-z] ))(?:checking|looking (?:that |it |this )?up)"   # not "I'd suggest checking ..."
    r"|one (?:moment|sec(?:ond)?)|just a (?:moment|sec(?:ond)?)|give me a (?:moment|sec(?:ond)?)|hold on"
    # German
    r"|lass(?:t)? mich (?:kurz |mal |schnell )?(?:nach)?(?:schauen|sehen|gucken|prüfen|suchen|fragen)"
    r"|ich (?:schaue|schau|sehe|seh|gucke|guck|frage|frag|prüfe|prüf|suche|such)(?:\s+\S+){0,4}?\s+nach"
    r"|ich (?:prüfe|prüf|suche|such|checke|check) (?:das|es|kurz|mal|gleich)"
    r"|(?:ich muss|muss ich) (?:\S+\s+){0,3}?(?:nachschauen|nachsehen|nachgucken|prüfen|nachfragen|suchen)"
    r"|(?:einen |ein )?moment(?:chen)?(?:,| bitte|\b)|(?:eine )?sekunde"
    r"|gleich melde ich mich|ich melde mich gleich"
    r")", re.I)
PROMISE_ZH = re.compile(r"我(?:来)?查一?下|让我(?:查|看)|稍等|我看一?下|我去查")

# a bare acknowledgement that may precede a call ("Sure.", "Klar!")
ACK = re.compile(r"^\W*(?:sure|okay|ok|alright|all right|of course|certainly|right|yes|klar|gern(?:e)?|okay|natürlich|"
                 r"alles klar|ja|in ordnung|好的?|没问题|行)\W*$", re.I)

PROMISE_MAX_WORDS = 14       # a promise-only reply: at most this many words, no digits, and every sentence is the promise or
OTHER_MAX_WORDS = 3          # at most this many words ("Sure.", "Good question.")
LEAD_TAIL_MAX_WORDS = 18     # the last clause of a longer lead-in, or each sentence of an all-promise reply: at most this many words
ALL_PROMISE_MAX_WORDS = 36   # a reply whose every sentence is a promise: at most this many words
SENTENCE = re.compile(r"[^.!?;]+[.!?;]*")
# a reply that hedges or answers alongside the promise ("I'll check, but I think it opens at nine")
HEDGE = re.compile(r"\b(?:but|though|i think|probably|usually|aber|ich glaube|wahrscheinlich|normalerweise|meistens)\b", re.I)


def _words(text):
    return re.findall(r"\w+", text or "")


def _cjk(text):
    return sum(1 for c in text or "" if "一" <= c <= "鿿")


LEAD_MAX_WORDS = 45
# a clause that only says what the assistant cannot do or see (allowed before a promise)
LIMITATION = re.compile(r"\b(?:can'?t|cannot|can not|don'?t|do not|doesn'?t|not able|unable|no access|without|"
                        r"kann (?:\S+\s+){0,4}?nicht|habe keinen|keinen zugriff|ohne|nicht)\b|不能|没法|无法", re.I)
CLAUSE = re.compile(r"[.!?;,:。，！？]|\s(?:but|aber|doch)\s", re.I)


def ends_with_promise(text):
    """True when the last clause of `text` promises a lookup ("..., but I need to check its history for you.")."""
    t = (text or "").strip()
    if not t or len(_words(t)) > LEAD_MAX_WORDS:
        return False
    parts = [p for p in CLAUSE.split(t) if _words(p)]
    if not parts:
        return False
    last = parts[-1]
    if not (len(_words(last)) <= LEAD_TAIL_MAX_WORDS and bool(PROMISE.search(last) or PROMISE_ZH.search(last))):
        return False
    # what comes before the promise may say what the assistant cannot do ("I can't see your calendar directly, but ..."), never
    # state a fact: an answer followed by a promise is an answer ("The Residence is a historic home in the United States, but I
    # need to check its specific history" would otherwise be answered twice)
    before = t[:t.rfind(last)] if last in t else ""
    return all(LIMITATION.search(p) or len(_words(p)) <= OTHER_MAX_WORDS for p in CLAUSE.split(before) if _words(p))


def lead_in(text):
    """True when `text`, the words spoken before a call the model wrote, is a lead-in: a promise, a bare acknowledgement, or a
    reply whose last clause promises the lookup. The model has already decided to call."""
    t = (text or "").strip()
    return bool(t) and (bool(ACK.match(t)) or _lead_promise(t) or ends_with_promise(t))


# a clause that belongs to the promise: its object, an indirect question ("..., wann die Residenz morgen öffnet"), or its reason
# ("..., da es von der Strecke abhängt"); the clauses after an indirect question belong to it ("..., ob Charlie Lust hat, mit ... zu kommen")
INDIRECT = re.compile(r"^\W*(?:when|what|whether|if|how|where|which|who|wann|wie|wo|ob|was|welche[mnrs]?|wer)\b", re.I)
REASON = re.compile(r"^\W*(?:because|da|weil|denn)\b", re.I)
ZH_CLAUSE = re.compile(r"[，。！？；、,.!?;]")
ZH_OTHER_MAX_CHARS = 3       # a Chinese clause besides the promise: at most this many characters ("好的", "没问题")
ZH_NUM = re.compile(r"[零〇一二两三四五六七八九十百千万]")


def _clauses_ok(sentence):
    """True when every clause of a sentence that holds a promise is the promise, a few words ("Sure,"), an indirect question
    (the promise's object) or what follows one, or a reason; a clause with content makes the sentence an answer ("One moment,
    the Residenz opens at nine.")."""
    in_question = False
    for c in (c for c in CLAUSE.split(sentence) if c and _words(c)):
        if INDIRECT.match(c):
            in_question = True
        elif not (in_question or PROMISE.search(c) or len(_words(c)) <= OTHER_MAX_WORDS or REASON.match(c)):
            return False
    return True


def _lead_promise(text):
    """A short reply that only promises the lookup (every sentence a promise, or one promise and a few words); used by lead_in()."""
    t = (text or "").strip()
    if not t:
        return False
    if _cjk(t):
        # every clause is the promise or at most a few characters ("好的，我查一下。"), and no number outside the promise:
        # "我查一下，明天九点开门。" answers
        rest = PROMISE_ZH.sub("", t)
        return (_cjk(t) <= 12 and bool(PROMISE_ZH.search(t)) and not re.search(r"\d", t) and not ZH_NUM.search(rest)
                and all(PROMISE_ZH.search(c) or _cjk(c) <= ZH_OTHER_MAX_CHARS for c in ZH_CLAUSE.split(t) if c.strip()))
    if not PROMISE.search(t) or re.search(r"[\d°%]", t) or HEDGE.search(t):
        return False
    sentences = [x for x in SENTENCE.findall(t) if _words(x)]
    if not all(_clauses_ok(x) for x in sentences if PROMISE.search(x)):
        return False                 # a clause beside the promise answers ("Hold on, it opens at nine.")
    if (len(_words(t)) <= ALL_PROMISE_MAX_WORDS and sentences
            and all(PROMISE.search(x) and len(_words(x)) <= LEAD_TAIL_MAX_WORDS for x in sentences)):
        return True                  # every sentence promises the lookup ("I need to check... Let me look it up... I'm checking...")
    if len(_words(t)) > PROMISE_MAX_WORDS:
        return False
    # a sentence besides the promise must not carry content ("Let me check. It opens at nine.")
    return all(PROMISE.search(s) or len(_words(s)) <= OTHER_MAX_WORDS for s in SENTENCE.findall(t) if _words(s))
