"""The talker's codec language tag ("english", "german" or "chinese") for one utterance, from its own words. No MLX, so the
tests run anywhere; engine.py imports tts_lang_of from here."""
import re


_DE = set("und der die das ist nicht ich du dein deine dir dich mich mir mein meine meinen meinem meiner uns ein eine einen einem einer zu "
          "mit auf für uhr hast hat habe bin bist "
          "sind wir ihr sie es auch noch schon gibt kann kannst morgen heute guten danke bitte ja nein hallo liegt aus von vom zum zur im beim "
          "wie wer wo warum weil dass aber oder doch mal gern gerne geht".split())
_EN = set("the a and is are you your you're i i'm i'll it it's to of for with at on this that have has can be were not my me we they he she "
          "what when where how there here today tomorrow yes no please thanks let check just from about would could should do does".split())


def tts_lang_of(text, default):
    """The codec language tag ("english", "german" or "chinese") for one utterance, from its own words; `default` when they don't decide
    (empty, numbers only, a name, "OK."). Mostly CJK is Chinese, even with a Latin name or two in it. Otherwise German against English
    stopwords (the lists share no word; ambiguous ones such as in, was, am, um, an, will, so are in neither), plus one for every
    lower-case word with ä/ö/ü/ß, so a German name in an English reply ("München", "Jürgen") counts for nothing."""
    cjk = len(re.findall(r"[\u3400-\u9fff\uf900-\ufaff]", text))
    if cjk and cjk >= len(re.findall(r"[A-Za-zÄÖÜäöüß]", text)) / 3: return "chinese"
    w = re.findall(r"[a-zäöüß']+", text.lower())
    de = sum(x in _DE for x in w) + len(re.findall(r"(?<![\w'])[a-zäöüß]*[äöüß][a-zäöüß]*", text))
    en = sum(x in _EN for x in w)
    return "german" if de > en else "english" if en > de else default
