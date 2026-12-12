"""Digits as German number words for the talker, which reads German digit strings unreliably ('07:42 Uhr' and 'RE 4711' were heard
as '07:04 Uhr' and 'RE 411'). Deterministic text normalization before synthesis; text in other languages goes elsewhere.
ordinals and dates, phone numbers and leading zeros digit by digit, minus, ranges ("bis"), millions. A plain number from
1100 to 1999 is read as a year ("1719" -> "siebzehnhundertneunzehn"; "eintausendsiebenhundertneunzehn" is never said). A number glued
to '.', ',' or ':' with a digit on the other side that no rule understands (1.5, 3.10, v2.1, 1:30 h) stays as digits: an unspelled
number is better than a half-spelled one ("1.fünf")."""
import re
_U = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn",
      "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
_T = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]
_MONTHS = r"Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"
_WORD = r"[A-Za-zÄÖÜäöüß]+"
_ORD = {1: "erst", 3: "dritt", 7: "siebt", 8: "acht"}
def _w(n, final=True):
    if n < 20: return ("ein" if (n == 1 and not final) else _U[n]) if n else ""
    if n < 100:
        u, t = n % 10, n // 10
        return (("ein" if u == 1 else _U[u]) + "und" if u else "") + _T[t]
    if n < 1000:
        h, r = divmod(n, 100)
        return ("ein" if h == 1 else _U[h]) + "hundert" + (_w(r, final) if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return ("ein" if k == 1 else _w(k, False)) + "tausend" + (_w(r, final) if r else "")
    if n < 1_000_000_000:
        mi, r = divmod(n, 1_000_000)
        return ("eine Million" if mi == 1 else _w(mi) + " Millionen") + (" " + _w(r, final) if r else "")
    return None
def num(n):
    if n == 0: return "null"
    return _w(n) or str(n)
def digits(s):
    return " ".join(num(int(c)) for c in s if c.isdigit())
def ordinal(n, ending="e"):
    return (_ORD.get(n) or num(n) + ("t" if n < 20 else "st")) + ending
def _ending(prev):
    """ordinal ending from the word before the date: am/vom/zum/... -> -en, der/die/das -> -e, none or other -> -er"""
    p = (prev or "").lower()
    if p in ("der", "die", "das"): return "e"
    if p in ("am", "vom", "zum", "beim", "im", "ab", "bis", "seit", "dem", "den", "des"): return "en"
    return "er"
def year(y):
    return num(y // 100) + "hundert" + (num(y % 100) if y % 100 else "") if 1100 <= y < 2000 else num(y)
def _date_month(m):
    prev, d = m.group(1), int(m.group(2))
    if not 1 <= d <= 31: return m.group(0)
    return (prev + " " if prev else "") + ordinal(d, _ending(prev)) + " " + m.group(3)
def _date_num(m):
    prev, d, mo, y = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    if not (1 <= d <= 31 and 1 <= mo <= 12): return m.group(0)
    e = _ending(prev)
    return (prev + " " if prev else "") + ordinal(d, e) + " " + ordinal(mo, e) + (" " + year(int(y)) if y else "")
def _time(m):
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 24 or mi > 59: return m.group(0)
    hw = "ein" if h == 1 else num(h)
    return f"{hw} Uhr" + (f" {num(mi)}" if mi else "")
def _hour(m):
    h = int(m.group(1))
    return m.group(0) if h > 24 else ("ein" if h == 1 else num(h)) + " Uhr"
def _money(m):
    e, c = int(m.group(1).replace(".", "")), int((m.group(2) or "0").ljust(2, "0")[:2])
    if e == 0 and c:
        return ("ein" if c == 1 else num(c)) + " Cent"                                               # 0,50 € -> fünfzig Cent
    s = f"{num(e)} Euro" if e != 1 else "ein Euro"
    return s + (f" {num(c)}" if c else "")
# "fühlt sich wie 1 Grad an" would be read "wie eins Grad": before a unit noun the number 1 is the article: ein/eine, einem/einer after a dative preposition, einen for a masculine noun after an accusative one.
# Only these nouns; "Linie 1", "Gleis 1" (number after the noun) stay "eins". Prepositions that take either case (auf,
# an, über, unter) keep the plain form.
_ONE_M = r"Grad|Kilometer|Meter|Zentimeter|Millimeter|Liter|Tag|Monat|Punkt|Dollar|Cent"
_ONE_N = r"Jahr|Prozent|Kilo|Kilogramm|Gramm|Mal|Stück"
_ONE_F = r"Stunde|Minute|Sekunde|Woche|Nacht|Meile"
_DAT = {"aus", "bei", "mit", "nach", "seit", "von", "vom", "zu", "zum", "vor", "in", "binnen", "innerhalb", "ab"}
_ACC = {"für", "durch", "gegen", "ohne", "um"}
def _one(m):
    prev, noun = m.group(1), m.group(2)
    p = (prev or "").lower()
    if re.fullmatch(_ONE_F, noun):
        art = "einer" if p in _DAT else "eine"
    elif re.fullmatch(_ONE_M, noun):
        art = "einem" if p in _DAT else "einen" if p in _ACC else "ein"
    else:
        art = "einem" if p in _DAT else "ein"
    return (prev + " " if prev else "") + art + " " + noun
def _code(m):
    """train, flight and line numbers after a letter code (RE 4711, LH 1234, ICE 781): pairs as spoken in German ("siebenundvierzig elf")"""
    d = m.group(2)
    if len(d) == 4 and d[0] != "0" and d[2] != "0": return m.group(1) + " " + num(int(d[:2])) + " " + num(int(d[2:]))
    if len(d) <= 3 and d[0] != "0": return m.group(1) + " " + num(int(d))
    return m.group(1) + " " + digits(d)
def spell_de(text):
    t = text
    t = re.sub(r"(?:\b(" + _WORD + r")\s+)?(?<![\d.])(\d{1,2})\.\s*(" + _MONTHS + r")\b", _date_month, t)       # 20. Dezember
    t = re.sub(r"(?:\b(" + _WORD + r")\s+)?(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})?(?!\d)", _date_num, t)          # 20.12.(2026)
    t = re.sub(r"(?<![\w.,])(\+|0)(\d(?:[ /-]?\d){5,})(?!\w|[.,:]\d)",                                                  # 030 123456, +49 ...
               lambda m: ("plus " if m.group(1) == "+" else "null ") + digits(m.group(2)), t)
    t = re.sub(r"\b(?!(?:EUR|USD|CHF|EM|WM)\b)([A-ZÄÖÜ]{1,4})[ -]?(\d{2,6})\b(?![.:,]\d)", _code, t)                # RE 4711
    t = re.sub(r"(?<![\d:.])(\d{1,2}:\d{2})\s*[–-]\s*(\d{1,2}:\d{2})(?![\d:])", r"\1 bis \2", t)                     # 10:00-12:00
    t = re.sub(r"(?<![\w.,:/\u2013-])(1[1-9]\d\d)\s*[\u2013-]\s*(\d{2}|1[1-9]\d\d)(?![\w:/\u2013-]|[.,]\d)",       # 1752-53, 1720-1744
               lambda m: m.group(1) + " bis " + m.group(2) if len(m.group(2)) == 4 and int(m.group(2)) > int(m.group(1))
               or len(m.group(2)) == 2 and int(m.group(2)) > int(m.group(1)) % 100 else m.group(0), t)
    t = re.sub(r"(?<![\w.,:/\u2013-])(\d{1,2})\s*[\u2013-]\s*(\d{1,2})(\s*Uhr\b)",                                         # 9-17 Uhr
               lambda m: m.group(1) + " bis " + m.group(2) + m.group(3) if int(m.group(1)) < int(m.group(2)) else m.group(0), t)
    t = re.sub(r"(?<![\d.])(\d{1,2})[:.](\d{2})\s*Uhr\b", _time, t)
    t = re.sub(r"(?<![\w.,:])(\d{1,2})\s*Uhr\b", _hour, t)
    t = re.sub(r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d:])(?!\s*(?:h\b|Std\b|Stunden?\b|Min\b|Minuten?\b))", _time, t)  # not durations
    t = re.sub(r"(?<![\w.,:/–-])(\d{1,3})\s*[–-]\s*(\d{1,3})(?![\w:/–-]|[.,]\d)",                                       # 3-4 Tage (not 3-1)
               lambda m: m.group(1) + " bis " + m.group(2) if int(m.group(1)) < int(m.group(2)) else m.group(0), t)
    t = re.sub(r"(?<![\w.,:)])[-−](?=\d)", "minus ", t)                                                             # -5 Grad
    # temperatures, without the degree sign the talker can't read: 5 °C -> 5 Grad, 5 °F -> 5 Grad Fahrenheit
    t = re.sub(r"(?<=\d)\s?°(?:\s?([CcFf])(?![a-zA-ZäöüÄÖÜß]))?",
               lambda m: " Grad Fahrenheit" if (m.group(1) or "").upper() == "F" else " Grad", t)
    t = re.sub(r"(?<=\d)\s*%", " Prozent", t)                                                                         # mit 1 % -> mit einem Prozent
    t = re.sub(r"(?:\b(" + _WORD + r")\s+)?(?<![\w.,:])1\s+(" + _ONE_M + "|" + _ONE_N + "|" + _ONE_F + r")\b", _one, t)   # wie 1 Grad
    t = re.sub(r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?\s*(?:€|Euro\b|EUR\b)", _money, t)
    t = re.sub(r"(?:€|\bEUR)\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?(?![\d,])", _money, t)                          # € 12,50
    t = re.sub(r"(?<![\d.,])(\d+),(\d+)(?![.,]?\d)", lambda m: num(int(m.group(1))) + " Komma " + digits(m.group(2)), t)
    t = re.sub(r"(?<![\w.,])(\d+)\s*%", lambda m: ("ein" if m.group(1) == "1" else num(int(m.group(1)))) + " Prozent", t)
    t = re.sub(r"\s*%", " Prozent", t)
    t = re.sub(r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+)(?![.,]?\d)", lambda m: num(int(m.group(1).replace(".", ""))), t)
    t = re.sub(r"(?<![\w.,:])0\d+(?!\w|[.,:]\d)", lambda m: digits(m.group(0)), t)                                    # 007
    t = re.sub(r"(?<![\w.,:])1[1-9]\d\d(?!\w|[.,:]\d)", lambda m: year(int(m.group(0))), t)               # 1719: as a year
    t = re.sub(r"(?<![\w.,:])\d{1,9}(?!\w|[.,:]\d)", lambda m: num(int(m.group(0))), t)
    return t
