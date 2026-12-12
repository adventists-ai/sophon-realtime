"""Digits as English number words for the talker. Streamed word by word, the talker read '7:42 AM' as 'seven thousand forty-two';
the words leave it nothing to guess. Times, integers, decimals, percent, dollars, temperatures, ranges ("to"), phone numbers and other
digit strings (digit by digit), ordinals (20th, December 20); 1100-2099 is read as a year (1720 -> seventeen twenty, 1750s ->
seventeen fifties) unless a word follows it and none of the year words comes before it (1450 miles -> one thousand four hundred fifty
miles)."""
import re
_U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_T = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
def num(n):
    if n < 20: return _U[n]
    if n < 100: return _T[n // 10] + ("-" + _U[n % 10] if n % 10 else "")
    if n < 1000: return _U[n // 100] + " hundred" + (" " + num(n % 100) if n % 100 else "")
    if n < 1_000_000: return num(n // 1000) + " thousand" + (" " + num(n % 1000) if n % 1000 else "")
    if n < 1_000_000_000: return num(n // 1_000_000) + " million" + (" " + num(n % 1_000_000) if n % 1_000_000 else "")
    if n < 1_000_000_000_000: return num(n // 1_000_000_000) + " billion" + (" " + num(n % 1_000_000_000) if n % 1_000_000_000 else "")
    return str(n)
def _dollars(m):
    """$1 -> one dollar, $1,200 -> one thousand two hundred dollars, $0.50 -> fifty cents, $1.01 -> one dollar one cent"""
    d, c = int(m.group(1).replace(",", "")), int(m.group(2)) if m.group(2) else 0
    s = num(d) + (" dollar" if d == 1 else " dollars")
    if c:
        s = (s + " " if d else "") + num(c) + (" cent" if c == 1 else " cents")
    return s
def _grouped(m):
    """1,234,567 -> one million two hundred thirty-four thousand five hundred sixty-seven; 1,234.5 -> ... point five"""
    s = num(int(m.group(1).replace(",", "")))
    return s + (" point " + " ".join(num(int(c)) for c in m.group(2)) if m.group(2) else "") + (" percent" if m.group(3) else "")
def _time(m):
    h, mi, suf = int(m.group(1)), int(m.group(2)), m.group(3) or ""
    if h > 24 or mi > 59: return m.group(0)
    s = num(h) + ("" if mi == 0 and suf else " o'clock" if mi == 0 else " oh " + num(mi) if mi < 10 else " " + num(mi))
    if suf: s += " " + ("a.m." if suf.lower().startswith("a") else "p.m.")
    return s
def year(n):
    """1100-2099 as a year is read: seventeen twenty, nineteen oh five, seventeen hundred, two thousand eight, twenty twenty-six"""
    h, r = divmod(n, 100)
    if 2000 <= n < 2010: return "two thousand" + (" " + num(r) if r else "")
    if r == 0: return num(h) + " hundred"
    return num(h) + (" oh " + num(r) if r < 10 else " " + num(r))
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
def ordinal(n):
    """20 -> twentieth, 21 -> twenty-first, 100 -> one hundredth"""
    w = num(n)
    head, sep, last = w.rpartition("-") if "-" in w.split(" ")[-1] else w.rpartition(" ")
    last = _ORD.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return head + sep + last
_YEAR_BEFORE = {"in", "since", "from", "until", "till", "through", "by", "of", "before", "after", "around", "circa", "year", "the",
                "during", "early", "late", "mid", "summer", "winter", "spring", "fall", "autumn", "january", "february", "march", "april",
                "may", "june", "july", "august", "september", "october", "november", "december", "to", "and", "or", "between", "until"}
_YEAR_AFTER = {"to", "and", "or", "through", "until", "till", "when", "season", "census", "election", "edition", "model", "vintage"}
def _year_or_count(m):
    """1100-2099: a year, unless a lowercase word follows and no year word comes before (1234 steps, 1450 miles)"""
    n = int(m.group(0))
    before = re.findall(r"[A-Za-z]+", m.string[max(0, m.start() - 24):m.start()])
    after = re.match(r"\s+([a-z]+)", m.string[m.end():])
    if after and after.group(1) not in _YEAR_AFTER and not (before and before[-1].lower() in _YEAR_BEFORE):
        return num(n)
    return year(n)
_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December|Jan\.|Feb\.|Mar\.|Apr\.|Jun\.|Jul\.|Aug\.|Sep\.|Sept\.|Oct\.|Nov\.|Dec\.)"
_SCALE = r"(thousand|million|billion|trillion)"
def _decade(m):
    w = year(int(m.group(1)))
    return w[:-1] + "ies" if w.endswith("y") else w + "s"
def digits(s):
    return " ".join(_U[int(c)] for c in s if c.isdigit())
def _phone(m):
    return ("plus " if m.group(1) == "+" else "zero " if m.group(1) == "0" else "") + digits(m.group(2))
def _range(m, to="to"):
    """A number range with a hyphen or en dash reads "A to B" ("1752-53" would be read "seventeen fifty-two-fifty-three"):
    a year with a two-digit end ("1752-53"), two numbers of the same length ("1720-1744", "10-15"), or a short one ("5-10").
    Anything else ("555-1234", "3-1") is left as it was."""
    a, b = m.group(1), m.group(2)
    ia, ib = int(a), int(b)
    if (len(a) == 4 and len(b) == 2 and 1100 <= ia <= 2099 and ib > ia % 100) or \
            (len(a) == len(b) and ia < ib) or (len(a) < len(b) <= 3 and ia < ib):
        return a + " " + to + " " + b
    return m.group(0)
def _degrees(m):
    """A temperature reads "fifty-two degrees Fahrenheit", "minus three degrees Celsius", "one degree Celsius", "two point five
    degrees": the talker has no reading for the degree sign."""
    neg, n, unit = m.group(1), m.group(2), m.group(3)
    if "." in n:
        a, b = n.split(".")
        w = num(int(a)) + " point " + " ".join(num(int(c)) for c in b)
    else:
        w = num(int(n))
    w = ("minus " if neg else "") + w + (" degree" if n == "1" else " degrees")
    return w + {"C": " Celsius", "F": " Fahrenheit"}.get((unit or "").upper(), "")
DEGREES = r"(?<![\w.,:\d])([-\u2212]\s?)?(\d{1,3}(?:\.\d+)?)\s?\u00b0(?:\s?([CcFf])(?![a-zA-Z]))?"
RANGE = r"(?<![\w.,:/\u2013-])(\d{1,4})\s?[\u2013-]\s?(\d{1,4})(?![\w:/\u2013-]|[.,]\d)"
TIME_RANGE = r"(?<![\d:.])(\d{1,2}:\d{2})\s*[\u2013-]\s*(\d{1,2}:\d{2})(?![\d:])"
def spell_en(text):
    # phone numbers and other digit strings, digit by digit: a leading + or 0 with at least 6 more digits (spaces, slashes,
    # dashes between groups), US 3-3-4 numbers, and any unbroken run of 7+ digits
    t = re.sub(r"(?<![\w.,:])(\+|0)(\d(?:[ /-]?\d){5,})(?!\w|[.,:]\d)", _phone, text)
    t = re.sub(r"(?<![\w.,:])()(\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4})(?!\w|[.,:]\d)", _phone, t)
    t = re.sub(r"(?<![\w.,:])()(\d{7,})(?!\w|[.,:]\d)", _phone, t)
    t = re.sub(r"(?<![\w.,:])()(0\d+)(?!\w|[.,:]\d)", _phone, t)                                       # 007
    t = re.sub(r"\b(\d{1,3})(st|nd|rd|th)\b", lambda m: ordinal(int(m.group(1))), t)                                       # 20th
    t = re.sub(r"\b" + _MONTH + r"\s+(\d{1,2})\b(?![\d:.,]\d|\s*(?:[AaPp]\.?[Mm]\b|%|°))",
               lambda m: m.group(1) + " " + ordinal(int(m.group(2))) if 1 <= int(m.group(2)) <= 31 else m.group(0), t)          # December 20
    t = re.sub(TIME_RANGE, r"\1 to \2", t)                                                                     # 9:00-17:00
    t = re.sub(RANGE, _range, t)                                                                                  # 1752-53, 10-15
    t = re.sub(DEGREES, _degrees, t)                                                                              # 52°F, -3 °C
    t = re.sub(r"\b(\d+(?:\.\d+){2,})\b", lambda m: " point ".join(num(int(p)) for p in m.group(1).split(".")), t)   # 2.0.1
    t = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*([AaPp]\.?\s?[Mm]\.?))?(?![\d:])", _time, t)
    t = re.sub(r"\b(\d{1,2})\s*([AaPp])\.?\s?[Mm]\b\.?", lambda m: num(int(m.group(1))) + (" a.m." if m.group(2).lower() == "a" else " p.m."), t)
    # $1.5 million -> one point five million dollars, $2 billion -> two billion dollars
    t = re.sub(r"\$(\d+)(?:\.(\d+))?\s+" + _SCALE + r"\b",
               lambda m: num(int(m.group(1))) + (" point " + digits(m.group(2)) if m.group(2) else "") + " " + m.group(3) + " dollars", t)
    # prices with a thousands comma ($1,200), singular dollar and cent
    t = re.sub(r"\$(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?\b", _dollars, t)
    t = re.sub(r"\b(\d{1,3}(?:,\d{3})+)(?:\.(\d+))?\b(\s*%)?", _grouped, t)                         # 1,234,567 / 1,234.5
    t = re.sub(r"\b(\d+)\.(\d+)\b(\s*%)?",
               lambda m: num(int(m.group(1))) + " point " + " ".join(num(int(c)) for c in m.group(2)) + (" percent" if m.group(3) else ""), t)
    t = re.sub(r"\b(\d+)\s*%", lambda m: num(int(m.group(1))) + " percent", t)
    t = re.sub(r"(?<![\w.,:])((?:1[1-9]|20)\d0)s\b", _decade, t)                                             # 1750s
    t = re.sub(r"(?<![\w.,:])(?:1[1-9]|20)\d\d(?![\w.,:]\d|\w)", _year_or_count, t)                            # 1720: a year
    t = re.sub(r"(?<![\w.,:])\d{1,6}(?![\w.,:]\d|\w)", lambda m: num(int(m.group(0))), t)
    return t
