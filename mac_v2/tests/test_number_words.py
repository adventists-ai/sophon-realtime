"""Number words for the talker (de_numbers, en_numbers, tts_text.spell): times, dates, prices, years, ranges, temperatures, the German
article before unit nouns, phone numbers. Standard library only. Run from the repository root:
python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from de_numbers import num as de_num
from de_numbers import spell_de
from en_numbers import num as en_num
from en_numbers import spell_en
from tts_text import spell

SYMBOLS = "°%$€£"


class German(unittest.TestCase):
    def test_words(self):
        for n, w in [(0, "null"), (1, "eins"), (21, "einundzwanzig"), (42, "zweiundvierzig"), (100, "einhundert"),
                     (101, "einhunderteins"), (150, "einhundertfünfzig"), (1000, "eintausend"), (4711, "viertausendsiebenhundertelf"),
                     (1999, "eintausendneunhundertneunundneunzig")]:
            self.assertEqual(de_num(n), w)

    def test_train_sentence(self):
        self.assertEqual(spell_de("Dein Zug RE 4711 fährt um 07:42 Uhr ab Gleis 3 zum Flughafen."),
                         "Dein Zug RE siebenundvierzig elf fährt um sieben Uhr zweiundvierzig ab Gleis drei zum Flughafen.")

    def test_times_money_units(self):
        for a, b in [("um 15 Uhr", "um fünfzehn Uhr"), ("um 10:30 Uhr", "um zehn Uhr dreißig"), ("um 1:05 Uhr", "um ein Uhr fünf"),
                     ("kostet 12,50 €", "kostet zwölf Euro fünfzig"), ("150 Minuten", "einhundertfünfzig Minuten"),
                     ("2,5 Stunden", "zwei Komma fünf Stunden"), ("10 Minuten später", "zehn Minuten später"), ("20 %", "zwanzig Prozent")]:
            self.assertEqual(spell_de(a), b)

    def test_dates_codes_years(self):
        for a, want in [("bis zum 20. Dezember fällig", "bis zum zwanzigsten Dezember fällig"), ("am 1. März", "am ersten März"),
                        ("am 3. Mai und am 7. Juli", "am dritten Mai und am siebten Juli"),
                        ("Flug LH 1234 landet", "Flug LH zwölf vierunddreißig landet"),
                        ("ICE 781 fährt", "ICE siebenhunderteinundachtzig fährt"), ("Gleis 3.", "Gleis drei."), ("Bus 7", "Bus sieben")]:
            self.assertEqual(spell_de(a), want)
        for src, want in {"Der Zug fährt um 7:05 Uhr.": "sieben Uhr fünf", "Treffpunkt 14:30 Uhr am Bahnhof.": "vierzehn Uhr dreißig",
                          "Es ist 0:15 Uhr.": "null Uhr fünfzehn", "Am 24.12. ist alles zu.": "vierundzwanzigsten zwölften",
                          "Der Eintritt kostet 12,50 €.": "zwölf Euro fünfzig", "Geöffnet von 10 bis 16:30 Uhr.": "sechzehn Uhr dreißig",
                          "Die Kirche wurde 1719 geweiht.": "siebzehnhundertneunzehn", "um 1200": "zwölfhundert",
                          "im Jahr 2026": "zweitausendsechsundzwanzig",
                          "In Tokio ist es gerade 18:33 Uhr, bei etwa 15 Grad.": "achtzehn Uhr dreiunddreißig"}.items():
            self.assertIn(want, spell_de(src), src)

    def test_ranges(self):
        self.assertEqual(spell_de("Tiepolo malte 1752-53 das Fresko."),
                         "Tiepolo malte siebzehnhundertzweiundfünfzig bis dreiundfünfzig das Fresko.")
        self.assertEqual(spell_de("von 1720-1744"), "von siebzehnhundertzwanzig bis siebzehnhundertvierundvierzig")
        self.assertEqual(spell_de("3-4 Tage"), "drei bis vier Tage")
        self.assertEqual(spell_de("10:00-12:00 Uhr"), "zehn Uhr bis zwölf Uhr")

    def test_temperatures(self):
        self.assertEqual(spell_de("Es hat 5 °C, gefühlt 1°C."), "Es hat fünf Grad, gefühlt ein Grad.")
        self.assertEqual(spell_de("Es hat -1 °C."), "Es hat minus ein Grad.")
        self.assertEqual(spell_de("Es sind 72 °F."), "Es sind zweiundsiebzig Grad Fahrenheit.")
        self.assertEqual(spell_de("Ja, in Hamburg ist es gerade bedeckt und trocken bei etwa 5 Grad. Durch den Wind fühlt es sich "
                                  "aber nur wie 1 Grad an."),
                         "Ja, in Hamburg ist es gerade bedeckt und trocken bei etwa fünf Grad. Durch den Wind fühlt es sich "
                         "aber nur wie ein Grad an.")

    def test_one_before_a_unit_noun_is_the_article(self):
        for a, b in {"in 1 Stunde": "in einer Stunde", "nach 1 Minute": "nach einer Minute", "seit 1 Jahr": "seit einem Jahr",
                     "für 1 Tag": "für einen Tag", "bei 1 Grad": "bei einem Grad", "etwa 1 Kilometer": "etwa ein Kilometer",
                     "1 % Zinsen": "ein Prozent Zinsen", "1 Woche": "eine Woche"}.items():
            self.assertEqual(spell_de(a), b, a)

    def test_one_as_a_number_stays(self):
        for a, b in {"Linie 1 fährt nicht.": "Linie eins fährt nicht.", "Gleis 1": "Gleis eins", "um 1 Uhr": "um ein Uhr",
                     "1,5 Grad": "eins Komma fünf Grad", "21 Grad": "einundzwanzig Grad", "16 Grad": "sechzehn Grad"}.items():
            self.assertEqual(spell_de(a), b, a)

    def test_untouched(self):
        self.assertEqual(spell_de("Keine Zahl hier."), "Keine Zahl hier.")


class English(unittest.TestCase):
    def test_times_and_amounts(self):
        for a, b in [("leaves tomorrow at 7:42 AM from platform 3.", "leaves tomorrow at seven forty-two a.m. from platform three."),
                     ("at 10:30 AM on Friday", "at ten thirty a.m. on Friday"), ("at 3pm", "at three p.m."), ("at 7:05", "at seven oh five"),
                     ("at 9:00", "at nine o'clock"), ("150 minutes", "one hundred fifty minutes"), ("$12.50", "twelve dollars fifty cents"),
                     ("2.5 hours", "two point five hours"), ("20%", "twenty percent"), ("8,432 steps", "eight thousand four hundred thirty-two steps"),
                     ("About 250,000 residents.", "About two hundred fifty thousand residents."), ("No digits here.", "No digits here.")]:
            self.assertEqual(spell_en(a), b)

    def test_years(self):
        for src, want in [("between 1720 and 1744", "seventeen twenty and seventeen forty-four"), ("in 1905", "nineteen oh five"),
                          ("about 1700", "seventeen hundred"), ("in 2008", "two thousand eight"), ("since 2026", "twenty twenty-six"),
                          ("in the 1750s", "seventeen fifties"), ("the 1980s", "nineteen eighties"), ("in 1981.", "in nineteen eighty-one.")]:
            self.assertIn(want, spell_en(src), src)

    def test_prices_with_a_thousands_comma(self):
        for a, b in [("$1,200", "one thousand two hundred dollars"), ("$1,200.50", "one thousand two hundred dollars fifty cents"),
                     ("It costs $1,200, then $300.", "It costs one thousand two hundred dollars, then three hundred dollars."),
                     ("$2,500,000", "two million five hundred thousand dollars"),
                     ("1,234,567 people", "one million two hundred thirty-four thousand five hundred sixty-seven people"),
                     ("10,000,000", "ten million"), ("1,234.5 km", "one thousand two hundred thirty-four point five km"),
                     ("1,200% more", "one thousand two hundred percent more")]:
            self.assertEqual(spell_en(a), b, a)

    def test_dollar_and_cent(self):
        for a, b in [("$1", "one dollar"), ("$1.01", "one dollar one cent"), ("$0.50", "fifty cents"), ("$5.50", "five dollars fifty cents"),
                     ("$5", "five dollars")]:
            self.assertEqual(spell_en(a), b, a)
        self.assertEqual(en_num(1_000_000), "one million")
        self.assertEqual(en_num(3_000_042), "three million forty-two")
        self.assertEqual(en_num(1_200_000_000), "one billion two hundred million")

    def test_ranges(self):
        for src, want in {"with the staircase fresco added in 1752-53.": "with the staircase fresco added in seventeen fifty-two to fifty-three.",
                          "built from 1720-1744": "built from seventeen twenty to seventeen forty-four",
                          "built from 1720–1744": "built from seventeen twenty to seventeen forty-four",
                          "10-15 minutes": "ten to fifteen minutes", "5-10 minutes": "five to ten minutes",
                          "open 9:00-17:00": "open nine o'clock to seventeen o'clock"}.items():
            self.assertEqual(spell_en(src), want)
        self.assertEqual(spell_en("the score was 3-1"), "the score was three-one")          # not a range

    def test_temperatures(self):
        for a, b in [("It's about 6:34 AM in Denver, with a clear sky and around 52°F.",
                      "It's about six thirty-four a.m. in Denver, with a clear sky and around fifty-two degrees Fahrenheit."),
                     ("It's about 52°F (11°C) and clear.", "It's about fifty-two degrees Fahrenheit (eleven degrees Celsius) and clear."),
                     ("It will be -3°C, then 1°C.", "It will be minus three degrees Celsius, then one degree Celsius."),
                     ("It's 2.5 °C.", "It's two point five degrees Celsius."), ("Raise it by 10 °F.", "Raise it by ten degrees Fahrenheit."),
                     ("a 90° angle", "a ninety degrees angle")]:
            self.assertEqual(spell_en(a), b, a)
        for s in ("Two and a half hours is 150 minutes.", "C major", "The F train"):
            self.assertNotIn("degree", spell_en(s))

    def test_phone_numbers_and_codes_digit_by_digit(self):
        for a, b in [("Call 030 12345678", "Call zero three zero one two three four five six seven eight"),
                     ("Call (555) 401-1234", "Call five five five four zero one one two three four"),
                     ("order 12345678", "order one two three four five six seven eight"), ("agent 007", "agent zero zero seven"),
                     ("version 2.0.1", "version two point zero point one")]:
            self.assertEqual(spell_en(a), b, a)


class SpellDispatch(unittest.TestCase):
    def test_by_language(self):
        self.assertEqual(spell("um 07:42 Uhr", "german"), "um sieben Uhr zweiundvierzig")
        self.assertEqual(spell("7:42", "english"), "seven forty-two")
        self.assertEqual(spell("7:42", "chinese"), "7:42")                     # other languages pass unchanged

    def test_no_digit_or_symbol_left(self):
        english = ["The palace was started in 1720 and finished by 1744, with the staircase fresco added in 1752-53. It burned "
                   "down in a 1945 bombing but was rebuilt, and has been a World Heritage Site since 1981.",
                   "The tour costs $1,200 for 1,500 people.", "It's about 52 °F (11 °C) at 8:30 PM, with 78% humidity.",
                   "Between 2 and 8 °C tomorrow, 10-15 minutes by bus."]
        german = ["Morgen zwischen 2 und 8 °C, mit dem Bus 10-15 Minuten.", "Das kostet 1.250 € oder 12,50 € im Monat.",
                  "Geöffnet von 10 bis 19 Uhr, am 24.12. bis 14:00 Uhr.", "In 1 Stunde bei -1 °C."]
        for lang, texts in (("english", english), ("german", german)):
            for t in texts:
                out = spell(t, lang)
                self.assertNotRegex(out, r"\d", (lang, t))
                self.assertFalse([c for c in out if c in SYMBOLS], (lang, t, out))


class Review(unittest.TestCase):
    """Cases a review of this branch found misread: decimal percent, scaled dollars, quantities read as years, ordinals; German
    scores read as ranges, currency and event codes read as train numbers, cents, the article before %, an hour range."""

    def test_english(self):
        for a, want in [("Inflation is 2.5% this year.", "Inflation is two point five percent this year."),
                        ("The deal is worth $1.5 million.", "The deal is worth one point five million dollars."),
                        ("It cost $2 billion.", "It cost two billion dollars."),
                        ("It's 1234 steps to the top.", "It's one thousand two hundred thirty-four steps to the top."),
                        ("The trip is 1450 miles.", "The trip is one thousand four hundred fifty miles."),
                        ("It was built in 1850.", "It was built in eighteen fifty."),
                        ("From 1720 to 1744 it grew.", "From seventeen twenty to seventeen forty-four it grew."),
                        ("The 1990 season was great.", "The nineteen ninety season was great."),
                        ("Your meeting is on December 20th.", "Your meeting is on December twentieth."),
                        ("Your meeting is on December 20.", "Your meeting is on December twentieth."),
                        ("Meet on the 3rd floor.", "Meet on the third floor."),
                        ("Born March 3 at 5 PM.", "Born March third at five p.m.")]:
            self.assertEqual(spell_en(a), want)

    def test_german(self):
        for a, want in [("Das Spiel endete 3-1.", "Das Spiel endete drei-eins."),
                        ("Die EM 2024 war in Deutschland.", "Die EM zweitausendvierundzwanzig war in Deutschland."),
                        ("Das kostet EUR 120.", "Das kostet einhundertzwanzig Euro."),
                        ("Das kostet 0,50 €.", "Das kostet fünfzig Cent."),
                        ("Die Steuer stieg mit 1 % pro Jahr.", "Die Steuer stieg mit einem Prozent pro Jahr."),
                        ("Es sind 20 % mehr.", "Es sind zwanzig Prozent mehr."),
                        ("Geöffnet 9-17 Uhr.", "Geöffnet neun bis siebzehn Uhr."),
                        ("Das dauert 3-4 Tage.", "Das dauert drei bis vier Tage.")]:
            self.assertEqual(spell_de(a), want)


if __name__ == "__main__":
    unittest.main()
