"""The listener's sounds (BACKCHANNEL=1): v2/core/turn.py and v2/core/backchannel.py. Run: python3 -m pytest -q v2/tests"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core import backchannel as BC
from core.turn import TurnConfig, TurnPolicy

T = [100.0]
def clock(): return T[0]
def voice(sec): n = int(sec * 16000); return (0.1 * np.sin(2 * np.pi * 180 * np.arange(n) / 16000)).astype(np.float32)
def quiet(sec): return np.zeros(int(sec * 16000), np.float32)
def run(tp, *xs):
    acts = []; x = np.concatenate(xs)
    for i in range(0, len(x), 320): T[0] += 0.02; acts += tp.feed(x[i:i + 320])
    return acts
def of(acts, k): return [a for a in acts if a[0] == k]
def policy(**kw): return TurnPolicy(TurnConfig(**{"backchannel": True, **kw}), clock=clock)

def test_off_by_default():
    assert not TurnConfig().backchannel and not TurnConfig.from_env({}).backchannel and TurnConfig.from_env({"BACKCHANNEL": "1"}).backchannel
    acts = run(TurnPolicy(TurnConfig(), clock=clock), quiet(0.3), voice(1.5), quiet(0.3))
    assert of(acts, "ask") and not of(acts, "draft")

def test_the_reply_waits_and_a_user_who_goes_on_is_not_answered():
    tp = policy(); acts = run(tp, quiet(0.3), voice(1.5), quiet(0.2))
    d = of(acts, "draft"); assert len(d) == 1 and not of(acts, "ask")
    assert tp.listened("B", d[0][1]) == []
    assert not of(run(tp, quiet(0.4)), "release")                      # 0.6 s of silence: still waiting
    acts = run(tp, voice(1.0)); assert of(acts, "stop")[0][2] == "resumed"
    d = of(run(tp, quiet(0.2)), "draft"); tp.listened("B", d[0][1])
    rel = of(run(tp, quiet(0.7)), "release"); assert rel[0][2] == "heard" and 0.7 <= rel[0][1]["wait"] <= 0.8
    assert len(rel[0][1]["frames"]) * 0.02 > 2.7                        # both sentences, one turn

def test_a_question_is_answered_at_once():
    tp = policy(); d = of(run(tp, quiet(0.3), voice(1.5), quiet(0.16)), "draft")
    assert of(tp.listened("H", d[0][1]), "release")[0][2] == "question"

def test_not_finished_is_asked_again_and_the_fallback_stays():
    tp = policy(fallback=2.0); d = of(run(tp, quiet(0.3), voice(1.5), quiet(0.2)), "draft"); n = 1
    while d: tp.listened("I", d[0][1]); a = run(tp, quiet(0.3)); d = of(a, "draft"); n += len(d); assert not of(a, "release") or not d
    a += run(tp, quiet(2.0)); assert n >= 2
    tp = policy(fallback=2.0); a = run(tp, quiet(0.3), voice(1.5), quiet(2.1)); assert of(a, "release")[0][2] == "fallback"

def test_a_late_letter_does_nothing():
    tp = policy(); d = of(run(tp, quiet(0.3), voice(1.5), quiet(0.2)), "draft"); run(tp, voice(0.5))
    assert tp.listened("H", d[0][1]) == [] and tp.in_utt

def test_model_failure_goes_back_to_the_turn_question():
    tp = policy(); d = of(run(tp, quiet(0.3), voice(1.5), quiet(0.2)), "draft"); tp.listened(None, d[0][1])
    ask = of(run(tp, quiet(0.1)), "ask"); assert ask
    assert of(tp.answer(0.95, 0.0, ask[0][1], ask[0][2]), "release")[0][2] == "model"

def test_short_utterance_is_judged_by_the_turn_question_and_confirmed():
    tp = policy(); ask = of(run(tp, quiet(0.3), voice(0.6), quiet(0.22)), "ask"); assert ask
    assert not of(tp.answer(0.95, 0.0, ask[0][1], ask[0][2]), "release")
    assert of(run(tp, quiet(0.6)), "release")[0][2] == "heard"

def test_a_busy_machine_answers_as_with_the_switch_off():
    tp = policy(); tp.bc_ok = False; acts = run(tp, quiet(0.3), voice(1.5), quiet(0.3)); assert of(acts, "ask") and not of(acts, "draft")

def test_side_gate_still_judges_what_comes_over_a_reply():
    tp = policy(side_gate=True); d = of(run(tp, quiet(0.3), voice(1.5), quiet(0.16)), "draft"); r = of(tp.listened("H", d[0][1]), "release")[0][1]
    r["said"] = "The weather today is"; T[0] += 3
    a = run(tp, voice(0.6)); side = of(a, "ask_side"); assert side; tp.answer_side(0.1, 0.0, side[0][1])
    a = run(tp, voice(1.0), quiet(0.3)); assert of(a, "ask") and not of(a, "draft")

def test_words():
    assert BC.parse("B Okay") == ("B", "Okay.") and BC.parse("A: 嗯") == ("A", "嗯。") and BC.parse("E Oh, nice!") == ("E", "Oh, nice!")
    assert BC.parse("H") == ("H", "") and BC.parse("B I will do that for you now") == ("B", "")
    assert BC.note("", ["Claro."]) == "" and "Okay." in BC.note("On my way.", ["Okay."])

def test_kept_words():
    s = BC.Sounds(clock=clock); a = np.ones(10, np.float32)
    s.keep("B", "Claro.", a, ""); assert not s.kept                     # nothing said yet: the language is not certain
    s.keep("B", "Okay.", a, "Sure thing."); s.keep("D", "Oh no.", a, "Sure thing."); assert list(s.kept) == ["B"]
    assert s.take("B", "Sure thing.")[0] == "Okay."
    s.made("Okay."); assert s.take("B", "Sure thing.") is None          # not twice in a row
    T[0] += 20; assert s.take("B", "好的，马上。") is None and s.take("B", "Sure thing.") is None   # another script; the fourth use is written anew
    assert s.take("B", "Sure thing.")[0] == "Okay." and s.take("D", "Sure thing.") is None

def test_gaps_and_load():
    s = BC.Sounds(clock=clock); assert s.due("B", 1500) and not s.due("B", 900); s.made("Okay."); T[0] += 3; assert s.due("B", 1500) and not s.due("A", 1500)
    l = BC.Load(2, clock=clock); l.talking(1); assert l.ok(3); l.talking(2); assert not l.ok(3) and l.ok(1); l.gone(2); assert l.ok(3)
    l.talking(2); T[0] += 30; assert l.ok(3)

def test_audio():
    x = np.concatenate([np.zeros(9000), np.full(40000, 0.3), np.zeros(9000)]).astype(np.float32); y = BC.trim(x)
    assert len(y) == 28800 and abs(y[-1]) < 1e-6 and BC.trim(np.zeros(100, np.float32)).size == 0
    f = [np.full(320, 0.1, np.float32)] * 100 + [np.zeros(320, np.float32)] * 25 + [np.full(320, 0.1, np.float32)] * 100; assert len(BC.last_sentence(f)) == 110

def test_scripts():
    for t, k in (("تمام.", "ar"), ("嗯嗯。", "zh"), ("うんうん", "ja"), ("네", "ko"), ("Да", "ru"), ("D'accord", "latin"), ("我用iPhone拍的", "zh"), ("", "latin")): assert BC.script_of(t) == k, t

def test_an_arabic_sound_is_not_kept_for_an_english_turn():
    s = BC.Sounds(clock=clock); s.keep("B", "تمام.", 1, "أنا بخير"); assert s.take("B", "Sure, I can do that.") is None and s.take("B", "أهلاً بك")[0] == "تمام."

def test_an_english_first_sound_in_a_chinese_session_is_left_out():
    assert BC.out_of_place("Mm-hm.", "", "zh") and not BC.out_of_place("嗯嗯。", "", "zh") and not BC.out_of_place("Хорошо.", "", "zh")
    assert not BC.out_of_place("Mm-hm.", "", "en") and not BC.out_of_place("Mm-hm.", "Sure, go on.", "zh")
