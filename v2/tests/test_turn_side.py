"""v2/core/turn.py: the side gate (SIDE_GATE=1) — backchannels and side talk over a reply, side talk with no reply around. Run: python3 -m pytest -q v2/tests"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core.turn import TurnConfig, TurnPolicy

SR = 16000
T = [0.0]
def clock(): return T[0]
def voice(sec, amp=0.1): n = int(sec * SR); return (amp * np.sin(2 * np.pi * 180 * np.arange(n) / SR)).astype(np.float32)
def quiet(sec): return np.zeros(int(sec * SR), np.float32)

def run(tp, x):
    acts = []
    for i in range(0, len(x), 320):
        T[0] += 0.02; acts += tp.feed(x[i:i + 320])
    return acts
def kinds(acts): return [a[0] for a in acts]

def playing_reply(cfg):
    """a session where the assistant has answered once and its reply is playing (said something)"""
    T[0] = 100.0; tp = TurnPolicy(cfg, clock=clock)
    acts = run(tp, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
    r = next(a[1] for a in acts if a[0] == "start")
    acts = tp.answer(0.95, 0.0, 0.8, tp.gen)
    assert ("release", r, "model") in acts
    r["said"] = "The weather in Melbourne today is sunny and"; r["a64"] = "A"
    T[0] += 3.0   # well past MERGE_T: a barge-in is not a premature reply
    return tp, r

def test_off_by_default_backchannel_stops_the_reply():
    tp, r = playing_reply(TurnConfig())
    acts = run(tp, voice(0.6))
    assert "ask_side" not in kinds(acts) and ("stop", r, "barge_in") in acts

def test_backchannel_over_a_reply_resumes_it():
    tp, r = playing_reply(TurnConfig(side_gate=True))
    acts = run(tp, voice(0.6))
    ask = [a for a in acts if a[0] == "ask_side"]; assert ask and ask[0][3] == r["said"]
    assert ("stop", r, "barge_in") not in acts                       # the barge-in waits for the side question
    acts = tp.answer_side(0.1, 0.05, ask[0][1])                      # not side talk: the barge-in goes ahead
    assert ("stop", r, "barge_in") in acts and tp.cut is not None
    acts = run(tp, quiet(0.25)); a = [x for x in acts if x[0] == "ask"][0]
    acts = tp.answer(0.1, 0.8, a[1], a[2], ps=0.05)                 # the check says: a backchannel
    res = [x for x in acts if x[0] == "resume"]; assert res
    assert res[0][1]["resume_said"] == r["said"] and res[0][2]["r"] is r and tp.reply is res[0][1] and not tp.in_utt

def test_side_talk_over_a_reply_does_not_stop_it():
    tp, r = playing_reply(TurnConfig(side_gate=True))
    acts = run(tp, voice(0.6)); ask = [a for a in acts if a[0] == "ask_side"][0]
    acts = tp.answer_side(0.05, 0.9, ask[1])
    assert acts == [] and tp.reply is r and tp.side_why == "side_early"
    acts = run(tp, np.concatenate([voice(0.8), quiet(2.0)]))         # it goes on, then silence: fallback drops it, the reply never stopped
    assert ("stop", r, "barge_in") not in acts and not any(a[0] == "release" for a in acts) and tp.reply is r

def test_idle_side_talk_needs_high_confidence_and_an_earlier_turn():
    for ps, before, dropped in ((0.95, True, True), (0.7, True, False), (0.95, False, False)):
        T[0] = 50.0; tp = TurnPolicy(TurnConfig(side_gate=True), clock=clock)
        acts = run(tp, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
        a = [x for x in acts if x[0] == "ask"][0]
        acts = tp.answer(0.02, 0.0, a[1], a[2], ps=ps, answered_before=before)
        assert (any(x[0] == "drop_short" for x in acts)) == dropped, (ps, before)
        assert not any(x[0] == "release" for x in acts)

def test_fallback_drops_side_talk_without_resume_when_off():
    tp, r = playing_reply(TurnConfig(side_gate=True, side_resume=False))
    acts = run(tp, voice(0.6)); ask = [a for a in acts if a[0] == "ask_side"][0]
    assert tp.answer_side(0.05, 0.9, ask[1]) == [] and tp.side_utt   # side talk: marked, the reply keeps playing
    acts = run(tp, quiet(2.0))                                       # the fallback drops it instead of answering, no resume
    assert any(x[0] == "drop_short" and x[1] == "side_gate" for x in acts) and not any(x[0] in ("resume", "release", "stop") for x in acts)

def test_side_idle_off_never_drops_without_a_reply():
    T[0] = 50.0; tp = TurnPolicy(TurnConfig(side_gate=True, side_idle=False), clock=clock)
    acts = run(tp, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
    a = [x for x in acts if x[0] == "ask"][0]
    acts = tp.answer(0.02, 0.0, a[1], a[2], ps=0.99, answered_before=True)
    assert not any(x[0] == "drop_short" for x in acts) and not tp.side_utt
