"""回声识别（2026-11-30）：拿网关自己下发的音频当参考，判断上行里哪些 20 ms 帧是她自己的声音被设备录回来。

做法：参考和上行都按 20 ms 取对数能量（dB），每 0.2 s 用最近 1.2 s 的上行能量包络和参考包络在 0–1.6 s 的延迟范围内
求相关，找回声延迟 lag 和增益 offset；相关够高（≥ ECHO_CORR）时，上行帧能量不超过“参考(t-lag)+offset+MARGIN”的就判为回声。
用户声音明显盖过回声（双讲）时不判回声，正常打断不受影响。判成回声的帧衰减 30 dB 再往下送（不送给 ASR / 引擎 / 停播判断）。
"""
from __future__ import annotations
import os
from collections import deque
import numpy as np

FR = 320                                   # 20 ms @ 16 kHz
DT = 0.02
MAX_LAG = float(os.environ.get("SOPHON_LIVE_ECHO_MAXLAG", "1.6"))
WIN = float(os.environ.get("SOPHON_LIVE_ECHO_WIN", "1.2"))
CORR = float(os.environ.get("SOPHON_LIVE_ECHO_CORR", "0.55"))
MARGIN = float(os.environ.get("SOPHON_LIVE_ECHO_MARGIN_DB", "6"))
ATTEN = float(os.environ.get("SOPHON_LIVE_ECHO_ATTEN", "0.0"))
FLOOR = -60.0
VOICED = -42.0                              # dBFS：参考帧比这个响才算她在出声


def _db(x: np.ndarray) -> np.ndarray:
    return np.maximum(FLOOR, 20 * np.log10(np.sqrt((x * x).mean(-1)) + 1e-6))


class EchoGate:
    def __init__(self):
        self.ref_t: deque = deque(); self.ref_e: deque = deque()
        self.mic_t: deque = deque(); self.mic_e: deque = deque()
        self.mic_rem = np.zeros(0, np.float32); self.ref_rem = np.zeros(0, np.float32); self.ref_tn = None
        self.lag = None; self.corr = 0.0; self.off = 0.0; self.t_eval = 0.0
        self.n_frames = 0; self.n_echo = 0; self.lags: list = []

    # ---------------------------------------------------------------- 下行参考：每发出一帧调用一次（f32 16 kHz，含静音帧）
    def ref(self, x: np.ndarray, t: float) -> None:
        x = np.concatenate([self.ref_rem, x]) if self.ref_rem.size else x
        n = x.size // FR; self.ref_rem = x[n * FR:].copy()
        if not n:
            return
        e = _db(x[: n * FR].reshape(n, FR))
        t0 = t if self.ref_tn is None or t - self.ref_tn > 0.5 else max(t, self.ref_tn)   # 按发送节奏铺开时间轴
        for i in range(n):
            self.ref_t.append(t0 + i * DT); self.ref_e.append(float(e[i]))
        self.ref_tn = t0 + n * DT
        lim = t - (MAX_LAG + WIN + 2.0)
        while self.ref_t and self.ref_t[0] < lim:
            self.ref_t.popleft(); self.ref_e.popleft()

    def _ref_at(self, ts: np.ndarray) -> np.ndarray:
        if not self.ref_t:
            return np.full(ts.shape, FLOOR)
        rt = np.fromiter(self.ref_t, float); re_ = np.fromiter(self.ref_e, float)
        idx = np.clip(np.searchsorted(rt, ts), 0, rt.size - 1)
        out = re_[idx]
        out[(ts < rt[0] - DT) | (ts > rt[-1] + DT)] = FLOOR
        return out

    def _estimate(self, now: float) -> None:
        n = int((WIN if self.lag is not None else 0.6) / DT)    # 还没锁定延迟时用短窗口，尽快收敛
        if len(self.mic_e) < n:
            return
        mt = np.fromiter(self.mic_t, float)[-n:]; me = np.fromiter(self.mic_e, float)[-n:]
        best, bl = -1.0, None
        for L in range(2, int(MAX_LAG / DT) + 1):
            r = self._ref_at(mt - L * DT)
            if (r > VOICED).sum() < n // 4 or r.std() < 3 or me.std() < 1.5:
                continue
            c = float(np.corrcoef(me, r)[0, 1])
            if c > best:
                best, bl = c, L
        if bl is None:
            return                                           # 她没出声 / 上行太平：不更新，保留上次锁定的延迟
        r = self._ref_at(mt - bl * DT); v = r > VOICED
        if best >= CORR:
            off = float(np.median(me[v] - r[v]))
            if self.lag is not None and best < self.corr and abs(bl - self.lag) > 5:
                pass                                         # 新估计不如旧的稳：保留旧 lag
            else:
                self.lag = bl
            self.off = off if self.corr < CORR else 0.8 * self.off + 0.2 * off
            self.lags.append(self.lag)
        self.corr = 0.7 * self.corr + 0.3 * best

    # ---------------------------------------------------------------- 上行：返回 (处理后的音频, 本块判成回声的帧数)
    def mic(self, a: np.ndarray, t: float) -> tuple[np.ndarray, int]:
        x = np.concatenate([self.mic_rem, a]) if self.mic_rem.size else a
        n = x.size // FR; self.mic_rem = x[n * FR:].copy()
        out = x[: n * FR].copy()
        if not n:
            return out, 0
        fr = out.reshape(n, FR); e = _db(fr)
        ts = t - (n - 1 - np.arange(n)) * DT
        for i in range(n):
            self.mic_t.append(float(ts[i])); self.mic_e.append(float(e[i]))
        while len(self.mic_t) > int((WIN + 1.0) / DT):
            self.mic_t.popleft(); self.mic_e.popleft()
        self.n_frames += n
        if not self.ref_t or self.ref_t[-1] < t - MAX_LAG - 0.5:     # 她最近没出声：不判
            return out, 0
        if t - self.t_eval >= 0.2:
            self.t_eval = t; self._estimate(t)
        if self.lag is None or self.corr < CORR:
            return out, 0
        pred = self._ref_at(ts - self.lag * DT)
        echo = (pred > VOICED) & (e <= pred + self.off + MARGIN) & (e > FLOOR + 5)
        k = int(echo.sum())
        if k:
            fr[echo] *= ATTEN
            self.n_echo += k
        return out, k

    def summary(self) -> str:
        lag = f"{np.median(self.lags) * DT * 1000:.0f} ms" if self.lags else "-"
        return f"echo frames {self.n_echo}/{self.n_frames} lag~{lag} corr={self.corr:.2f}"
