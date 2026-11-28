"""Synthesizes the sound design + music, mixes the narration over it, writes mix.wav."""
import json, pathlib
import numpy as np
import scipy.signal as ss
from scipy.io import wavfile

D = pathlib.Path(__file__).parent
VO = "vo2"  # Chatterbox narration (vo/ holds the older Piper take)
TL = json.loads((D / "timeline.json").read_text(encoding="utf-8"))
K, LN = TL["k"], TL["lines"]
SR = 44100
N = int((K["end"] + 0.5) * SR)
T = np.arange(N) / SR
rng = np.random.default_rng(3)
fx = np.zeros((N, 2))      # sound effects
mu = np.zeros((N, 2))      # music


def filt(x, kind, f, o=2):
    return ss.sosfilt(ss.butter(o, f, kind, fs=SR, output="sos"), x)


def noise(d):
    return rng.standard_normal(int(d * SR))


def brown(d):
    x = np.cumsum(rng.standard_normal(int(d * SR)))
    x = filt(x, "highpass", 20)
    return x / (np.abs(x).max() + 1e-9)


def env(n, a, r, shape=1.0):
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(0, t - a) / max(r, 1e-4))
    return e ** shape


def add(buf, sig, at, g=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N or len(sig) == 0:
        return
    if i < 0:
        sig, i = sig[-i:], 0
    sig = sig[: N - i] * g
    buf[i : i + len(sig), 0] += sig * np.sqrt((1 - pan) / 2) * 1.41
    buf[i : i + len(sig), 1] += sig * np.sqrt((1 + pan) / 2) * 1.41


def curve(pts):  # piecewise-linear automation over the whole timeline
    xs, ys = zip(*pts)
    return np.interp(T, xs, ys)


def tone(f, d, harm=(1,), decay=None):
    t = np.arange(int(d * SR)) / SR
    f = np.broadcast_to(f, t.shape) if np.ndim(f) else np.full(t.shape, f)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(ph * h) / h for h in harm)
    return x * (np.exp(-t / decay) if decay else 1)


def sm(a, b, t):
    k = np.clip((t - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


# ---------------- ambience: morning ----------------
morning = 1 - sm(K["darkStart"], K["darkEnd"], T)
air = filt(brown(K["end"] + 0.5)[:N], "lowpass", 500)
fx[:, 0] += air * 0.05 * morning
fx[:, 1] += np.roll(air, 3000) * 0.05 * morning
for _ in range(22):  # birds
    at = rng.uniform(0.3, K["darkStart"])
    for j in range(rng.integers(2, 5)):
        d = rng.uniform(0.05, 0.12)
        f0 = rng.uniform(2600, 4200)
        f = np.linspace(f0, f0 * rng.uniform(1.15, 1.5), int(d * SR))
        add(fx, tone(f, d) * env(int(d * SR), 0.01, d / 3), at + j * 0.13, 0.05, rng.uniform(-0.8, 0.8))

# door creak + close, walking steps
cr = filt(noise(0.7), "bandpass", [500, 1800]) * (0.6 + 0.4 * np.sin(2 * np.pi * 23 * np.arange(int(0.7 * SR)) / SR))
add(fx, cr * env(len(cr), 0.15, 0.25), 0.45, 0.08, -0.2)
add(fx, (tone(75, 0.4, decay=0.08) + filt(noise(0.4), "lowpass", 900) * env(int(0.4 * SR), 0.002, 0.03)), 5.0, 0.5)
for i in range(7):
    add(fx, filt(noise(0.08), "lowpass", 1200) * env(int(0.08 * SR), 0.003, 0.02), 1.5 + i * 0.45, 0.25, 0.1 * (-1) ** i)

# ---------------- storm ----------------
rumble_in = sm(K["darkStart"], K["thunder1"], T) * (1 - sm(K["thunder1"], K["thunder1"] + 1, T))
b = filt(brown(K["end"] + 0.5)[:N], "lowpass", 140)
fx[:, 0] += b * 0.5 * rumble_in
fx[:, 1] += b * 0.5 * rumble_in


def thunder(at, g):
    d = 5.0
    crack = filt(noise(0.5), "highpass", 1500) * env(int(0.5 * SR), 0.002, 0.06)
    roll = filt(brown(d), "lowpass", 220) * env(int(d * SR), 0.12, 1.4)
    am = 0.6 + 0.4 * np.abs(filt(rng.standard_normal(int(d * SR)), "lowpass", 6)) * 8
    mid = filt(noise(d), "bandpass", [80, 700]) * env(int(d * SR), 0.05, 0.9)
    add(fx, crack, at, 0.5 * g)
    add(fx, roll * np.clip(am, 0, 2) * 1.6 + mid * 0.25, at + 0.05, g, -0.15)
    add(fx, roll * 1.2, at + 0.12, 0.6 * g, 0.3)


thunder(K["thunder1"], 1.0)
thunder(K["thunder1"] + 0.35, 0.5)
thunder(K["thunder2"], 0.55)
thunder(K["thunder3"], 0.4)

rain_on = sm(K["rainStart"], K["rainStart"] + 1.5, T) * (1 - sm(LN[11]["s"] + 1, K["rainEnd"], T))
rain_on *= 1 - (sm(K["fbStart"] - 0.3, K["fbStart"], T) * (1 - sm(K["fbEnd"], K["fbEnd"] + 0.4, T)))
rain_on *= 1 - sm(LN[6]["s"], LN[6]["s"] + 1, T) * 0.35 * (1 - sm(K["fbEnd"], K["fbEnd"] + 1, T))
for ch in (0, 1):
    r = filt(rng.standard_normal(N), "bandpass", [500, 9000]) * 0.11 + filt(rng.standard_normal(N), "lowpass", 600) * 0.12
    fx[:, ch] += r * rain_on
drops = np.zeros(N)
idx = rng.integers(0, N, 9000)
drops[idx] = rng.uniform(-1, 1, len(idx))
drops = filt(drops, "bandpass", [1500, 6000])
fx[:, 0] += drops * 0.35 * rain_on
fx[:, 1] += np.roll(drops, 777) * 0.35 * rain_on

# running splashes
t = K["runStart"]
while t < K["arrive"]:
    s = filt(noise(0.12), "bandpass", [700, 4000]) * env(int(0.12 * SR), 0.004, 0.035)
    add(fx, s + tone(90, 0.12, decay=0.03) * 0.5, t, 0.35, rng.uniform(-0.2, 0.2))
    t += np.pi / 11

# ---------------- bus ----------------
def engine(d, f0, f1):
    f = np.linspace(f0, f1, int(d * SR)) * (1 + 0.01 * np.sin(np.arange(int(d * SR)) / SR * 2 * np.pi * 7))
    x = tone(f, d, harm=(1, 2, 3, 4, 5, 6))
    return filt(x, "lowpass", 500) + filt(noise(d), "lowpass", 300) * 0.4


idle_start = LN[3]["s"] + 1.5
idle = engine(K["busGo"] - idle_start, 38, 38) * curve([(0, 0), (idle_start, 0), (idle_start + 1, 1), (999, 1)])[int(idle_start * SR):int(K["busGo"] * SR)]
add(fx, idle, idle_start, 0.22, 0.3)
hiss = filt(noise(0.7), "highpass", 2500) * env(int(0.7 * SR), 0.02, 0.2)
add(fx, hiss, K["doorClose"] - 0.45, 0.35, 0.4)
add(fx, tone(110, 0.3, decay=0.06) + filt(noise(0.3), "lowpass", 1500) * env(int(0.3 * SR), 0.001, 0.02), K["doorClose"], 0.4, 0.4)
go = engine(9, 38, 95)
go *= np.concatenate([np.ones(int(2.5 * SR)), np.linspace(1, 0, len(go) - int(2.5 * SR)) ** 2])
add(fx, filt(go, "lowpass", 700), K["busGo"], 0.32, 0.5)
# "missed it" hit
add(fx, tone(np.linspace(70, 40, int(1.5 * SR)), 1.5, decay=0.5), K["arrive"] + 0.1, 0.35)

# ---------------- music ----------------
def pad(freqs, d, g, lfo=0.15, bright=1200):
    t = np.arange(int(d * SR)) / SR
    x = np.zeros_like(t)
    for f in freqs:
        for det in (-0.6, 0.6):
            x += ss.sawtooth(2 * np.pi * (f + det) * t) * 0.5
    x = filt(x, "lowpass", bright)
    return x * g * (0.8 + 0.2 * np.sin(2 * np.pi * lfo * t))


def place(buf, sig, a, b, fade=1.5, pan=0):
    n = int((b - a) * SR)
    sig = sig[:n]
    e = np.minimum(1, np.minimum(np.arange(len(sig)), len(sig) - np.arange(len(sig))) / (fade * SR))
    add(buf, sig * e, a, 1, pan)


place(mu, pad([261.6, 329.6, 392, 493.9], K["darkEnd"], 0.025, bright=2200), 0, K["darkEnd"] - 1, 1.2)
place(mu, pad([110, 164.8, 261.6], 40, 0.045, bright=700), K["thunder1"], K["fbStart"], 2.5)
place(mu, pad([55], 40, 0.06, bright=200), LN[5]["s"], K["fbStart"], 3)
# mystery pulse when the "virtual world" is mentioned
t = LN[6]["s"] - 0.2
while t < K["fbStart"] - 0.3:
    add(mu, tone(880, 0.18, harm=(1, 3), decay=0.05), t, 0.06, 0.3 * np.sin(t * 5))
    t += 0.25
# glitch bleeps + power-down
for i in range(40):
    at = rng.uniform(K["glitchStart"], K["glitchEnd"])
    d = rng.uniform(0.03, 0.12)
    x = ss.square(2 * np.pi * rng.choice([220, 440, 660, 1320, 1760]) * np.arange(int(d * SR)) / SR)
    add(fx, x * env(int(d * SR), 0.002, d), at, 0.07, rng.uniform(-1, 1))
crush = np.repeat(rng.uniform(-1, 1, int(3 * SR / 40) + 1), 40)[: int(3 * SR)] * env(int(3 * SR), 0.3, 1.2)
add(fx, filt(crush, "bandpass", [300, 5000]), K["glitchStart"] + 0.2, 0.12)
add(fx, tone(np.geomspace(900, 40, int(1.6 * SR)), 1.6, harm=(1, 2, 3)) * env(int(1.6 * SR), 0.01, 0.8), K["glitchStart"] + 1.8, 0.18)
# whoosh into/out of flashback
for at in (K["fbStart"], K["fbEnd"]):
    w = filt(noise(1.4), "bandpass", [300, 3000]) * np.sin(np.linspace(0, np.pi, int(1.4 * SR))) ** 2
    add(fx, w, at - 0.8, 0.45)
    add(fx, tone(np.geomspace(2000, 4000, int(0.8 * SR)), 0.8, decay=0.3), at, 0.05)
# flashback: music box + clock + room tone
mel = [76, 79, 81, 79, 76, 74, 72, 74, 76, 72, 69, 71, 72, 76, 74, 72, 71, 69, 71, 72, 76, 79, 77, 76]
t = K["fbStart"] + 0.6
for n in mel * 2:
    if t > K["fbEnd"] - 0.8:
        break
    f = 440 * 2 ** ((n - 69) / 12)
    x = tone(f, 1.8, harm=(1, 2.01, 3.98), decay=0.45)
    add(mu, x, t, 0.06, 0.2)
    add(mu, x, t + 0.23, 0.02, -0.4)  # echo
    t += 0.42
t = K["fbStart"] + 0.3
while t < K["fbEnd"] - 0.3:
    add(fx, filt(noise(0.03), "bandpass", [2000, 6000]) * env(int(0.03 * SR), 0.001, 0.006), t, 0.12, -0.6)
    t += 1.0
place(mu, pad([146.8, 220, 349.2], 25, 0.02, bright=900), K["fbStart"] + 0.2, K["fbEnd"], 2)

# back at the stop: darker drone, fast ticking, heartbeat
place(mu, pad([73.4, 110, 174.6], 30, 0.05, bright=500), K["fbEnd"], K["freeze"], 2)
t = K["fbEnd"] + 0.4
while t < LN[10]["e"] + 0.3:
    add(fx, filt(noise(0.025), "bandpass", [2500, 7000]) * env(int(0.025 * SR), 0.001, 0.005), t, 0.18, 0.4)
    t += 0.25
t, bpm = LN[10]["s"], 62
while t < K["freeze"] - 0.05:
    for o, g in ((0, 1), (0.16, 0.7)):
        add(fx, tone(np.linspace(65, 40, int(0.25 * SR)), 0.25) * env(int(0.25 * SR), 0.005, 0.06), t + o, 0.4 * g)
    bpm = 62 + 48 * sm(LN[10]["s"], K["freeze"], t)
    t += 60 / bpm

# snow: wind + shimmer
snow_on = sm(K["snowStart"], K["snowStart"] + 3, T) * (1 - sm(K["freeze"] - 0.02, K["freeze"], T))
for ch in (0, 1):
    w = filt(rng.standard_normal(N), "bandpass", [250, 1200])
    w *= 0.5 + 0.5 * np.sin(2 * np.pi * (0.13 + 0.05 * ch) * T + ch)
    fx[:, ch] += w * 0.07 * snow_on
shim = pad([659.3, 987.8, 1318.5], K["end"] - K["snowStart"], 0.012, lfo=0.5, bright=4000)
place(mu, shim, K["snowStart"], K["freeze"], 2.5)
# magic chime as the note falls
for i, n in enumerate([84, 88, 91, 96, 91, 95, 100]):
    add(mu, tone(440 * 2 ** ((n - 69) / 12), 2.5, harm=(1, 2.76, 5.4), decay=0.7), K["noteFall"] + i * 0.11, 0.05, -0.6 + i * 0.2)
add(fx, filt(noise(1.5), "highpass", 3000) * np.sin(np.linspace(0, np.pi, int(1.5 * SR))) ** 3, K["noteFall"], 0.15)
add(fx, filt(noise(0.1), "bandpass", [1500, 5000]) * env(int(0.1 * SR), 0.003, 0.03), K["noteLand"] - 0.3, 0.15)


def rustle(d):
    x = np.zeros(int(d * SR))
    i = rng.integers(0, len(x), int(d * 400))
    x[i] = rng.uniform(-1, 1, len(i))
    return filt(x, "bandpass", [1200, 7000]) * 6


add(fx, rustle(0.5) * env(int(0.5 * SR), 0.05, 0.2), K["pick"] + 0.1, 0.25)
add(fx, rustle(1.2) * env(int(1.2 * SR), 0.3, 0.5), K["unfold"], 0.3)
# riser into the freeze
rd = 3.0
ris = filt(noise(rd), "highpass", 1500) * np.linspace(0, 1, int(rd * SR)) ** 3
add(fx, ris + tone(np.geomspace(150, 900, int(rd * SR)), rd) * np.linspace(0, 1, int(rd * SR)) ** 2 * 0.3, K["freeze"] - rd, 0.3)

# hard cut on freeze, then impact and a quiet tail
gate = 1 - sm(K["freeze"] - 0.03, K["freeze"], T)
fx *= gate[:, None]
mu *= gate[:, None]
add(fx, tone(np.geomspace(60, 28, int(3 * SR)), 3, harm=(1, 2)) * env(int(3 * SR), 0.003, 0.9), K["freeze"], 0.45)
add(fx, filt(noise(1.2), "lowpass", 2000) * env(int(1.2 * SR), 0.002, 0.15), K["freeze"], 0.5)
add(mu, tone(1760, 3.5, harm=(1, 2.0), decay=1.2), K["freeze"], 0.05)
place(mu, pad([55, 82.4], 6, 0.05, bright=300), K["freeze"] + 0.4, K["end"] + 0.4, 1.0)
add(fx, filt(noise(0.8), "bandpass", [400, 4000]) * np.sin(np.linspace(0, np.pi, int(0.8 * SR))) ** 2, K["freeze"] + 1.1, 0.3)
add(mu, tone(1318.5, 2, harm=(1, 3), decay=0.5), K["freeze"] + 1.45, 0.05)

# ---------------- narration ----------------
vo = np.zeros(N)
for i, l in enumerate(LN):
    sr, x = wavfile.read(D / VO / f"{i:02d}.wav")
    x = x.astype(float) / 32768
    x = ss.resample_poly(x, SR, sr)
    x = filt(x, "highpass", 90)
    a = int(l["s"] * SR)
    vo[a : a + len(x)] += x[: N - a]
ir = rng.standard_normal(int(0.45 * SR)) * np.exp(-np.arange(int(0.45 * SR)) / SR / 0.09)
wet = ss.fftconvolve(vo, ir)[:N]
vo = vo + wet / np.abs(wet).max() * np.abs(vo).max() * 0.12
vo /= np.abs(vo).max()
# duck music/effects under the voice
act = np.convolve((np.abs(vo) > 0.02).astype(float), np.ones(int(0.3 * SR)) / (0.3 * SR), "same")
duck = 1 - 0.45 * np.clip(act * 3, 0, 1)
mix = (fx * 0.8 + mu * 1.3) * duck[:, None] + vo[:, None] * 0.9
mix = np.tanh(mix * 1.1) * 0.95
wavfile.write(D / "mix.wav", SR, (mix * 32767).astype(np.int16))
print("ok", mix.shape[0] / SR)
