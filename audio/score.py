"""KEEP WARM - original score, sampled orchestra performance (own sampler), synthesised SFX and mix."""
import numpy as np, soundfile as sf, glob, os, re, math
from scipy.signal import resample, butter, sosfilt, sosfiltfilt, fftconvolve
from pedalboard import Pedalboard, Compressor, Limiter, HighpassFilter, LowpassFilter, HighShelfFilter, LowShelfFilter, PeakFilter
SR = 48000
DUR = 21.2
N = int(SR * DUR)
rng = np.random.default_rng(2024)
NN = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11, 'Bb': 10, 'Eb': 3, 'Ab': 8, 'Db': 1, 'Gb': 6}
FPS = 24.0
LEN = {1: 78, 2: 74, 3: 56, 4: 84, 5: 104, 6: 84}
START = {}
_t = 0
for s in range(1, 7):
    START[s] = _t / FPS; _t += LEN[s]
OFF5 = 6


def T(shot, frame):
    """film time (s) of an authored frame"""
    if shot == 5: frame = frame - OFF5
    return START[shot] + (frame - 1) / FPS


def midi(n):
    m = re.match(r'([A-G](?:#|b)?)(-?\d)', n)
    return (int(m[2]) + 1) * 12 + NN[m[1]]


# ---------------------------------------------------------------- sampler
class Inst:
    cache = {}

    def __init__(self, pattern, offset, name_re=r'_([A-G]#?)(\d)(?:_|\.)', thr=0.012, pre=0.0, mode='rms'):
        self.mode = mode
        self.s = {}
        for p in sorted(glob.glob('samples/' + pattern)):
            m = re.search(name_re, os.path.basename(p))
            if not m: continue
            k = (int(m[2]) + 1) * 12 + NN[m[1]] + offset
            self.s.setdefault(k, p)
        self.thr = thr; self.pre = pre
        assert self.s, pattern

    def get(self, k):
        p = self.s[k]
        if p not in Inst.cache:
            x, sr = sf.read(p, always_2d=True)
            if x.shape[1] == 1: x = np.repeat(x, 2, 1)
            x = x[:, :2]
            e = np.abs(x).max(1); pk = e.max()
            i0 = int(np.argmax(e > self.thr * pk * 2))
            x = x[max(0, i0 - int(0.004 * sr)):]
            ref = np.sqrt(np.mean(x[int(0.1 * sr):int(1.5 * sr)] ** 2)) + 1e-6
            Inst.cache[p] = (x / pk * 0.34, sr) if self.mode == 'peak' else (x / ref * 0.08, sr)
        return Inst.cache[p]

    def note(self, pitch, dur, gain=1.0, att=0.02, rel=0.25, cents=0.0, start=0.0, dyn=None):
        k = min(self.s, key=lambda q: abs(q - pitch) + (0.01 if q > pitch else 0))
        x, sr = self.get(k)
        ratio = 2 ** ((pitch - k + cents / 100) / 12) * sr / SR
        need = int((dur + rel + 0.05) * SR)
        src = int(need * ratio) + 8
        a = int(start * sr)
        seg = x[a:a + src]
        n_out = int(len(seg) / ratio)
        pad = 256
        segp = np.concatenate([np.zeros((pad, 2)), seg, np.zeros((pad, 2))])
        pos = pad + np.arange(n_out) * ratio
        i = pos.astype(int); f = (pos - i)[:, None]
        y0, y1, y2, y3 = segp[i - 1], segp[i], segp[i + 1], segp[i + 2]
        y = y1 + 0.5 * f * (y2 - y0 + f * (2 * y0 - 5 * y1 + 4 * y2 - y3 + f * (3 * (y1 - y2) + y3 - y0)))
        n = min(len(y), need); y = y[:n]
        t = np.arange(n) / SR
        env = np.clip(t / max(att, 1e-3), 0, 1); env = env * env * (3 - 2 * env)
        r = np.clip((dur + rel - t) / rel, 0, 1); env = env * r * r * (3 - 2 * r)
        if dyn is not None:
            env = env * np.interp(t / max(dur, 1e-3), np.linspace(0, 1, len(dyn)), dyn)
        tail = min(n, 400); env[-tail:] *= np.linspace(1, 0, tail)
        return y * env[:, None] * gain


def place(bus, y, t, pan=0.0):
    i = int(round(t * SR))
    if i < 0: y = y[-i:]; i = 0
    n = min(len(y), len(bus) - i)
    if n <= 0: return
    a = (pan + 1) * math.pi / 4
    bus[i:i + n, 0] += y[:n, 0] * math.cos(a) * 1.414
    bus[i:i + n, 1] += y[:n, 1] * math.sin(a) * 1.414


S = 'Strings/'
violin = Inst(S + 'Violin Section/susVib/*_v1.wav', 12)
violinF = Inst(S + 'Violin Section/susVib/*_v2.wav', 12)
vtrem = Inst(S + 'Violin Section/Trem/*_v1.wav', 12)
viola = Inst(S + 'Viola Section/susvib/*_v1_1.wav', 12)
violaF = Inst(S + 'Viola Section/susvib/*_v2_1.wav', 12)
cello = Inst(S + 'Cello Section/susvib/*_v1_1.wav', 12)
celloF = Inst(S + 'Cello Section/susvib/*_v3_1.wav', 12)
ctrem = Inst(S + 'Cello Section/trem/*_v1_1.wav', 12)
bass = Inst(S + 'Solo Contrabass/SusVib/*.wav', 12)
harp = Inst(S + 'Harp/*.wav', 0, mode='peak')
flute = Inst('Woodwinds/Flute/susvib/*_1.wav', 12)
oboe = Inst('Woodwinds/Oboe/Vib/*.wav', 12)
horn = Inst('Brass/F Horn/sus/*_v1_1.wav', 12)
hornF = Inst('Brass/F Horn/sus/*_v2_1.wav', 12)
glock = Inst('Percussion/Glock/*.wav', 12, mode='peak')


def piano_inst():
    fs = sorted(glob.glob('samples/Keys/Upright Piano/*dyn1*.wav'))
    it = Inst.__new__(Inst); it.s = {}; it.thr = 0.012; it.pre = 0; it.mode = 'peak'
    import numpy as _n
    for p in fs:
        m = re.search(r'_(\d{3})\.wav', p); it.s[int(m[1]) * 2 + 21] = p
    return it


piano = piano_inst()

BUS = {k: np.zeros((N, 2)) for k in ('str', 'low', 'wood', 'brass', 'harp', 'glock', 'piano', 'perc')}
PAN = {'violin': -0.38, 'viola': 0.16, 'cello': 0.36, 'bass': 0.46, 'harp': -0.30, 'flute': -0.08, 'oboe': 0.10, 'horn': -0.22, 'glock': 0.22, 'piano': 0.05}


def hum(x=0.008): return rng.normal() * x


def ens(inst, bus, who, n, t, d, g=1.0, att=0.10, rel=0.35, dyn=None, layers=2, start=0.0):
    for j in range(layers):
        y = inst.note(midi(n), d, g / math.sqrt(layers), att, rel, cents=(j * 2 - layers + 1) * 5 + rng.normal() * 1.5, start=start + 0.02 * j, dyn=dyn)
        place(BUS[bus], y, t + hum(0.006) + 0.008 * j, PAN[who] + (j - (layers - 1) / 2) * 0.22)


def hp(n, t, g=1.0, d=2.2): place(BUS['harp'], harp.note(midi(n), d, g, 0.001, 0.9, cents=rng.normal() * 1.2), t + hum(0.004), PAN['harp'] + (midi(n) - 70) * 0.008)
def gl(n, t, g=1.0, d=2.4): place(BUS['glock'], glock.note(midi(n), d, g, 0.001, 0.8), t + hum(0.002), PAN['glock'])
def pn(n, t, d, g=1.0): place(BUS['piano'], piano.note(midi(n), d, g, 0.002, 0.5), t + hum(0.006), PAN['piano'] + (midi(n) - 66) * 0.01)


def chord(notes, t, d, g=1.0, att=0.2, rel=0.5, dyn=None, forte=False):
    """voiced low->high across bass / cello / viola / violins"""
    for n in notes:
        m = midi(n)
        if m < 41: ens(bass, 'low', 'bass', n, t, d, g * 1.0, att, rel, dyn, 1)
        elif m < 53: ens(celloF if forte else cello, 'low', 'cello', n, t, d, g, att, rel, dyn)
        elif m < 65: ens(violaF if forte else viola, 'str', 'viola', n, t, d, g * 0.9, att, rel, dyn)
        else: ens(violinF if forte else violin, 'str', 'violin', n, t, d, g * 0.85, att, rel, dyn)


# ================================================================= KEY MOMENTS
t_enter, t_hit = T(1, 37), T(1, 56.6)
t_s2, t_s3, t_s4, t_s5, t_s6 = (START[i] for i in (2, 3, 4, 5, 6))
BEATS = [(T(2, f), a) for f, a in ((5, .8), (24, .7), (43, .6), (62, .5))] + [(T(3, f), a) for f, a in ((3, .7), (17, .38), (46, .34))] + \
        [(T(4, f), a) for f, a in ((7, .55), (26, .45), (46, .30), (64, .16))] + [(T(5, f), a) for f, a in ((10, .50), (24, .72), (37, .9), (49, 1.0))] + \
        [(T(6, f), a) for f, a in ((6, .30), (34, .42), (54, .36), (74, .34))]
STEPS1 = [T(1, -9 + (i + 1) * 11 - 0.4) for i in range(4)]
STEPS2 = [T(2, 6 + (i + 1) * 5.4 - 0.4) for i in range(7)]
STEPS4 = [T(4, 3 + (i + 1) * 5.6 - 0.4) for i in range(6)]
t_boop = T(5, 88.2); t_joy = T(5, 94); t_out = T(5, 56); t_rise = T(5, 60); t_snug = T(6, 36)


def score():
    # ---------------------------------------------------------- 1. ALONE  (D minor, the theme in the cold)
    up = [0.35, 0.8, 1.0]
    ens(ctrem, 'low', 'cello', 'D2', -0.05, 2.45, 0.80, 0.5, 0.6, [0.5, 0.8, 1.15])
    ens(ctrem, 'low', 'cello', 'A2', -0.05, 2.45, 0.55, 0.6, 0.6, [0.4, 0.7, 1.1])
    ens(bass, 'low', 'bass', 'D2', 0.0, 2.4, 0.85, 0.5, 0.6, [0.7, 0.9, 1.1], 1)
    ens(vtrem, 'str', 'violin', 'A4', 0.25, 2.1, 0.42, 0.9, 0.35, [0.3, 0.7, 1.4])
    ens(vtrem, 'str', 'violin', 'A#4', 1.05, 1.3, 0.34, 0.7, 0.3, [0.2, 0.8, 1.5])
    for n, t, d in (('A2', 0.20, 0.52), ('D3', 0.66, 0.50), ('E3', 1.08, 0.46), ('F3', 1.46, 0.95)):
        ens(celloF, 'low', 'cello', n, t - 0.05, d, 0.85, 0.11, 0.30, [0.8, 1.0, 0.85])
        if n in ('E3', 'F3'): ens(horn, 'brass', 'horn', n, t - 0.04, d, 0.32, 0.12, 0.35, None, 1)
    # falling star : descending glitter
    fall = ['A6', 'F6', 'E6', 'D6', 'A5', 'F5', 'E5', 'D5', 'A4', 'F4', 'E4', 'D4']
    for i, n in enumerate(fall):
        tt = t_enter + 0.10 + (t_hit - t_enter - 0.16) * (i / (len(fall) - 1)) ** 0.92
        hp(n, tt, 0.42 + 0.035 * i, 0.8)
        if i % 2 == 0: gl(n, tt, 0.16, 1.0)
    # ---------------------------------------------------------- 2. FOUND (Bbmaj7 -> Gm9, curious)
    chord(['A#2', 'F3', 'A3', 'D4'], t_s2 - 0.10, 1.65, 0.42, 0.45, 0.6, [0.6, 1.0, 0.8])
    chord(['G2', 'D3', 'A#3', 'A4'], t_s2 + 1.62, 1.45, 0.44, 0.35, 0.6, [0.7, 1.0, 0.9])
    for n, t in zip(('D4', 'A4', 'F4', 'D5', 'A4', 'F5', 'D5'), STEPS2):
        hp(n, t, 0.50, 0.9)
    for (t, a) in BEATS[:4]:
        gl('A5', t, 0.17 * a / 0.8, 1.6)
    for n, t, d in (('A4', T(2, 51), 0.26), ('D5', T(2, 56.5), 0.28), ('E5', T(2, 63), 0.72)):
        place(BUS['wood'], flute.note(midi(n), d, 0.50, 0.05, 0.22), t - 0.04, PAN['flute'])
    # ---------------------------------------------------------- 3. WORRY (the light is failing)
    chord(['G2', 'A#3', 'D4'], t_s3 - 0.08, 0.80, 0.46, 0.2, 0.35)
    chord(['E3', 'G3', 'A#3'], t_s3 + 0.62, 1.00, 0.52, 0.16, 0.4, [0.7, 1.1, 1.1])
    chord(['A2', 'E3', 'G3', 'D4'], t_s3 + 1.52, 0.88, 0.52, 0.2, 0.5, [0.9, 1.0, 0.5])
    for n, t, d, g in (('D5', t_s3 + 0.05, 0.62, .42), ('E5', T(3, 17), 0.42, .50), ('F5', T(3, 26), 0.50, .58), ('G5', T(3, 37), 0.50, .64), ('A5', T(3, 46.5), 0.55, .46)):
        ens(violin, 'str', 'violin', n, t - 0.06, d, g, 0.09, 0.32, [0.8, 1.05, 0.8])
    ens(vtrem, 'str', 'violin', 'A#4', T(3, 18), 1.25, 0.30, 0.3, 0.4, [0.4, 1.2, 0.5])
    # ---------------------------------------------------------- 4. KEEP WARM (tender piano; then nothing)
    for notes, t, d in ((('D3', 'A3'), 0.10, 0.9), (('A#2', 'F3'), 0.86, 0.85), (('C3', 'G3'), 1.50, 0.7), (('F2', 'C3', 'A3'), T(4, 50) - t_s4, 1.3)):
        for j, n in enumerate(notes): pn(n, t_s4 + t + 0.018 * j, d, 0.46)
    for n, t, d in (('A4', 0.12, .42), ('D5', 0.48, .42), ('E5', 0.84, .42), ('F5', 1.20, .60), ('E5', 1.66, .45), ('C5', T(4, 50) - t_s4, 1.0)):
        pn(n, t_s4 + t, d, 0.62)
    chord(['D3', 'A3'], t_s4 - 0.05, 0.95, 0.30, 0.3, 0.5); chord(['A#2', 'F3', 'D4'], t_s4 + 0.84, 1.2, 0.30, 0.3, 0.5)
    chord(['F2', 'C3', 'A3'], T(4, 50) - 0.03, 0.75, 0.30, 0.12, 0.6, [1, 0.8, 0.4])
    # wiggle : tiny harp tickles on the extremes of the shuffle
    for i, n in enumerate(('F4', 'A4', 'C5', 'F5')):
        hp(n, T(4, 51.5 + (0.25 + 0.5 * i) * 24 / 2.35), 0.50 - 0.06 * i, 0.5)
    ens(violin, 'str', 'violin', 'A5', T(4, 62), 0.80, 0.24, 0.35, 0.50, [0.9, 0.8, 0.25])
    # ---------------------------------------------------------- 5. THE GLOW (each heartbeat adds a layer)
    b = [T(5, f) for f in (10, 24, 37, 49)]
    ens(cello, 'low', 'cello', 'D2', b[1], t_out - b[1] + 0.2, 0.55, 0.35, 0.4, [0.4, 0.8, 1.2])
    ens(cello, 'low', 'cello', 'A2', b[1] + 0.05, t_out - b[1] + 0.15, 0.45, 0.35, 0.4, [0.4, 0.8, 1.2])
    ens(viola, 'str', 'viola', 'D4', b[2], t_out - b[2] + 0.2, 0.50, 0.25, 0.4, [0.5, 1.0, 1.3])
    ens(viola, 'str', 'viola', 'A3', b[2], t_out - b[2] + 0.2, 0.45, 0.25, 0.4, [0.5, 1.0, 1.3])
    ens(vtrem, 'str', 'violin', 'A4', b[3] - 0.15, t_out - b[3] + 0.32, 0.42, 0.25, 0.2, [0.3, 0.9, 1.5])
    for i, (tt, n) in enumerate(zip(b, ('A4', 'A4', 'D5', 'A5'))): gl(n, tt, 0.12 + 0.06 * i, 1.5)
    for i, n in enumerate(('D3', 'A3', 'D4', 'F#4', 'A4', 'D5', 'F#5', 'A5', 'D6')):
        hp(n, t_out - 0.30 + 0.048 * i, 0.46 + 0.03 * i, 1.8)
    # D MAJOR bloom, theme transformed  A - D - E - F#
    L = t_boop - t_out
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], t_out - 0.04, L * 0.60, 0.64, 0.16, 0.35, [0.7, 1.0, 1.05])
    chord(['G2', 'B2', 'D3', 'G3', 'B3', 'D4'], t_out + L * 0.58, L * 0.36, 0.60, 0.14, 0.22, [0.9, 1.1, 0.7])
    mel = [('A4', 0.00, 0.26), ('D5', 0.25, 0.26), ('E5', 0.49, 0.22), ('F#5', 0.70, 0.27)]
    for n, u, d in mel:
        ens(violinF, 'str', 'violin', n, t_out + u * L - 0.05, d * L + 0.06, 0.82, 0.07, 0.22, [0.85, 1.05, 0.95], 3)
        place(BUS['wood'], flute.note(midi(n) + 12, d * L, 0.22, 0.05, 0.2), t_out + u * L - 0.03, PAN['flute'])
        ens(horn, 'brass', 'horn', {'A4': 'F#3', 'D5': 'A3', 'E5': 'B3', 'F#5': 'D4'}[n], t_out + u * L - 0.04, d * L + 0.05, 0.40, 0.09, 0.3, None, 1)
    # boop!  (orchestra holds its breath)
    gl('A6', t_boop, 0.42, 1.4); hp('A5', t_boop, 0.75, 0.9); hp('A6', t_boop + 0.012, 0.48, 0.8)
    # joy flourish -> finale
    for n, dt, d in (('F#5', 0, 0.10), ('G5', 0.10, 0.10), ('A5', 0.20, 0.10), ('B5', 0.30, 0.34)):
        place(BUS['wood'], flute.note(midi(n), d, 0.62, 0.012, 0.10), t_joy - 0.04 + dt, PAN['flute'])
        place(BUS['wood'], oboe.note(midi(n) - 12, d, 0.22, 0.012, 0.10), t_joy - 0.04 + dt, PAN['oboe'])
    chord(['G2', 'D3', 'G3', 'B3', 'E4'], t_joy, 0.42, 0.50, 0.10, 0.25, [0.8, 1.1])
    chord(['A2', 'E3', 'A3', 'C#4', 'G4'], t_joy + 0.36, t_s6 - t_joy - 0.34, 0.60, 0.08, 0.20, [0.8, 1.4], True)
    # ---------------------------------------------------------- 6. TOGETHER   D - F#m7 - G - Gm6 - D(add9)
    c = [t_s6, t_s6 + 0.74, t_snug, t_snug + 0.66, t_snug + 1.30]
    e = [c[1], c[2], c[3], c[4], 20.35]
    prog = [['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'], ['F#2', 'C#3', 'E3', 'A3', 'C#4'], ['G2', 'D3', 'G3', 'B3', 'D4', 'F#4'], ['G2', 'D3', 'A#3', 'D4', 'E4'], ['D2', 'A2', 'D3', 'F#3', 'A3', 'E4']]
    gains = [0.82, 0.72, 0.74, 0.62, 0.58]
    for i, (nn, a0, a1) in enumerate(zip(prog, c, e)):
        chord(nn, a0 - 0.05, a1 - a0 + 0.06, gains[i], 0.09 if i == 0 else 0.14, 0.40 if i < 4 else 0.9, [1.0, 1.0, 0.92] if i < 4 else [1.0, 0.85, 0.45], i < 3)
        arp = sorted(set(nn), key=midi)
        arp = [x for x in arp if midi(x) >= 50]
        top = [re.sub(r'\d', lambda m: str(int(m[0]) + 1), x) for x in arp]
        for j, n in enumerate((arp + top)[:9]): hp(n, a0 + 0.064 * j, 0.40 * (1 - 0.04 * j), 1.6)
    M = [('F#5', c[0], 0.44, .95), ('A5', c[0] + 0.43, 0.33, .92), ('C#6', c[1], 0.42, .95), ('A5', c[1] + 0.40, c[2] - c[1] - 0.40, .80),
         ('B5', c[2], c[3] - c[2], .88), ('A#5', c[3], c[4] - c[3], .74), ('A5', c[4], 1.15, .62)]
    for n, t, d, g in M:
        dd = [0.9, 1.05, 0.95] if n != 'A5' or d < 1 else [1.0, 0.85, 0.35]
        ens(violinF if g > 0.8 else violin, 'str', 'violin', n, t - 0.05, d + 0.07, g, 0.07, 0.30 if d < 1 else 0.8, dd, 3)
        lo = re.sub(r'\d', lambda m: str(int(m[0]) - 1), n)
        ens(violin, 'str', 'violin', lo, t - 0.04, d + 0.06, g * 0.45, 0.09, 0.30 if d < 1 else 0.8, dd, 2)
    for n, t, d, g in (('A3', c[0], c[1] - c[0], .62), ('C#4', c[1], c[2] - c[1], .58), ('D4', c[2], c[3] - c[2], .60), ('E4', c[3], c[4] - c[3], .52), ('F#4', c[4], 1.1, .44)):
        ens(hornF if g > .56 else horn, 'brass', 'horn', n, t - 0.05, d + 0.05, g * 0.85, 0.10, 0.45, [0.9, 1.0, 0.8] if d < 1 else [1, .8, .3], 2)
    for i, n in enumerate(('D6', 'F#6', 'A6')): gl(n, t_snug + 0.02 + 0.085 * i, 0.17, 1.6)
    for n, dt, g in (('A5', 0.0, .16), ('D6', 0.16, .18), ('E6', 0.32, .17), ('F#6', 0.50, .20), ('A6', 0.86, .12)): gl(n, c[4] + dt, g, 1.8)
    # percussion
    def wav(p, t, g, pan=0.0, maxlen=None, rel=0.2, start=0.0):
        x, sr = sf.read('samples/' + p, always_2d=True)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        x = x[int(start * sr):]
        x = resample(x, int(len(x) * SR / sr)) if sr != SR else x
        if maxlen: x = x[:int(maxlen * SR)]
        x = x / (np.abs(x).max() + 1e-9)
        k = min(len(x), int(rel * SR)); x[-k:] *= np.linspace(1, 0, k)[:, None]
        place(BUS['perc'], x * g, t, pan)
    cy = 'VSCO 1 Percussion/varMetal/Cymbals/susp/'
    print(sorted(os.path.basename(p) for p in glob.glob('samples/Percussion/Timpani/*.wav'))[:12])

    def swell(peak, dur, g):
        x, sr = sf.read('samples/' + cy + 'susp_hit_softmall_roll2_cresc.wav', always_2d=True)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        x = resample(x, int(len(x) * SR / sr))
        ee = np.convolve(np.abs(x).max(1), np.ones(4800) / 4800, 'same'); ip = int(np.argmax(ee))
        a0 = max(0, ip - int(dur * SR)); y = x[a0:ip + int(1.5 * SR)].copy()
        tt = np.arange(len(y)) / SR - (ip - a0) / SR
        env = np.where(tt < 0, np.clip(1 + tt / dur, 0, 1) ** 1.8, np.exp(-np.maximum(tt, 0) * 2.6))
        y = y / np.abs(y).max() * env[:, None] * g
        y[-2000:] *= np.linspace(1, 0, 2000)[:, None]
        place(BUS['perc'], y, peak - (ip - a0) / SR, 0.1)
    swell(t_hit, 0.75, 0.16); swell(t_out + 0.02, 0.8, 0.13); swell(t_s6, 0.85, 0.24)
    tm = sorted(glob.glob('samples/Percussion/Timpani/Timpani1_Hit_v3*')) or sorted(glob.glob('samples/Percussion/Timpani/*v3*'))
    tm = tm[0].replace('samples/', '')
    wav(tm, t_hit, 0.40, 0.1, 2.2, 1.0); wav(tm, t_s6, 0.30, 0.1, 2.2, 1.0)


# ================================================================= SFX
def noise(n, seed): return np.random.default_rng(seed).normal(size=n)
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, min(hi, SR / 2 - 100)], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hpf(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)


def slow(n, hz, seed, lo=0, hi=1):
    r = np.random.default_rng(seed); k = int(n / SR * hz) + 6
    p = r.random(k); x = np.linspace(0, k - 4, n); i = x.astype(int); f = x - i
    p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
    y = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
    return lo + (hi - lo) * np.clip(y, 0, 1)


SF = {k: np.zeros((N, 2)) for k in ('wind', 'fx', 'voice', 'heart')}


def env_pts(*pts):
    t = np.arange(N) / SR
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


def wind():
    level = env_pts((0, 0), (0.10, 0.75), (1.2, 1.0), (2.2, 0.95), (3.2, 0.85), (3.4, 0.55), (6.3, 0.60), (6.5, 0.66), (8.6, 0.66), (8.8, 0.60), (T(4, 60), 0.55), (T(4, 80), 0.24),
                    (T(5, 20), 0.20), (T(5, 44), 0.20), (T(5, 74), 0.045), (t_s6, 0.035), (19.0, 0.03), (20.6, 0.0))
    bright = env_pts((0, 1), (3.2, 1.0), (T(4, 58), 0.85), (T(4, 82), 0.25), (T(5, 40), 0.25), (T(5, 70), 0.5), (21, 0.5))
    for ch in (0, 1):
        a = bp(noise(N, 10 + ch), 90, 520) * slow(N, 1.1, 20, 0.35, 1.0) * 1.5
        b1 = bp(noise(N, 12 + ch), 480, 1500) * slow(N, 1.7, 22 + ch, 0.1, 1.0) * 0.95
        c1 = bp(noise(N, 14 + ch), 2200, 7000) * slow(N, 2.6, 24 + ch, 0.1, 1.0) * 0.32
        # howl : narrow resonances gliding in pitch
        h = np.zeros(N)
        for j, (f0, f1) in enumerate(((300, 520), (560, 880))):
            fr = slow(N, 0.8, 40 + j, f0, f1) * (1 + 0.004 * ch)
            ph = np.cumsum(2 * np.pi * fr / SR)
            nz = lp(noise(N, 60 + j + ch), 26)
            h += (np.sin(ph) * nz * 5.0) * slow(N, 0.9, 70 + j, 0.0, 1.0) ** 2
        SF['wind'][:, ch] += (a + (b1 + c1) * bright + h * 0.50 * bright) * level * 0.16


def tone(dur, f_pts, a_pts, harm=(1, .25, .1), vib=0.0, vibhz=7, noise_amt=0.0, seed=0):
    n = int(dur * SR); t = np.arange(n) / SR
    f = np.interp(t / dur, *zip(*f_pts)); f = np.convolve(np.pad(f, 200, mode='edge'), np.hanning(401) / np.hanning(401).sum(), 'valid')[:n]
    f = f * (1 + vib * np.sin(2 * np.pi * vibhz * t))
    ph = np.cumsum(2 * np.pi * f / SR)
    a = np.interp(t / dur, *zip(*a_pts)); a = np.convolve(np.pad(a, 60, mode='edge'), np.ones(121) / 121, 'valid')[:n]
    y = sum(h * np.sin((i + 1) * ph + i * 0.4) for i, h in enumerate(harm))
    if noise_amt:
        y = y + noise_amt * bp(noise(n, seed), 2200, 6500)
    y = y * a
    k = min(200, n // 4); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k)
    return np.stack([y, y], 1)


def peep(t, f0=2100, f1=2900, f2=2400, dur=0.13, g=0.5, pan=0.0, vib=0.0, rasp=0.05):
    y = tone(dur, [(0, f0), (0.35, f1), (1, f2)], [(0, 0), (0.12, 1), (0.6, 0.8), (1, 0)], (1, .20, .10, .04), vib, 24, rasp, int(t * 1000))
    place(SF['voice'], y * g * 0.13, t, pan)


CHAR = os.environ.get('KW_CHAR', 'chick')


def mew(t, f0=2100, f1=2900, f2=2400, dur=0.13, g=0.5, pan=0.0, vib=0.0, rasp=0.05):
    """kitten variant of peep(): same cue and contour, an octave and a half lower, longer, and with a moving
    formant so it says 'mi-aow' (bright 'i' at the start, darker 'ow' at the end)."""
    k = 0.37
    d = float(np.clip(dur * 2.3, 0.20, 0.50))
    y = tone(d, [(0, f0 * k), (0.30, f1 * k), (1, f2 * k * 0.82)], [(0, 0), (0.10, 1), (0.55, 0.85), (1, 0)],
             (1, .75, .55, .40, .28, .18, .11, .06), vib * 0.6 + 0.012, 6.5, rasp * 0.5, int(t * 1000))[:, 0]
    n = len(y); u = np.linspace(0, 1, n)
    bright = bp(y, 1700, 5200); dark = bp(y, 450, 1500)
    w = np.clip((u - 0.15) / 0.6, 0, 1)
    y = 0.55 * y + 1.3 * (bright * (1 - w) + dark * w)
    y = y / (np.abs(y).max() + 1e-9)
    place(SF['voice'], np.stack([y, y], 1) * g * 0.13, t, pan)


if CHAR == 'kitten':
    peep = mew


def crunch(t, g=1.0, pan=0.0, seed=0, dur=0.15):
    r = np.random.default_rng(seed); n = int(dur * SR); t_ = np.arange(n) / SR
    y = np.zeros(n)
    for j in range(46):
        i = int(min(0.999, r.beta(1.4, 2.6)) * (n - 400)); k = 60 + int(r.random() * 260)
        y[i:i + k] += (r.normal(size=k) * np.hanning(k) * (0.3 + r.random()))[:max(0, n - i)]
    y = bp(y, 700, 5200) * 1.0 + bp(noise(n, seed + 1), 160, 420) * np.exp(-t_ * 30) * 1.5
    y *= np.clip(t_ / 0.006, 0, 1) * np.exp(-t_ * 13)
    y[-300:] *= np.linspace(1, 0, 300)
    place(SF['fx'], np.stack([y, y], 1) * g * 0.16, t - 0.02, pan)


def rustle(t, dur, g, pan=0.0, seed=0, lo=900, hi=5200):
    n = int(dur * SR); t_ = np.arange(n) / n
    y = bp(noise(n, seed), lo, hi) * np.sin(np.pi * t_) ** 1.6 * slow(n, 22, seed + 3, 0.25, 1.0)
    place(SF['fx'], np.stack([y, np.roll(y, 90)], 1) * g * 0.10, t, pan)


def heartbeat(t, a):
    for dt, g in ((0, 1.0), (0.25, 0.68)):
        n = int(0.34 * SR); tt = np.arange(n) / SR
        f = 44 + 30 * np.exp(-tt * 38)
        y = np.sin(np.cumsum(2 * np.pi * f / SR)) * np.exp(-tt * 13.5) * np.clip(tt / 0.005, 0, 1)
        y += 0.28 * np.sin(2 * np.pi * 112 * tt) * np.exp(-tt * 24) * np.clip(tt / 0.004, 0, 1)
        y[-400:] *= np.linspace(1, 0, 400)
        place(SF['heart'], np.stack([y, y], 1) * a * g * 0.50, t + dt)


def shimmer():
    """the star's voice: a soft glassy chord that follows its light"""
    t = np.arange(N) / SR
    g = env_pts((0, 0), (t_enter, 0.0), (t_enter + 0.35, 0.50), (t_hit - 0.03, 0.8), (t_hit + 0.15, 0.22), (3.2, 0.08), (3.3, 0.14), (6.3, 0.10), (T(3, 12), 0.08), (T(3, 22), 0.03), (t_s4, 0.05), (T(4, 46), 0.025), (T(4, 72), 0.0),
                (T(5, 9), 0.0), (T(5, 36), 0.05), (T(5, 47), 0.13), (T(5, 60), 0.50), (T(5, 72), 0.55), (t_boop, 0.42), (t_s6, 0.40), (19.4, 0.28), (20.8, 0.0))
    for a_t, a in BEATS: g = g + 0.20 * a * np.where(t >= a_t, np.exp(-(t - a_t) * 4.2), 0) * np.clip((t - a_t) / 0.03, 0, 1)
    g = lp(g, 30)
    bend = np.where((t > t_enter) & (t < t_hit), 1.10 - 0.26 * np.clip((t - t_enter) / (t_hit - t_enter), 0, 1) ** 1.6, 1.0)
    bend = np.convolve(np.pad(bend, 600, mode='edge'), np.ones(1201) / 1201, 'valid')[:N]
    for ch in (0, 1):
        y = np.zeros(N)
        for j, (f, a) in enumerate(((880, 1), (1174.66, .7), (1760, .5), (2349.3, .28), (3520, .16))):
            fr = f * bend * (1 + (0.0016 if ch else -0.0016)) * (1 + 0.0012 * np.sin(2 * np.pi * (0.7 + 0.31 * j) * t + j))
            y += a * np.sin(np.cumsum(2 * np.pi * fr / SR) + j + ch) * (0.6 + 0.4 * np.sin(2 * np.pi * (2.1 + 0.77 * j) * t + j * 2 + ch))
        SF['fx'][:, ch] += y * g * 0.028


def whoosh(t0, t1, g, p0, p1, lo=500, hi=5000, seed=5, peak=0.8):
    n = int((t1 - t0) * SR); u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.2, np.clip((1 - u) / (1 - peak), 0, 1) ** 1.5)
    y = bp(noise(n, seed), lo, hi) * e; y2 = bp(noise(n, seed + 1), 120, 700) * e * 1.2
    y = (y + y2) * g * 0.16
    pan = (p0 + (p1 - p0) * u + 1) * np.pi / 4
    st = np.stack([y * np.cos(pan), y * np.sin(pan)], 1) * 1.414
    i = int(t0 * SR); SF['fx'][i:i + n] += st[:max(0, N - i)]


def sfx():
    wind(); shimmer()
    for t, a in BEATS: heartbeat(t, a)
    for i, t in enumerate(STEPS1):
        if t > 0.05: crunch(t, 0.65, -0.35, 100 + i, 0.20)
    for i, t in enumerate(STEPS2): crunch(t, 0.55 + 0.08 * i, 0.05 * (-1) ** i, 120 + i, 0.14)
    for i, t in enumerate(STEPS4): crunch(t, 0.95, -0.12 + 0.03 * i, 140 + i, 0.15)
    # falling star + impact
    whoosh(t_enter - 0.1, t_hit + 0.04, 1.0, -0.7, 0.5, 700, 6500, 5, 0.94)
    n = int(1.5 * SR); tt = np.arange(n) / SR
    y = np.sin(np.cumsum(2 * np.pi * (36 + 70 * np.exp(-tt * 16)) / SR)) * np.exp(-tt * 4.2) * np.clip(tt / 0.004, 0, 1)
    y[-2000:] *= np.linspace(1, 0, 2000)
    place(SF['fx'], np.stack([y, y], 1) * 0.46, t_hit, 0.15)
    nb = lp(bp(noise(n, 77), 180, 6000), 4200) * np.exp(-tt * 5.2) * np.clip(tt / 0.008, 0, 1)
    nb[-2000:] *= np.linspace(1, 0, 2000)
    place(SF['fx'], np.stack([nb, np.roll(nb, 300)], 1) * 0.15, t_hit, 0.38)
    for j in range(40):
        tj = t_hit + 0.15 + rng.gamma(2.0, 0.16)
        if tj < 3.2: crunch(tj, 0.10 + 0.12 * rng.random(), 0.2 + 0.5 * rng.random(), 900 + j, 0.05)
    # body foley
    rustle(T(1, 57), 0.28, 0.8, -0.3, 1)
    rustle(T(2, 44), 0.35, 0.6, 0.0, 2); rustle(T(3, 25), 0.26, 0.55, -0.1, 3); rustle(T(3, 46.5), 0.30, 0.5, 0.0, 4)
    rustle(T(4, 37), 0.22, 0.6, 0, 5)
    n = int(0.32 * SR); tt = np.arange(n) / SR
    th = np.sin(np.cumsum(2 * np.pi * (70 + 60 * np.exp(-tt * 30)) / SR)) * np.exp(-tt * 15) * np.clip(tt / 0.006, 0, 1); th[-400:] *= np.linspace(1, 0, 400)
    place(SF['fx'], np.stack([th, th], 1) * 0.22, T(4, 49.5)); crunch(T(4, 49.8), 1.1, 0, 300, 0.24); rustle(T(4, 48), 0.40, 1.1, 0, 6)
    for i in range(4): rustle(T(4, 51.5 + (0.25 + 0.5 * i) * 24 / 2.35) - 0.09, 0.19, 0.95 - 0.15 * i, 0.18 * (-1) ** i, 10 + i)
    rustle(T(4, 64), 0.5, 0.5, 0, 20)
    rustle(T(5, 50), 0.40, 0.8, 0, 21)
    whoosh(t_rise - 0.15, T(5, 82), 0.36, 0.0, 0.25, 2200, 9000, 9, 0.5)
    for j in range(16):                              # sparkle dust while it rises
        tj = t_rise + 0.05 * j + rng.random() * 0.03
        f = 2600 + 220 * j + 300 * rng.random()
        place(SF['fx'], tone(0.22, [(0, f), (1, f * 1.01)], [(0, 1), (0.1, 0.7), (1, 0)], (1, .15)) * 0.011, tj, rng.random() * 0.8 - 0.2)
    flapt = [T(5, f) for f in (92, 96.5, 101, 105.5)]
    for i, t in enumerate(flapt): rustle(t, 0.15, 0.6, -0.2, 40 + i)
    rustle(t_snug - 0.12, 0.36, 0.55, 0.1, 60)
    # ---- Pip's voice
    for t, g in ((0.62, .30), (0.80, .22)): peep(t, 1750, 1900, 1500, 0.15, g, -0.35, 0.035, 0.08)     # shivery whimper
    peep(T(1, 58.5), 2000, 3500, 2900, 0.12, 0.55, -0.3)                                                # startled!
    peep(T(2, 55.5), 1700, 2000, 2150, 0.10, 0.50, 0); peep(T(2, 59.5), 1900, 2300, 2950, 0.17, 0.55, 0) # "prr-eep?"
    peep(T(3, 20), 2500, 2250, 1650, 0.22, 0.62, -0.05, 0.02)                                           # oh no
    peep(T(3, 32), 2100, 2900, 2500, 0.13, 0.62, -0.1); peep(T(3, 43), 2200, 3100, 2400, 0.20, 0.58, 0.1, 0.02)  # anyone?
    for i, f in enumerate((1500, 1650, 1480)): peep(T(4, 58.5 + i * 2.8), f, f * 1.12, f * 0.96, 0.10, 0.36, 0, 0.03, 0.03)     # settling murmur
    peep(T(5, 33.5), 1500, 1750, 1900, 0.14, 0.40, -0.1)
    peep(T(5, 53), 1900, 3000, 3150, 0.20, 0.58, -0.1, 0.01)                                            # gasp of wonder
    place(SF['fx'], tone(0.16, [(0, 620), (0.35, 1150), (1, 980)], [(0, 1), (0.2, .9), (1, 0)], (1, .12, .05)) * 0.085, t_boop, 0.05)  # boop
    peep(t_boop + 0.10, 2500, 3600, 3300, 0.09, 0.50, -0.05)
    for i, (f, dt) in enumerate(((2300, 0), (2700, .115), (3100, .225), (2800, .345), (3300, .46))): peep(t_joy + 0.02 + dt, f, f * 1.28, f * 1.08, 0.095, 0.56, -0.1 + 0.04 * i)
    for i, f in enumerate((1750, 1980)): peep(t_snug + 0.16 + 0.20 * i, f, f * 1.10, f * 0.97, 0.18, 0.40, -0.05, 0.03, 0.03)


# ================================================================= reverb + mix
def hall(x, rt=2.2, pre=0.022, seed=1, bright=5200, wet=1.0):
    n = int(rt * 1.15 * SR); t = np.arange(n) / SR
    out = np.zeros((len(x), 2))
    for ch in (0, 1):
        r = np.random.default_rng(seed + ch).normal(size=n)
        hi = sosfilt(butter(1, bright, 'low', fs=SR, output='sos'), r) * np.exp(-6.9 * t / rt)
        dk = sosfilt(butter(1, 1500, 'low', fs=SR, output='sos'), r) * np.exp(-6.9 * t / (rt * 1.1)) * 0.6
        ir = hi * np.exp(-t * 1.5) + dk
        ir = sosfilt(butter(1, 160, 'high', fs=SR, output='sos'), ir)
        ir *= np.clip(t / 0.012, 0, 1)
        rr = np.random.default_rng(seed + 50 + ch)
        for k in range(9):
            i = int((0.008 + 0.065 * rr.random()) * SR); ir[i] += (rr.random() * 2 - 1) * 2.4
        ir /= np.sqrt((ir ** 2).sum())
        ir = np.concatenate([np.zeros(int(pre * SR)), ir])
        src = x[:, ch] * 0.75 + x[:, 1 - ch] * 0.25
        out[:, ch] = fftconvolve(src, ir)[:len(x)]
    return out * wet


MG, WG, FG, VG = 0.95, 2.1, 1.0, 2.1


def main():
    score(); sfx()
    for k, b in BUS.items(): print('bus %-6s rms %.4f peak %.3f' % (k, np.sqrt((b ** 2).mean()), np.abs(b).max()))
    for k, b in SF.items(): print('sfx %-6s rms %.4f peak %.3f' % (k, np.sqrt((b ** 2).mean()), np.abs(b).max()))
    g = dict(str=1.10, low=0.85, wood=1.15, brass=0.80, harp=0.95, glock=0.95, piano=1.25, perc=0.90)
    send = dict(str=0.50, low=0.36, wood=0.55, brass=0.60, harp=0.52, glock=0.65, piano=0.45, perc=0.42)
    dry = sum(BUS[k] * g[k] for k in BUS)
    wet = hall(sum(BUS[k] * g[k] * send[k] for k in BUS), 2.3, 0.024, 3)
    music = dry + wet
    music = Pedalboard([HighpassFilter(32), PeakFilter(320, -1.5, 0.8), PeakFilter(2600, -1.2, 0.8), HighShelfFilter(8500, 1.8, 0.7)])(music.astype(np.float32).T, SR).T
    voice = SF['voice'] + hall(SF['voice'], 1.1, 0.012, 9, 4200, 0.34)
    fx = SF['fx'] + hall(SF['fx'], 1.5, 0.015, 12, 5200, 0.24)
    heart = SF['heart'] + hall(SF['heart'], 1.0, 0.01, 15, 900, 0.18)
    tt = np.arange(N) / SR
    # focus : in the dark the world narrows to the heartbeat
    hb = env_pts((0, .62), (t_s4, .70), (T(4, 60), .9), (t_s5, 1.25), (T(5, 52), 1.15), (T(5, 60), .7), (t_s6, .5), (21, .5))[:, None]
    mus = env_pts((0, .80), (t_s2, .82), (t_s4, .88), (t_s5, 1.0), (t_out, 1.0), (21, 1.0))[:, None]
    mix = music * MG * mus + SF['wind'] * WG + fx * FG + voice * VG + heart * hb
    fade = np.interp(tt, [0, 0.12, 20.0, DUR - 0.12], [0, 1, 1, 0]) ** 1.2
    mix = mix * fade[:, None]
    stems = dict(music=music * MG * mus, wind=SF['wind'] * WG, fx=fx * FG, voice=voice * VG, heart=heart * hb)
    pre = mix / (np.abs(mix).max() + 1e-9)
    # loudness (simple K-ish gate) -> target
    def lufs(x):
        y = sosfilt(butter(1, 1500, 'high', fs=SR, output='sos'), x, axis=0) * 0.58 + sosfilt(butter(2, 40, 'high', fs=SR, output='sos'), x, axis=0)
        b = int(.4 * SR); h = b // 4
        p = np.array([(y[i:i + b] ** 2).mean(0).sum() for i in range(0, len(y) - b, h)])
        L = -0.691 + 10 * np.log10(p + 1e-12); p = p[L > -70]
        r = -0.691 + 10 * np.log10(p.mean()) - 10
        p = p[-0.691 + 10 * np.log10(p) > r]
        return -0.691 + 10 * np.log10(p.mean())
    x = pre * 10 ** ((-17.0 - lufs(pre)) / 20)
    x = Pedalboard([Compressor(threshold_db=-17, ratio=1.7, attack_ms=25, release_ms=220)])(x.astype(np.float32).T, SR).T
    x = x * 10 ** ((-16.0 - lufs(x)) / 20)
    # transparent look-ahead limiter at -1.2 dBFS
    ceil = 10 ** (-1.2 / 20)
    pk = np.abs(x).max(1)
    need = np.minimum(1, ceil / np.maximum(pk, 1e-9))
    L_ = int(0.004 * SR)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    gr = uniform_filter1d(minimum_filter1d(need, 2 * L_ + 1), L_)
    gr = np.minimum(gr, need)
    x = x * gr[:, None]
    print('LUFS %.1f  peak %.2f dBFS  max GR %.1f dB' % (lufs(x), 20 * np.log10(np.abs(x).max()), 20 * np.log10(gr.min())))
    suf = '' if CHAR == 'chick' else '_' + CHAR
    sf.write(f'mix{suf}.wav', x, SR, subtype='PCM_24')
    for k, v in stems.items(): sf.write(f'stem_{k}{suf}.wav', v / max(1, np.abs(v).max() / .98), SR, subtype='PCM_24')
    win = int(0.5 * SR)
    print('level per 0.5s:', ' '.join('%d' % (20 * np.log10(np.sqrt((x[i:i + win] ** 2).mean()) + 1e-6)) for i in range(0, len(x) - win, win)))
    for k, v in stems.items():
        print('  %-5s' % k, ' '.join('%3d' % (20 * np.log10(np.sqrt((v[i:i + win] ** 2).mean()) + 1e-6)) for i in range(0, len(v) - win, win)))


if __name__ == '__main__':
    main()
