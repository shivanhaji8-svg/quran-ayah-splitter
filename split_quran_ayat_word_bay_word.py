#!/usr/bin/env python3
"""
split_quran.py - سورەتێک دەبڕێت بۆ ئایەتەکان. تەنها فایلی دەنگ دروست دەکات.

فایلەکان: 036_001.mp3 ... (و 036_000 بۆ ئیستعاذە/بسملە ئەگەر هەبوو)
ئەگەر دەنگەکە بێ ئیستعاذە و بسملە دەست پێبکات، یان لە ئایەتێکی ناوەڕاستەوە، خۆی دەزانێت.
نووسینەکانی Whisper و پلان لە فۆڵدەری _cache دەمێننەوە (لە تەنیشت سکریپتەکە)، نەک لە out.

بەکارهێنان:
    python split_quran.py 019.mp4 --out out                 (دەبڕێت)
    python split_quran.py videoooo --out out                (هەموو فایلەکانی فۆڵدەر)
    python split_quran.py 019.mp4 --out out --plan-only     (تەنها پشکنین، هیچ نابڕێت)
    python split_quran.py 019.mp4 --out out --review-clips  (کلیپی ٤ چرکەیی بۆ سنوورە گومانلێکراوەکان)
    python split_quran.py 019.mp4 --out out --reuse-plan    (دوای دەستکاری _cache/019/plan.json)
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, unicodedata, urllib.request
import numpy as np

MEDIA_EXT = (".mp4", ".mp3", ".m4a", ".wav", ".mkv", ".webm", ".aac", ".ogg")
VIDEO_EXT = (".mp4", ".mkv", ".webm")
SR = 16000
ISTIADHA = "أعوذ بالله من الشيطان الرجيم"
BASMALA = "بسم الله الرحمن الرحيم"

# ------------------------------------------------------------------ دەق
_ARABIC_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                             "ؤ": "و", "ئ": "ي", "ـ": ""})


def norm(word):
    """تەشکیل و نیشانەکان لادەبات و پیتەکان یەکسان دەکات."""
    w = unicodedata.normalize("NFKD", word)
    w = "".join(c for c in w if not unicodedata.combining(c))
    w = w.translate(_ARABIC_MAP)
    return "".join(c for c in w if "\u0621" <= c <= "\u064a")


def words_of(text):
    return [x for x in (norm(w) for w in text.split()) if x]


try:
    from rapidfuzz.fuzz import ratio as _rf
    def sim(a, b):
        return _rf(a, b) / 100.0
except Exception:  # بێ rapidfuzz
    from difflib import SequenceMatcher
    def sim(a, b):
        if a == b:
            return 1.0
        if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.5:
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

MATCH_MIN = 0.6
GAP = -0.8


def _pair_score(a, b):
    s = 1.0 if a == b else sim(a, b)
    return (2.0 * s, s) if s >= MATCH_MIN else (-1.0, s)


def align(ref, hyp, band=None):
    """Needleman-Wunsch (بە band). دەگەڕێنێتەوە: (نمرە، {ref_index: hyp_index})."""
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return 0.0, {}
    if band is None:
        band = max(200, int(0.1 * max(n, m)))
    W = 2 * band + 1
    NEG = -1e9
    prev = [NEG] * W
    ptrs = []

    def center(i):
        return int(round(i * m / n))

    # ڕیزی ٠
    row0_ptr = bytearray(W)
    c0 = center(0)
    for k in range(W):
        j = c0 - band + k
        if 0 <= j <= m:
            prev[k] = j * GAP
            row0_ptr[k] = 2  # left
    ptrs.append(row0_ptr)
    for i in range(1, n + 1):
        cur = [NEG] * W
        ptr = bytearray(W)
        ci = center(i)
        cp = center(i - 1)
        shift = ci - cp
        for k in range(W):
            j = ci - band + k
            if j < 0 or j > m:
                continue
            best, bp = NEG, 0
            # up (i-1, j)
            kk = j - (cp - band)
            if 0 <= kk < W and prev[kk] > NEG / 2:
                v = prev[kk] + GAP
                if v > best:
                    best, bp = v, 1
            # diag (i-1, j-1)
            if j >= 1:
                kk = (j - 1) - (cp - band)
                if 0 <= kk < W and prev[kk] > NEG / 2:
                    sc, _ = _pair_score(ref[i - 1], hyp[j - 1])
                    v = prev[kk] + sc
                    if v > best:
                        best, bp = v, 3
            # left (i, j-1)
            if k >= 1 and cur[k - 1] > NEG / 2:
                v = cur[k - 1] + GAP
                if v > best:
                    best, bp = v, 2
            cur[k] = best
            ptr[k] = bp
        ptrs.append(ptr)
        prev = cur
    # دوا خانە (n, m)
    cn = center(n)
    k = m - (cn - band)
    if not (0 <= k < W) or prev[k] < NEG / 2:
        return NEG, {}
    score = prev[k]
    i, j = n, m
    mapping = {}
    while i > 0 or j > 0:
        ci = center(i)
        k = j - (ci - band)
        p = ptrs[i][k] if 0 <= k < W else 0
        if i == 0:
            j -= 1
        elif p == 3:
            if _pair_score(ref[i - 1], hyp[j - 1])[1] >= MATCH_MIN:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        elif p == 2:
            j -= 1
        else:
            break
    return score, mapping


SKIP = 0.4   # نرخی بازدان بەسەر وشەی زیادەی سەرەتای دەنگ (وەک ئیستعاذە)


def _anchored(ref, hyp):
    """ڕیزی ref دەبێت لە سەرەتاوە یەک بێتەوە؛ سەرەتای hyp بە نرخێکی کەم دەتوانرێت بازبدرێت."""
    m = len(hyp)
    prev = [-SKIP * j for j in range(m + 1)]
    for x in ref:
        cur = [prev[0] + GAP]
        for j in range(1, m + 1):
            sc, s = _pair_score(x, hyp[j - 1])
            cur.append(max(prev[j - 1] + sc, prev[j] + GAP, cur[j - 1] + GAP))
        prev = cur
    return max(prev)


def detect_range(hyp_words, vw, head=12, window=40):
    """ئەگەر دەنگەکە لە ئایەتی ١ دەست پێنەکات یان بە ئایەتی کۆتایی تەواو نەبێت، خۆی دەزانێت."""
    nv = len(vw)
    hh, ht = hyp_words[:window], hyp_words[::-1][:window]
    starts, ends = [], []
    for v in range(nv):
        ref = []
        for k in range(v, nv):
            ref += vw[k]
            if len(ref) >= head:
                break
        starts.append(_anchored(ref[:head], hh))
        ref = []
        for k in range(v, -1, -1):
            ref = vw[k] + ref
            if len(ref) >= head:
                break
        ends.append(_anchored(ref[-head:][::-1], ht))
    s = 0 if starts[0] >= max(starts) - 5.0 else starts.index(max(starts))
    e = nv - 1 if ends[-1] >= max(ends) - 5.0 else ends.index(max(ends))
    if e < s:
        s, e = 0, nv - 1
    return s, e


def choose_preamble(hyp_words, first_verse_words, surah_no):
    """بڕیار دەدات ئایا ئیستعاذە و/یان بسملە لە سەرەتای دەنگەکەدا هەیە.
    ڕێکخستنێک تەنها وەردەگیرێت ئەگەر لانیکەم ٦٠٪ی وشەکانی پێشەکییەکە بە ڕاستی یەک هاتبنەوە."""
    isti, bism = words_of(ISTIADHA), words_of(BASMALA)
    variants = {"none": [], "isti": isti}
    if surah_no != 1:  # لە فاتحە بسملە ئایەتی ١ە
        variants["bism"] = bism
        variants["both"] = isti + bism
    head_ref = first_verse_words[:25]
    best, best_s = "none", None
    for name, pre in variants.items():
        ref = pre + head_ref
        s, mp = align(ref, hyp_words[: len(ref) + 8], band=len(ref) + 8)
        if pre:
            got = sum(1 for i in range(len(pre)) if i in mp)
            if got < 0.6 * len(pre):
                continue
        if best_s is None or s > best_s + 1e-9:
            best, best_s = name, s
    return best, variants[best]


# ------------------------------------------------------------------ دەنگ
def load_audio(path):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def energy_track(x, frame=0.01, smooth=0.05):
    n = int(SR * frame)
    cnt = len(x) // n
    rms = np.sqrt((x[: cnt * n].reshape(cnt, n) ** 2).mean(axis=1) + 1e-12)
    k = max(1, int(smooth / frame))
    return np.convolve(rms, np.ones(k) / k, mode="same")


def run_whisper(audio, model_name):
    import whisper
    model = whisper.load_model(model_name)
    res = model.transcribe(audio, language="ar", word_timestamps=True,
                           condition_on_previous_text=False, temperature=0.0, verbose=False)
    words = []
    for seg in res["segments"]:
        for w in seg.get("words", []):
            words.append({"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])})
    return words


# ------------------------------------------------------------------ پلان
def word_times(ref, mapping, hyp, total):
    """بۆ هەر وشەیەکی دەقی ڕاست کات دەدات. ئەو وشانەی یەک نەهاتنەوە (وەک پیتەکانی «يس»)
    کاتەکەیان لە ناو ئەو وشە نەگونجاوانەی Whisper وەردەگرن کە لە نێوان دوو وشەی یەکهاتوودایە."""
    n = len(ref)
    st, en, ok = [None] * n, [None] * n, [False] * n
    for i, j in mapping.items():
        st[i], en[i], ok[i] = hyp[j]["start"], hyp[j]["end"], True
    idx = [i for i in range(n) if ok[i]]
    if not idx:
        return None
    i = 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        k = i
        while k < n and not ok[k]:
            k += 1
        p = i - 1 if i > 0 else None          # دوایین وشەی یەکهاتوو پێش ئەم کۆمەڵە
        q = k if k < n else None              # یەکەم وشەی یەکهاتوو دوای ئەم کۆمەڵە
        jp = mapping[p] if p is not None else -1
        jq = mapping[q] if q is not None else len(hyp)
        if jq - jp > 1:                        # وشەی نەگونجاوی Whisper هەن لەو ناوەدا
            lo, hi = hyp[jp + 1]["start"], hyp[jq - 1]["end"]
        else:
            lo = en[p] if p is not None else max(0.0, st[q] - 0.5 * (k - i))
            hi = st[q] if q is not None else min(total, en[p] + 0.5 * (k - i))
        if hi < lo:
            lo, hi = hi, lo
        span = sum(len(ref[x]) for x in range(i, k)) or 1
        off = 0
        for x in range(i, k):
            st[x] = lo + (hi - lo) * off / span
            off += len(ref[x])
            en[x] = lo + (hi - lo) * off / span
        i = k
    return st, en, ok


def find_cut(e, t_a, t_b, back=0.5, fwd=2.5, sigma=1.2, min_dur=0.10, floor=0.0):
    """وەستانی ڕاستەقینە (دۆڵی بێدەنگی) دەدۆزێتەوە، نەک کاتی وشەکانی Whisper.
    Whisper لە وشە درێژکراوەکاندا زوو دەخەمڵێنێت، بۆیە بۆ دواوە دەگەڕێین. ئەگەر باشترین
    دۆڵ لە لێوارەی پەنجەرەکە بوو، پەنجەرەکە فراوان دەکرێت (٢.٥ -> ٤ چرکە).
    دەگەڕێتەوە: (کات، دووری لە دەرەوەی ماوەی Whisper، باشی)  - باشی < min_pause یانی دڵنیا نین."""
    fs = 0.01
    est = max(t_a, t_b)
    lo_t, hi_t = min(t_a, t_b), max(t_a, t_b)
    lo = max(0.0, lo_t - back, floor)      # سنوور نابێت بچێتە پێش سنوورە پێشووەکە
    db = 20 * np.log10(e + 1e-9)

    def outside(c):
        return max(0.0, lo_t - c, c - hi_t)

    def search(fw, drop, mind):
        hi = min(len(e) * fs - fs, est + fw)
        a, b = int(lo / fs), int(hi / fs)
        if b - a < 5:
            return None
        wa, wb = max(0, a - 100), min(len(e), b + 100)
        L = np.percentile(db[wa:wb], 80)
        low = db[a:b + 1] < L - drop
        best, i = None, 0
        while i < len(low):
            if not low[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            d = (j - i + 1) * fs
            if d >= mind:
                depth = L - float(db[a + i:a + j + 1].mean())
                c = (a + (i + j) / 2) * fs
                q = d * depth
                score = q * np.exp(-((c - est) ** 2) / (2 * sigma ** 2))
                if best is None or score > best[0]:
                    best = (score, c, q)
            i = j + 1
        return best, hi

    # پەنجەرەی یەکەم. تەنها ئەگەر باشترین دۆڵ لە لێوارەی پەنجەرەکە بوو (واتە دەنگ هێشتا
    # درێژ دەبێتەوە) پەنجەرە فراوان دەکرێت. ئەگەر لە پەنجەرەی یەکەمدا هیچ دۆڵێک نەبوو،
    # فراوان ناکرێت، چونکە ئەو کاتە دۆڵێکی دوور هی ئایەتێکی تر دەبێت.
    r = search(fwd, 6.0, min_dur)
    if r is not None and r[0] is not None:
        best, hi = r
        if best[1] >= hi - 0.3:
            r2 = search(4.0, 6.0, min_dur)
            if r2 is not None and r2[0] is not None:
                best = r2[0]
        return best[1], outside(best[1]), float(best[2])
    # هیچ دۆڵێکی ڕوون نییە: دۆڵی کەم قووڵتر بدۆزەرەوە، و ئەگەر نەبوو کەمترین دەنگ
    r = search(fwd, 3.0, 0.04)
    if r and r[0] is not None:
        return r[0][1], outside(r[0][1]), min(float(r[0][2]), 0.5)
    # هیچ دۆڵێک نییە (قاریەکە بەیەکەوە دەیخوێنێتەوە): کاتی Whisper وەک خۆی دەمێنێتەوە و نیشان دەکرێت.
    # (کەمترین دەنگ هەڵنابژێردرێت، چونکە دەکەوێتە لێوارەی پەنجەرەکە و سنوورەکانی دواتر دەبزوێنێت.)
    return (t_a + t_b) / 2, 0.0, 0.0


def repeated_tail(ref, hyp_words, hyp, ia, jl, jf, first_idx):
    """ئەگەر قاریەکە دوای ئایەتەکە ٢-٣ وشەی کۆتایی دووبارە بکاتەوە، ئەو دووبارەکردنەوەیە
    هی هەمان ئایەتە. کۆتایی ڕاستەقینە دەگەڕێنێتەوە (یان None)."""
    tail = ref[max(first_idx, ia - 7): ia + 1]
    end = jf if jf is not None else len(hyp_words)
    k = 0
    while jl + 1 + k < end and any(sim(hyp_words[jl + 1 + k], w) >= MATCH_MIN for w in tail):
        k += 1
    if k == 0:
        return None
    return hyp[jl + k]["end"], k


# ------------------------------------------------------------------ ڕێکخستنی ورد (CTC forced alignment)
DEFAULT_ALIGNER = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
CTC_FRAME = 0.02
_AL = {}
_ALT = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ة": "ه"}


def get_aligner(args):
    """مۆدێلی wav2vec2 ی عەرەبی بار دەکات (تەنها یەک جار). ئەگەر نەکرا None دەگەڕێنێتەوە."""
    if getattr(args, "precise", "off") == "off":
        return None
    name = getattr(args, "aligner_model", DEFAULT_ALIGNER)
    if name in _AL:
        return _AL[name]
    al = None
    try:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        print(f"      ... مۆدێلی ڕێکخستن بار دەکرێت ({name}). یەکەم جار دادەبەزێت (نزیکەی ١.٢ GB)")
        proc = Wav2Vec2Processor.from_pretrained(name)
        model = Wav2Vec2ForCTC.from_pretrained(name).eval()
        al = {"torch": torch, "proc": proc, "model": model,
              "vocab": proc.tokenizer.get_vocab(), "blank": proc.tokenizer.pad_token_id}
    except Exception as ex:
        print(f"      ! ڕێکخستنی وردتر نەکرا ({type(ex).__name__}: {str(ex)[:300]})")
        print("        ئەگەر transformers دانەمەزراوە: python -m pip install transformers")
    _AL[name] = al
    return al


def emissions(al, seg, t0=0.0):
    """log-probabilityی هەر فڕەیمێک (٢٠ms) بۆ پارچەیەکی دەنگ. بە پارچە-پارچە (٢٠ چرکە + ٢ چرکە دەوروبەر)."""
    torch, proc, model = al["torch"], al["proc"], al["model"]
    n, chunk, ctx = len(seg), int(20 * SR), int(2 * SR)
    out = []
    for s in range(0, n, chunk):
        a, b = max(0, s - ctx), min(n, s + chunk + ctx)
        x = proc.feature_extractor(seg[a:b], sampling_rate=SR, return_tensors="pt").input_values
        with torch.no_grad():
            lp = torch.log_softmax(model(x).logits[0], dim=-1).numpy()
        f0 = int(round((s - a) / 320))
        f1 = f0 + int(round(min(chunk, n - s) / 320))
        out.append(lp[f0:f1])
    return np.concatenate(out)


def word_tokens(word, vocab):
    out = []
    for ch in word:
        for c in (ch, _ALT.get(ch)):
            if c and c in vocab:
                out.append(vocab[c])
                break
    return out


def ctc_align(logp, tokens, blank):
    """Viterbi بۆ CTC. دەگەڕێتەوە: (فڕەیمی دەستپێک، فڕەیمی کۆتایی، نمرەی هەر تۆکنێک) یان None."""
    T, N = logp.shape[0], len(tokens)
    if N == 0 or T < N:
        return None
    S = 2 * N + 1
    lab = np.full(S, blank, dtype=np.int64)
    lab[1::2] = tokens
    em = logp[:, lab]
    NEG = -1e30
    skip = np.zeros(S, bool)
    skip[2:] = (lab[2:] != blank) & (lab[2:] != lab[:-2])
    dp = np.full(S, NEG)
    dp[0] = em[0, 0]
    dp[1] = em[0, 1]
    bp = np.zeros((T, S), np.uint8)
    idx = np.arange(S)
    for t in range(1, T):
        b = np.full(S, NEG); b[1:] = dp[:-1]
        c = np.full(S, NEG); c[2:] = np.where(skip[2:], dp[:-2], NEG)
        st = np.stack((dp, b, c))
        k = st.argmax(0)
        bp[t] = k
        dp = st[k, idx] + em[t]
    s = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    states = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(bp[t, s])
    start = np.full(N, -1)
    end = np.full(N, -1)
    tot = np.zeros(N)
    cnt = np.zeros(N)
    for t in range(T):
        s = states[t]
        if s & 1:
            i = s >> 1
            if start[i] < 0:
                start[i] = t
            end[i] = t
            tot[i] += em[t, s]
            cnt[i] += 1
    return start, end, tot / np.maximum(cnt, 1)


def get_emissions(al, audio, cache_file=None):
    """log-probabilityی هەموو دەنگەکە (یەک جار). لە فایل پاشەکەوت دەکرێت بۆ ئەوەی گۆڕانکاریی دواتر مۆدێل دووبارە نەخاتە کار."""
    if cache_file and os.path.exists(cache_file):
        try:
            return np.load(cache_file).astype(np.float32)
        except Exception:
            pass
    print("      ... مۆدێلی ڕێکخستن دەنگەکە دەخوێنێتەوە (چەند خولەک)")
    lp = emissions(al, audio, 0.0)
    if cache_file:
        try:
            np.save(cache_file, lp.astype(np.float16))
        except Exception:
            pass
    return lp


def _p(args, name, default):
    return getattr(args, name, default)


def place_cut(e, g0, g1, lead, long_pause):
    """شوێنی بڕین لە نێوان کۆتایی دوایین پیتی ئایەتی یەکەم (g0) و دەستپێکی یەکەم پیتی ئایەتی دووەم (g1).
    هەرگیز لە دەرەوەی [g0, g1] نابێت (نە نیوەی وشە، نە وشەی کۆتایی بۆ ئایەتی تر)."""
    gap = g1 - g0
    if gap < 0.06:
        return (g0 + g1) / 2
    if gap >= long_pause:                 # وەستانی درێژ: هەموو بێدەنگییەکە لای ئایەتی پێشوو دەمێنێتەوە
        return max(g0 + 0.02, g1 - lead)
    c, _, q = find_cut(e, g0, g1, back=0.0, fwd=0.0, sigma=0.3, min_dur=0.04)
    if q < 0.6:                           # وەستانی ڕوون نییە: نزیک دەستپێکی وشەی دواتر (دەنگی درێژکراو لای ئایەتی پێشووە)
        c = max((g0 + g1) / 2, g1 - 0.08)
    return min(max(c, g0 + 0.02), g1 - 0.02)


def boundary_flags(args, vinfo, a_, b_, gap):
    nf = []
    conf = min(vinfo.get(a_, {}).get("conf", 0.0), vinfo.get(b_, {}).get("conf", 0.0))
    if conf < args.ctc_min_conf:
        nf.append(f"دڵنیایی مۆدێلی ڕێکخستن لەم سنوورە نزمە ({conf:.1f})")
    return nf


def ctc_pass(order, first, last, ref, cuts, flags, quals, moves, okb, st, en, e, lp_all, al, args, dur):
    """سنوورەکان بە ڕێکخستنی پیتەکان دەگۆڕێت. دەنگ بەپێی سنوورە دڵنیاکان (وەستانی قووڵ) دەکرێتە پارچە،
    و دەقی ڕاستی ئایەتەکانی هەر پارچەیەک بە دەنگەکەوە دەلکێنرێت.
    یاساکان: بڕین هەمیشە لە نێوان کۆتایی دوایین پیتی ئایەتی یەکەم و دەستپێکی یەکەم پیتی ئایەتی دووەمە.
    ئەگەر وەستان >= long_pause بوو، هەموو بێدەنگییەکە لە کۆتایی ئایەتی پێشوو دەمێنێتەوە.
    دەگەڕێتەوە: (دەستپێکی نوێ، کۆتایی نوێ، vinfo)."""
    lead = _p(args, "lead", 0.12)
    long_pause = _p(args, "long_pause", 1.0)
    B = list(zip(order, order[1:]))
    n = len(B)
    edge = [quals[b] >= args.anchor_q and moves[b] <= 0.5 and okb[b] for b in B]
    t_s0 = max(0.0, st[first[order[0]]] - 1.5)
    t_e0 = min(dur, en[last[order[-1]]] + 3.0)

    def tpos(i):
        return t_s0 if i < 0 else (t_e0 if i >= n else cuts[B[i]])

    def edges():
        return [-1] + [k for k in range(n) if edge[k]] + [n]

    while True:                       # پارچەی زۆر درێژ لە باشترین وەستانی ناوەندی دەبڕدرێت
        changed = False
        E = edges()
        for i0, i1 in zip(E, E[1:]):
            if tpos(i1) - tpos(i0) > args.max_seg:
                mid = (tpos(i0) + tpos(i1)) / 2
                cand = [k for k in range(i0 + 1, i1) if quals[B[k]] >= args.min_pause and okb[B[k]]]
                if cand:
                    edge[min(cand, key=lambda k: abs(cuts[B[k]] - mid))] = True
                    changed = True
                    break
        if not changed:
            break

    vocab, blank = al["vocab"], al["blank"]
    new_first = new_last = None
    vinfo = {}
    E = edges()
    for i0, i1 in zip(E, E[1:]):
        interior = list(range(i0 + 1, i1))          # هەموو پارچەیەک ڕێک دەخرێت، تەنانەت ئەگەر تەنها یەک ئایەتی تێدا بێت
        t0, t1 = tpos(i0), tpos(i1)
        v_first, v_last = order[i0 + 1], order[i1]
        r0, r1 = first[v_first], last[v_last]
        toks, span = [], {}
        for r in range(r0, r1 + 1):
            tk = word_tokens(ref[r], vocab)
            span[r] = (len(toks), len(toks) + len(tk) - 1) if tk else None
            toks += tk
        f0 = int(round(t0 / CTC_FRAME))
        f1 = min(len(lp_all), int(round(t1 / CTC_FRAME)))
        res = None
        if len(toks) > 1 and f1 - f0 > 50:
            res = ctc_align(lp_all[f0:f1], toks, blank)
        if res is None:
            for k in interior:
                flags[B[k]] = flags[B[k]] + ["ڕێکخستنی CTC بۆ ئەم پارچەیە نەکرا"]
            continue
        fs, fe, sc = res

        def tt(frame):
            return (f0 + frame) * CTC_FRAME

        # زانیاری هەر ئایەتێک: یەکەم پیتی دەستپێک و دوایین پیتی کۆتایی
        for v in order[i0 + 1: i1 + 1]:
            w0, w1 = first[v], last[v]
            if span.get(w0) and span.get(w1):
                near = [span[r] for r in (w0, w0 + 1, w1 - 1, w1) if r in span and span[r]]
                conf = float(np.mean([sc[i] for lo_, hi_ in near for i in range(lo_, hi_ + 1)])) if near else -99.0
                ft, lt_ = span[w0][0], span[w1][1]
                wl = []
                for r_ in range(w0, w1 + 1):
                    sp_ = span.get(r_)
                    wl.append({"s": tt(fs[sp_[0]]) if sp_ else None, "e": tt(fe[sp_[1]] + 1) if sp_ else None})
                vinfo[v] = {"words": wl, "tf": tt(fs[ft]), "tl": tt(fe[lt_] + 1),
                            "th": tt(fe[min(ft + 9, lt_)] + 1),      # کۆتایی ١٠ پیتی یەکەم
                            "tts": tt(fs[max(lt_ - 9, ft)]),         # دەستپێکی ١٠ پیتی کۆتایی
                            "last_tok": int(toks[lt_]), "conf": conf}

        if i0 == -1 and span.get(r0):
            new_first = max(0.0, tt(fs[span[r0][0]]) - lead)
        if i1 == n and span.get(r1):
            tl = tt(fe[span[r1][1]] + 1)
            c, _, q = find_cut(e, tl, tl, back=0.0, fwd=0.8, sigma=0.4, min_dur=0.06)
            new_last = min(dur, c if q >= 0.6 else tl + 0.25)
        prev = tpos(i0)
        for k in interior:
            a_, b_ = B[k]
            ia, ib = last[a_], first[b_]
            if not span.get(ia) or not span.get(ib):
                continue
            g0, g1 = tt(fe[span[ia][1]] + 1), tt(fs[span[ib][0]])
            c = place_cut(e, g0, g1, lead, long_pause)
            c = max(c, prev + 0.3)
            prev = c
            cuts[B[k]] = c
            flags[B[k]] = boundary_flags(args, vinfo, a_, b_, g1 - g0)
    # سنوورە دڵنیاکان (پارچە-جیاکەرەکان) ــیش بە هەمان یاسا ڕێک دەخرێنەوە، بۆ ئەوەی بێدەنگیی درێژ لای ئایەتی پێشوو بمێنێتەوە
    for k in range(n):
        if not edge[k]:
            continue
        a_, b_ = B[k]
        if a_ in vinfo and b_ in vinfo:
            g0, g1 = vinfo[a_]["tl"], vinfo[b_]["tf"]
            if g1 > g0:
                lo_ = cuts[B[k - 1]] + 0.3 if k > 0 else 0.0
                cuts[B[k]] = max(place_cut(e, g0, g1, lead, long_pause), lo_)
                flags[B[k]] = boundary_flags(args, vinfo, a_, b_, g1 - g0)
    return new_first, new_last, vinfo


def _mass(lp, blank, a_t, b_t, exclude=None):
    """چەند چرکە دەنگی (نا-بێدەنگ) لە ماوەی [a_t, b_t] هەیە بەپێی مۆدێل."""
    fa, fb = int(a_t / CTC_FRAME), int(b_t / CTC_FRAME)
    if fb <= fa or fa >= len(lp):
        return 0.0
    pr = np.exp(lp[fa:min(fb, len(lp))])
    nb = 1.0 - pr[:, blank]
    if exclude:
        nb = nb - pr[:, exclude].sum(1)
    return float(np.clip(nb, 0.0, 1.0).sum() * CTC_FRAME)


def greedy_text(lp, al):
    inv = al.setdefault("inv", {i: c for c, i in al["vocab"].items()})
    out, prev = [], -1
    for i in lp.argmax(1):
        if i != prev and i != al["blank"]:
            ch = inv.get(int(i), "")
            if len(ch) == 1:
                out.append(ch)
        prev = i
    return norm("".join(out))


def _coverage(decoded, expected):
    """چەند لە پیتە چاوەڕوانکراوەکان (بە ڕیزبەندی) لە دەقی خوێندراوەکەدا هەن. پیتی زیادە کێشە نییە."""
    from difflib import SequenceMatcher
    if not expected:
        return 1.0
    if not decoded:
        return 0.0
    sm = SequenceMatcher(None, decoded, expected, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(expected)


def verify_and_repair(order, cuts, new_first, new_last, vinfo, lp_all, al, args, dur, first, last, ref):
    """پشکنینی سەرەتا و کۆتایی هەر ئایەتێک و چاککردنی یەک جار. دەگەڕێتەوە: (دەستپێکی نوێ، کۆتایی نوێ، هەڵەکان، نمرەی decode)."""
    B = list(zip(order, order[1:]))
    blank = al["blank"]
    lead = _p(args, "lead", 0.12)
    leak = _p(args, "leak_s", 0.25)
    dmin = _p(args, "decode_min", 0.50)
    vow = [al["vocab"][c] for c in "اوي" if c in al["vocab"]]
    state = {"first": new_first, "last": new_last}

    def bounds(v):
        i = order.index(v)
        s = state["first"] if i == 0 else cuts[B[i - 1]]
        e_ = state["last"] if i == len(order) - 1 else cuts[B[i]]
        return s, e_

    dscore, soft = {}, {}

    def check(v):
        if v == 0 or v not in vinfo:
            return []
        s, e_ = bounds(v)
        tf, tl = vinfo[v]["tf"], vinfo[v]["tl"]
        errs = []
        w0, w1 = first[v], last[v]
        letters = "".join(ref[w0:w1 + 1])
        K = min(10, len(letters))
        exp_s, exp_e = letters[:K], letters[-K:]
        sc = []

        def decode_check(a0_t, a1_t, expected, tag):
            a0, a1 = max(0, int(a0_t / CTC_FRAME)), int(a1_t / CTC_FRAME)
            ds = greedy_text(lp_all[a0:a1], al)
            if len(ds) < 0.5 * len(expected):          # مۆدێلەکە کەم پیتی بیستووە (دەنگی درێژکراو/ئیفێکت): بڕیار نادرێت
                soft.setdefault(v, []).append(f"پشکنینی {tag} ناڕوون بوو (تەنها «{ds}» خوێندرایەوە)")
                return None
            cov = _coverage(ds, expected)
            if cov < dmin:
                errs.append((tag[0].upper() + "_DEC",
                             f"{'یەکەم' if tag == 'start' else 'دوایین'} وشەکانی فایلەکە لەگەڵ دەقی ڕاست ناگونجێن "
                             f"(گونجان {cov:.2f}: «{ds}» بەرانبەر «{expected}»)"))
            return cov

        if s is not None:
            if s > tf - 0.005:
                errs.append(("S_IN", "دەستپێکی فایلەکە لە ناو یەکەم پیتی ئایەتەکەدایە (نیوەی وشە)"))
            else:
                m = _mass(lp_all, blank, s, tf - lead)
                if m > leak:
                    errs.append(("S_LEAK", f"پێش یەکەم وشە دەنگی ئایەتێکی تر هەیە ({m:.2f} چرکە)"))
            c = decode_check(max(s, tf - 0.3), vinfo[v].get("th", tf + 1.8) + 0.3, exp_s, "start")
            if c is not None:
                sc.append(c)
        if e_ is not None:
            if e_ < tl + 0.005:
                errs.append(("E_EARLY", "کۆتایی فایلەکە پێش دوایین پیتی ئایەتەکەیە (وشەی کۆتایی ناتەواوە)"))
            else:
                m = _mass(lp_all, blank, tl + 0.15, e_, exclude=[vinfo[v]["last_tok"]] + vow)
                if m > leak:
                    errs.append(("E_LEAK", f"دوای دوایین وشە دەنگی ئایەتی دواتر هەیە ({m:.2f} چرکە)"))
            c = decode_check(vinfo[v].get("tts", tl - 1.8) - 0.3, min(e_, tl + 0.5), exp_e, "end")
            if c is not None:
                sc.append(c)
        dscore[v] = min(sc) if sc else 1.0
        return errs

    errs = {v: check(v) for v in order}
    for v in [v for v in order if errs[v]]:                       # چاککردن: یەک جار
        i = order.index(v)
        codes = {c for c, _ in errs[v]}
        if i > 0 and codes & {"S_IN", "S_LEAK"}:
            a = order[i - 1]
            if a in vinfo and v in vinfo:
                cuts[(a, v)] = min(max(vinfo[v]["tf"] - lead, vinfo[a]["tl"] + 0.02), vinfo[v]["tf"] - 0.02)
        elif i == 0 and codes & {"S_IN", "S_LEAK"}:
            state["first"] = max(0.0, vinfo[v]["tf"] - lead)
        if i < len(order) - 1 and codes & {"E_EARLY", "E_LEAK"}:
            b = order[i + 1]
            if b in vinfo and v in vinfo:
                tl_a, tf_b = vinfo[v]["tl"], vinfo[b]["tf"]
                if "E_EARLY" in codes:
                    newc = min(max(tf_b - lead, tl_a + 0.02), tf_b - 0.02)
                else:
                    newc = max(min(cuts[(v, b)], tl_a + 0.25), tl_a + 0.02)
                cuts[(v, b)] = newc
        elif i == len(order) - 1 and "E_EARLY" in codes:
            state["last"] = min(dur, vinfo[v]["tl"] + 0.3)
    final = {v: [m for _, m in check(v)] for v in order}
    return state["first"], state["last"], final, dscore, soft


ISTIADHA_U = "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيۡطَٰنِ ٱلرَّجِيمِ"
BASMALA_U = "بِسۡمِ ٱللَّهِ ٱلرَّحۡمَٰنِ ٱلرَّحِيمِ"


def sound_end(e, t0, t_max):
    """یەکەم شوێن دوای t0 کە دەنگەکە بۆ ٠.١٢ چرکە ١٠ dB دادەبەزێت (کۆتایی دەنگی درێژکراو)."""
    a, b = int(t0 / 0.01), int(t_max / 0.01)
    if b <= a or a >= len(e):
        return t_max
    db = 20 * np.log10(e + 1e-9)
    L = np.percentile(db[max(0, a - 300):min(len(db), b + 300)], 80)
    run = 0
    for i, low in enumerate(db[a:min(b, len(db))] < L - 10):
        run = run + 1 if low else 0
        if run >= 12:
            return (a + i - run + 1) * 0.01
    return t_max


def build_words(v, w0, w1, ref, st, en, vinfo, e, v_start, v_end):
    """کاتی هەر وشەیەکی ئایەتێک (کاتی ڕەها لە فایلی سورەت). وشە درێژکراوەکان تا وشەی دواتر یان تا کۆتایی دەنگەکە درێژ دەکرێنەوە."""
    info = vinfo.get(v, {}).get("words")
    ws = []
    for k, r in enumerate(range(w0, w1 + 1)):
        if info and info[k]["s"] is not None:
            ws.append({"w": ref[r], "s": info[k]["s"], "e": info[k]["e"], "src": "ctc"})
        else:
            ws.append({"w": ref[r], "s": float(st[r]), "e": float(en[r]), "src": "whisper"})
    for k, w in enumerate(ws):
        w["s"] = min(max(w["s"], v_start), v_end)
        w["e"] = min(max(w["e"], w["s"]), v_end)
        if k:
            w["s"] = max(w["s"], ws[k - 1]["s"])
    for k in range(len(ws) - 1):                      # درێژکردنەوەی کۆتایی وشە بەپێی دەنگی ڕاستەقینە
        gap = ws[k + 1]["s"] - ws[k]["e"]
        if gap < 0.3:
            ws[k]["e"] = ws[k + 1]["s"]
        else:                                         # ئەگەر دەنگ بەردەوام بوو تا وشەی دواتر، وشەکە درێژ دەبێتەوە؛ ئەگەر وەستان هەبوو لەوێ کۆتایی دێت
            ws[k]["e"] = max(ws[k]["e"], sound_end(e, ws[k]["e"] - 0.05, ws[k + 1]["s"]))
    last = ws[-1]
    last["e"] = min(v_end, max(last["e"], sound_end(e, last["e"] - 0.05, min(v_end, last["e"] + 4.0))))
    return [{"w": w["w"], "s": round(w["s"], 3), "e": round(max(w["e"], w["s"] + 0.03), 3), "src": w["src"]} for w in ws]


def map_uthmani(words, uth_text):
    """وشەکانی کات‌دراو (ڕێنووسی ئاسایی) دەگوازێتەوە بۆ وشەکانی دەقی عوسمانی (بە تەشکیل).
    ئەگەر ژمارەی وشەکان جیاواز بوو، بە ڕێکخستنی نزیکەیی و دابەشکردنی کات بەپێی ژمارەی پیتەکان."""
    uth = [w for w in uth_text.split() if norm(w)]      # نیشانەی وەستان (ۖ ۛ ...) وشە نین
    un = [norm(w) for w in uth]
    rw = [w["w"] for w in words]
    out = [None] * len(uth)
    if len(uth) == len(words):
        for j in range(len(uth)):
            out[j] = (words[j]["s"], words[j]["e"], words[j]["src"])
    else:
        _, mp = align(rw, un)
        inv = {j: i for i, j in mp.items()}
        for j, i in inv.items():
            out[j] = (words[i]["s"], words[i]["e"], words[i]["src"])
        anchors = [-1] + sorted(inv) + [len(uth)]
        for a_, b_ in zip(anchors, anchors[1:]):
            js = list(range(a_ + 1, b_))
            if not js:
                continue
            ia = inv[a_] + 1 if a_ >= 0 else 0
            ib = inv[b_] if b_ < len(uth) else len(words)
            if ib > ia:
                t0, t1 = words[ia]["s"], words[ib - 1]["e"]
            else:
                t0 = words[ia - 1]["e"] if ia > 0 else words[0]["s"]
                t1 = words[ib]["s"] if ib < len(words) else words[-1]["e"]
            tot = sum(len(un[j]) for j in js) or 1
            acc = 0
            for j in js:
                out[j] = (t0 + (t1 - t0) * acc / tot, t0 + (t1 - t0) * (acc + len(un[j])) / tot, "approx")
                acc += len(un[j])
    return uth, out


def write_words(plan, uth_surah, name, n, suffix, ext, outdir, folder, src_name, person, sel, partial, ayah):
    """فایلی وشە-بە-وشە: دەقی ڕاستی قورئان (بە تەشکیل) لەگەڵ کاتی هەر وشەیەک."""
    verses = []
    for it in plan["verses"]:
        if sel and not sel(it["verse"]):
            continue
        v = it["verse"]
        words = it.get("words")
        if not words:
            continue
        if v == 0:
            pre = plan["preamble"]
            text = {"isti": ISTIADHA_U, "bism": BASMALA_U, "both": ISTIADHA_U + " " + BASMALA_U}.get(pre, "")
        else:
            text = next((x["text"] for x in uth_surah["verses"] if x["id"] == v), None)
        if not text:
            continue
        uth, tm = map_uthmani(words, text)
        base = it["start"]
        wl = []
        for k, (w, t) in enumerate(zip(uth, tm)):
            if t is None:
                continue
            wl.append({"i": k + 1, "word": w,
                       "start": round(max(0.0, t[0] - base), 3), "end": round(max(0.0, t[1] - base), 3),
                       "abs_start": round(t[0], 3), "abs_end": round(t[1], 3), "timing": t[2]})
        verses.append({"verse": v, "file": f"{n:03d}_{v:03d}{suffix}{ext}", "text": text,
                       "start": round(it["start"], 3), "end": round(it["end"], 3),
                       "duration": round(it["end"] - it["start"], 3), "words": wl})
    doc = {"person": person, "surah": n, "name": uth_surah.get("name", ""), "source": src_name, "folder": folder,
           "text_source": "quran-full.json",
           "note": "start/end = چرکە لە دەستپێکی فایلی ئایەتەوە؛ abs_start/abs_end = چرکە لە دەستپێکی فایلی سورەتی تەواوەوە",
           "verses": verses}
    wdir = os.path.join(outdir, folder)                 # فۆڵدەری وشەکان هەمان ناوی سورەتی هەیە (ژمارە + ناو)
    os.makedirs(wdir, exist_ok=True)
    fn = f"{n:03d}_words" + (f"_ayah_{ayah[0]}-{ayah[1]}" if partial else "") + f"{suffix}.json"
    json.dump(doc, open(os.path.join(wdir, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    old = os.path.join(outdir, "WORDS")                 # فۆڵدەری کۆنی WORDS: ئەگەر تەنها فایلی وشەکانی خۆمانی تێدا بوو، دەسڕدرێتەوە
    if os.path.isdir(old):
        names = os.listdir(old)
        if names and all(re.fullmatch(r"\d{3}_words.*\.json", x) for x in names):
            shutil.rmtree(old, ignore_errors=True)
        elif not names:
            os.rmdir(old)
    return os.path.join(wdir, fn)


def make_plan(path, surah, hyp, audio, args):
    allv = surah["verses"]
    vw_all = [words_of(v["text"]) for v in allv]
    hyp_words = [norm(h["word"]) for h in hyp]
    keep = [i for i, w in enumerate(hyp_words) if w]
    hyp = [hyp[i] for i in keep]
    hyp_words = [hyp_words[i] for i in keep]
    if not hyp_words:
        raise RuntimeError("Whisper هیچ وشەیەکی نەدۆزییەوە")

    s0, e0 = detect_range(hyp_words, vw_all)
    verses = allv[s0:e0 + 1]
    vw = vw_all[s0:e0 + 1]
    ids = [v["id"] for v in verses]
    note = None
    if s0 != 0 or e0 != len(allv) - 1:
        note = f"دەنگەکە تەنها ئایەتی {ids[0]} تا {ids[-1]} لەخۆ دەگرێت"

    variant, pre = choose_preamble(hyp_words, vw[0], surah["id"])
    ref, owner = list(pre), [0] * len(pre)
    for vid, ws in zip(ids, vw):
        ref += ws
        owner += [vid] * len(ws)
    _, mapping = align(ref, hyp_words)
    wt = word_times(ref, mapping, hyp, len(audio) / SR)
    if wt is None:
        raise RuntimeError("هیچ وشەیەک لەگەڵ دەقی ڕاست یەک نەهاتەوە، دڵنیابە سورەتەکە ڕاستە")
    st, en, ok = wt
    e = energy_track(audio)
    dur = len(audio) / SR

    first, last = {}, {}
    for i, o in enumerate(owner):
        first.setdefault(o, i)
        last[o] = i
    order = ([0] if pre else []) + ids

    cuts, flags = {}, {}
    quals, moves, okb = {}, {}, {}
    prev_cut = 0.0
    for a_, b_ in zip(order, order[1:]):
        ia, ib = last[a_], first[b_]
        t_a, t_b = en[ia], st[ib]
        f = []
        if ok[ia] and ok[ib]:
            rt = repeated_tail(ref, hyp_words, hyp, ia, mapping[ia], mapping[ib], first[a_])
            if rt:
                t_a = max(t_a, rt[0])
                f.append(f"قاریەکە {rt[1]} وشەی کۆتایی دووبارە کردووەتەوە (لە فایلی ئایەتی {a_} ماوەتەوە)")
        t, moved, q = find_cut(e, t_a, t_b, floor=prev_cut + 0.6)
        t = max(t, prev_cut + 0.3)
        prev_cut = t
        cuts[(a_, b_)] = t
        quals[(a_, b_)], moves[(a_, b_)], okb[(a_, b_)] = q, moved, bool(ok[ia] and ok[ib])
        if not ok[ia] or not ok[ib]:
            f.append("وشەی سنوور لەگەڵ Whisper یەک نەهاتەوە (کات خەمڵێنراوە)")
        if q < args.min_pause:
            f.append(f"وەستانی ڕوون نییە (باشی={q:.1f})")
        if moved > 1.0:
            f.append(f"سنوور {moved:.1f} چرکە دوای/پێش ئەو کاتەی Whisper خەمڵاندبووی گوازرایەوە (گوێی لێ بگرە)")
        flags[(a_, b_)] = f

    new_first = new_last = None
    verr, dscore, soft = {}, {}, {}
    vinfo = {}
    if len(order) >= 2:
        al = get_aligner(args)
        if al is not None:
            lp_all = get_emissions(al, audio, getattr(args, "emis_cache", None))
            new_first, new_last, vinfo = ctc_pass(order, first, last, ref, cuts, flags, quals, moves, okb,
                                                  st, en, e, lp_all, al, args, dur)
            new_first, new_last, verr, dscore, soft = verify_and_repair(order, cuts, new_first, new_last, vinfo,
                                                                        lp_all, al, args, dur, first, last, ref)

    items = []
    for idx, v in enumerate(order):
        if idx == 0:
            s_ = new_first if new_first is not None else max(0.0, st[first[v]] - 0.15)   # بێدەنگی سەرەتا دەبڕدرێت
        else:
            s_ = cuts[(order[idx - 1], v)]
        if idx + 1 < len(order):
            t_end = cuts[(v, order[idx + 1])]
        else:
            il = last[v]
            t_e = en[il]
            if ok[il]:
                rt = repeated_tail(ref, hyp_words, hyp, il, mapping[il], None, first[v])
                if rt:
                    t_e = max(t_e, rt[0])
            tc, _, q = find_cut(e, t_e, t_e, back=0.3, fwd=3.0)
            t_end = new_last if new_last is not None else min(dur, tc if q >= args.min_pause else t_e + 0.25)
        rng = range(first[v], last[v] + 1)
        matched = sum(1 for i in rng if ok[i]) / max(1, len(rng))
        fl = []
        if idx > 0:
            fl += flags[(order[idx - 1], v)]
        if idx + 1 < len(order):
            fl += flags[(v, order[idx + 1])]
        if matched < 0.6:
            fl.append(f"تەنها {matched:.0%}ی وشەکان یەک هاتنەوە")
        text = (ISTIADHA + " / " + BASMALA) if v == 0 else " ".join(vw[ids.index(v)])
        items.append({"verse": v, "start": round(s_, 3), "end": round(t_end, 3),
                      "match": round(matched, 2), "flags": fl + soft.get(v, []), "errors": verr.get(v, []),
                      "decode": round(dscore[v], 2) if v in dscore else None, "text": text,
                      "words": build_words(v, first[v], last[v], ref, st, en, vinfo, e, s_, t_end)})

    # ئایا دەنگ پێش یەکەم یان دوای دوایین وشەی یەکهاتوو بەردەوامە؟ (نیشانەی ئایەتی لەبیرچوو)
    jf, jl = min(mapping.values()), max(mapping.values())
    lead = [h for h in hyp[:jf]]
    trail = [h for h in hyp[jl + 1:]]
    if len(trail) >= 4:
        items[-1]["flags"].append(
            f"دەنگ دوای ئەم ئایەتە بەردەوامە ({len(trail)} وشە، {trail[-1]['end'] - trail[0]['start']:.0f} چرکە)، "
            f"لەوانەیە ئایەتی دواتر لەبیر چووبێت")
    n_pre = len(pre)
    if len(lead) >= max(4, n_pre + 3):
        items[0]["flags"].append(
            f"{len(lead)} وشە پێش یەکەم ئایەت هەن کە ناناسرێنەوە، لەوانەیە ئایەتی پێشوو لەبیر چووبێت")

    real = [it for it in items if it["verse"] > 0]
    cps = [len("".join(vw[ids.index(it["verse"])])) / max(0.05, it["end"] - it["start"]) for it in real]
    if cps:
        med = float(np.median(cps))
        for it, c in zip(real, cps):
            if c > med * 1.8 or c < med / 1.8:
                it["flags"].append(f"درێژی نائاسایی ({c:.1f} پیت/چرکە، ناوەند {med:.1f}) - لەوانەیە قاریەکە دووبارە کردبێتەوە")
    return {"surah": surah["id"], "preamble": variant, "note": note, "verified": bool(dscore),
            "duration": round(dur, 3), "verses": items}


# ------------------------------------------------------------------ پشکنینی دووەم: everyayah
def everyayah_check(plan, reciter, cache_dir, tol):
    """ڕێژەی درێژی هەر ئایەتێک لەگەڵ قاریی دیکە بەراورد دەکات (نەک کاتی ڕەها)."""
    s = plan["surah"]
    ref_d = {}
    for it in plan["verses"]:
        v = it["verse"]
        if v == 0:
            continue
        fn = os.path.join(cache_dir, f"{s:03d}{v:03d}.mp3")
        if not os.path.exists(fn):
            url = f"https://everyayah.com/data/{reciter}/{s:03d}{v:03d}.mp3"
            urllib.request.urlretrieve(url, fn)
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", fn], capture_output=True, text=True).stdout
        ref_d[v] = float(out.strip())
    tot_ref = sum(ref_d.values())
    mine = {it["verse"]: it["end"] - it["start"] for it in plan["verses"] if it["verse"] > 0}
    tot_mine = sum(mine.values())
    for it in plan["verses"]:
        v = it["verse"]
        if v == 0:
            continue
        a, b = mine[v] / tot_mine, ref_d[v] / tot_ref
        if abs(a - b) / b > tol:
            it["flags"].append(f"لەگەڵ {reciter} جیاوازە: ڕێژەی {a:.3f} بەرانبەر {b:.3f}")


# ------------------------------------------------------------------ بڕین
def cut_files(src, plan, outdir, suffix="", sel=None):
    ext = os.path.splitext(src)[1].lower()
    for it in plan["verses"]:
        if sel and not sel(it["verse"]):
            continue
        out = os.path.join(outdir, f"{plan['surah']:03d}_{it['verse']:03d}{suffix}{ext}")
        cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", src, "-ss", f"{it['start']:.3f}", "-to", f"{it['end']:.3f}"]
        if ext in VIDEO_EXT:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac"]
        elif ext == ".mp3":
            cmd += ["-c:a", "libmp3lame", "-q:a", "2"]
        subprocess.run(cmd + [out], check=True)


def surah_number(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.search(r"(?<!\d)(\d{3})(?!\d)", stem) or re.search(r"(?<!\d)(\d{1,3})(?!\d)", stem)
    return int(m.group(1)) if m else None


FINISH_DIR = "finsh_surah"
SRC_DIRNAMES = ("FLIE_QURAN_SURAH_NO_CUT", "FILE_QURAN_SURAH_NO_CUT")


def script_dir():
    return os.path.dirname(os.path.abspath(__file__))


def audio_files(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(MEDIA_EXT) and os.path.isfile(os.path.join(folder, f)))


def list_persons(root):
    return [d for d in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, d)) and d.lower() != FINISH_DIR]


def collect_jobs(person_dir, redo):
    """هەموو فایلەکانی قاریەک (چاوەڕوان + تەواوبوو) بۆ ناونانی دووبارەکان؛ تەنها چاوەڕوانەکان دەگەڕێنێتەوە
    (مەگەر redo). سورەتی دووبارە: ناوی فۆڵدەر و فایلەکان _2 و _3 ... وەردەگرن."""
    fin_dir = os.path.join(person_dir, FINISH_DIR)
    allf = [(os.path.join(person_dir, f), False) for f in audio_files(person_dir)]
    allf += [(os.path.join(fin_dir, f), True) for f in audio_files(fin_dir)]
    groups, bad = {}, []
    for p, fin in allf:
        n = surah_number(p)
        if n is None or not 1 <= n <= 114:
            bad.append(p)
            continue
        groups.setdefault(n, []).append((p, fin))
    jobs = []
    for n, lst in groups.items():
        lst.sort(key=lambda x: (bool(re.search(r"copy|\(\d+\)", os.path.basename(x[0]), re.I)),
                                len(os.path.basename(x[0])), os.path.basename(x[0])))
        base = os.path.splitext(os.path.basename(lst[0][0]))[0].strip()
        for i, (p, fin) in enumerate(lst):
            suffix = "" if i == 0 else f"_{i + 1}"
            jobs.append({"src": p, "n": n, "folder": base + suffix, "suffix": suffix, "finished": fin})
    if not redo:
        jobs = [j for j in jobs if not j["finished"]]
    jobs.sort(key=lambda j: (j["n"], j["suffix"]))
    return jobs, bad


def ask_text(prompt):
    return input(prompt).strip()


def ask_int(prompt, default, lo, hi):
    while True:
        txt = ask_text(prompt)
        if not txt:
            return default
        if txt.isdigit() and lo <= int(txt) <= hi:
            return int(txt)
        print(f"  please enter a number between {lo} and {hi} (or press Enter for {default})")


def migrate_legacy_cache(cache_dir, person, jobs):
    """کاشی کۆن (_cache\\NNN، پێش پشتگیریی چەند قاری) دەگوازرێتەوە بۆ قاریی هەڵبژێردراو."""
    legacy = [d for d in os.listdir(cache_dir) if re.fullmatch(r"\d{3}", d)] if os.path.isdir(cache_dir) else []
    if not legacy or os.path.isdir(os.path.join(cache_dir, person)):
        return
    print(f"\nFound old cache for {len(legacy)} surahs (made before multi-person support).")
    ans = ask_text(f'Does it belong to "{person}"? Reusing it saves hours. (y/n): ').lower()
    if not ans.startswith("y"):
        return
    moved = 0
    for j in jobs:
        old = os.path.join(cache_dir, f"{j['n']:03d}")
        new = os.path.join(cache_dir, person, j["folder"])
        if os.path.isdir(old) and not j["suffix"] and not os.path.exists(new):
            os.makedirs(os.path.dirname(new), exist_ok=True)
            shutil.move(old, new)
            moved += 1
    print(f"  reused cache for {moved} surahs.")


def process(job, quran, args):
    src, n, folder, suffix = job["src"], job["n"], job["folder"], job["suffix"]
    surah = quran[n - 1]
    outdir = os.path.join(args.out, folder)               # تەنها فایلی دەنگ لێرە دروست دەبن
    errdir = os.path.join(outdir, "ERROR")                # فایلە سەرنەکەوتووەکان + ڕاپۆرت، لە ناو هەمان فۆڵدەری سورەت
    work = os.path.join(args.cache_dir, args.person, folder)   # ئەنجامی Whisper و مۆدێل و پلان (بۆ هەر قاری جیا)
    os.makedirs(work, exist_ok=True)
    args.emis_cache = os.path.join(work, "emissions.npy")
    plan_path = os.path.join(work, "plan.json")
    ayah = args.ayah_range                                # (لە، تا) یان None بۆ هەموو سورەتەکە
    partial = ayah is not None and not (ayah[0] <= 1 and ayah[1] >= len(surah["verses"]))

    def sel(v):
        if not partial:
            return True
        return ayah[0] <= v <= ayah[1] or (v == 0 and ayah[0] <= 1)

    old_plan = None
    if args.words_only and os.path.exists(plan_path):          # ئەو پلانەی ئایەتە دەنگییە کۆنەکانی پێ بڕدراون
        try:
            old_plan = json.load(open(plan_path, encoding="utf-8"))
        except Exception:
            old_plan = None
    if args.reuse_plan and os.path.exists(plan_path):
        plan = json.load(open(plan_path, encoding="utf-8"))
    else:
        audio = load_audio(src)
        tr_path = os.path.join(work, "transcript.json")
        if os.path.exists(tr_path):
            hyp = json.load(open(tr_path, encoding="utf-8"))
        else:
            print(f"[{n:03d}] Whisper ({args.model}) ...")
            hyp = run_whisper(src, args.model)
            json.dump(hyp, open(tr_path, "w", encoding="utf-8"), ensure_ascii=False)
        plan = make_plan(src, surah, hyp, audio, args)
        if args.check_everyayah:
            cache = os.path.join(args.cache_dir, "_everyayah"); os.makedirs(cache, exist_ok=True)
            try:
                everyayah_check(plan, args.check_everyayah, cache, args.everyayah_tol)
            except Exception as ex:
                print(f"! پشکنینی everyayah سەرنەکەوت: {ex}")
        if not args.words_only:
            json.dump(plan, open(plan_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    if args.words_only:
        ext = os.path.splitext(src)[1].lower()
        if old_plan:                                       # کاتی دەستپێک/کۆتایی هەمان ئەوانەی فایلە دەنگییەکانن
            oldv = {it["verse"]: it for it in old_plan["verses"]}
            for it in plan["verses"]:
                if it["verse"] in oldv:
                    it["start"], it["end"] = oldv[it["verse"]]["start"], oldv[it["verse"]]["end"]
            note = ""
        else:
            note = "  (پلانی کۆن نەدۆزرایەوە، کاتەکان بەپێی بڕینی نوێن)"
        have = len([f for f in os.listdir(outdir) if f.lower().endswith(MEDIA_EXT)]) if os.path.isdir(outdir) else 0
        if not have:
            print(f"[{n:03d}] {folder} | بازدرا: هیچ فایلی ئایەتی دەنگی نەدۆزرایەوە لە {outdir}")
            return
        if not args.uth:
            print(f"[{n:03d}] ! quran-full.json نییە"); return
        wp = write_words(plan, args.uth[n - 1], surah.get("name", ""), n, suffix, ext, outdir, folder,
                         os.path.basename(src), args.person, sel if partial else None, partial, ayah)
        nw = sum(len(it.get("words") or []) for it in plan["verses"] if sel(it["verse"]))
        print(f"[{n:03d}] {folder} | فایلی وشەکان دروست کرا ({nw} وشە){note}\n      {wp}")
        return

    verified = plan.get("verified", False)
    failing = [it for it in plan["verses"] if it.get("errors") and sel(it["verse"])]
    shaky = [it for it in plan["verses"] if it["flags"] and not it.get("errors") and sel(it["verse"])]
    nfiles = sum(1 for it in plan["verses"] if sel(it["verse"]))
    pre = {"none": "بێ پێشەکی", "isti": "ئیستعاذە", "bism": "بسملە", "both": "ئیستعاذە + بسملە"}[plan["preamble"]]
    head = f"[{n:03d}] {folder} | {nfiles} فایل | {pre}"
    head += (f" | پشکنین سەرنەکەوتوو: {len(failing)} | گومانلێکراو: {len(shaky)}" if verified
             else f" | (پشکنینی CTC نەکرا) گومانلێکراو: {len(shaky)}")
    print(head)
    if plan.get("note"):
        print(f"      ! {plan['note']}")
    for it in failing:
        print(f"      ✗ ئایەتی {it['verse']} [{it['start']:.1f}-{it['end']:.1f}]: " + " | ".join(it["errors"]))
    for it in shaky[:12]:
        print(f"      ~ ئایەتی {it['verse']} [{it['start']:.1f}-{it['end']:.1f}]: " + " | ".join(it["flags"]))
    if len(shaky) > 12:
        print(f"      ~ ... و {len(shaky) - 12} ئایەتی تر (لە ERROR\\REPORT.txt)")

    if args.plan_only:
        return
    ext = os.path.splitext(src)[1].lower()
    os.makedirs(outdir, exist_ok=True)
    for it in plan["verses"]:                              # فایلی کۆنی هەمان ئایەتەکان بسڕەوە
        old = os.path.join(outdir, f"{n:03d}_{it['verse']:03d}{suffix}{ext}")
        if sel(it["verse"]) and os.path.exists(old):
            os.remove(old)
    cut_files(src, plan, outdir, suffix, sel if partial else None)

    if partial:                                             # بەشێک لە ئایەتەکان: ڕاپۆرتی سورەتی تەواو دەست نەدرێت
        report_name = f"REPORT_ayah_{ayah[0]}-{ayah[1]}.txt"
        for it in plan["verses"]:
            old = os.path.join(errdir, f"{n:03d}_{it['verse']:03d}{suffix}{ext}")
            if sel(it["verse"]) and os.path.exists(old):
                os.remove(old)
        if os.path.exists(os.path.join(errdir, report_name)):
            os.remove(os.path.join(errdir, report_name))
    else:
        report_name = "REPORT.txt"
        shutil.rmtree(errdir, ignore_errors=True)
    if failing or shaky:
        os.makedirs(errdir, exist_ok=True)
        for it in failing:                                  # فایلە سەرنەکەوتووەکان دەکرێنە ERROR (کۆپی)
            fn = f"{n:03d}_{it['verse']:03d}{suffix}{ext}"
            if os.path.exists(os.path.join(outdir, fn)):
                shutil.copy2(os.path.join(outdir, fn), os.path.join(errdir, fn))
        with open(os.path.join(errdir, report_name), "w", encoding="utf-8") as f:
            f.write(f"{folder}\n{'=' * len(folder)}\n\n")
            f.write(f"پشکنین سەرنەکەوتوو ({len(failing)}) - فایلەکانیان لەم فۆڵدەرەدا کۆپی کراون:\n")
            for it in failing:
                f.write(f"  ئایەتی {it['verse']}  [{it['start']:.2f} - {it['end']:.2f}]\n")
                for m in it["errors"]:
                    f.write(f"     - {m}\n")
            f.write(f"\nگومانلێکراو بەڵام پشکنین سەرکەوت ({len(shaky)}):\n")
            for it in shaky:
                f.write(f"  ئایەتی {it['verse']}  [{it['start']:.2f} - {it['end']:.2f}]\n")
                for m in it["flags"]:
                    f.write(f"     - {m}\n")
    if args.review_clips and (failing or shaky):
        rdir = os.path.join(errdir, "review"); os.makedirs(rdir, exist_ok=True)
        for it, nxt in zip(plan["verses"], plan["verses"][1:]):
            if not (sel(it["verse"]) and sel(nxt["verse"])):
                continue
            if it.get("errors") or nxt.get("errors") or (it["flags"] and nxt["flags"]):
                t = it["end"]
                out = os.path.join(rdir, f"{n:03d}_{it['verse']:03d}-to-{nxt['verse']:03d}.mp3")
                subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", src, "-vn",
                                "-ss", f"{max(0.0, t - 2.0):.3f}", "-to", f"{t + 2.0:.3f}", out], check=True)

    if args.uth:
        try:
            wp = write_words(plan, args.uth[n - 1], surah.get("name", ""), n, suffix, ext, outdir, folder,
                             os.path.basename(src), args.person, sel if partial else None, partial, ayah)
            print(f"      فایلی وشەکان: {wp}")
        except Exception as ex:
            print(f"      ! فایلی وشەکان دروست نەبوو ({type(ex).__name__}: {ex})")
    msg = f"[{n:03d}] بڕین تەواو بوو -> {outdir}"
    if failing:
        msg += f"  |  {len(failing)} فایل کۆپی کرا بۆ ERROR"
    print(msg)
    if not partial and not job["finished"]:                # سورەتی تەواو: فایلە سەرچاوەکە دەچێتە finsh_surah
        fin_dir = os.path.join(os.path.dirname(src), FINISH_DIR)
        os.makedirs(fin_dir, exist_ok=True)
        dest = os.path.join(fin_dir, os.path.basename(src))
        k = 2
        while os.path.exists(dest):
            root_, e_ = os.path.splitext(os.path.join(fin_dir, os.path.basename(src)))
            dest = f"{root_}_{k}{e_}"
            k += 1
        shutil.move(src, dest)
        print(f"      سەرچاوە گوازرایەوە بۆ {FINISH_DIR}")
    elif partial:
        print("      (بەشێک لە ئایەتەکان بوو، بۆیە سەرچاوە جێهێڵرا و نەگوازرایەوە)")


def main():
    base = script_dir()
    ap = argparse.ArgumentParser(description="سورەتەکانی قورئان دەبڕێت بۆ ئایەتەکان")
    ap.add_argument("--person", default=None, help="ناوی قاری (ناوی فۆڵدەرەکەی)")
    ap.add_argument("--start", type=int, default=None, help="سورەتی یەکەم")
    ap.add_argument("--end", type=int, default=None, help="سورەتی کۆتایی")
    ap.add_argument("--from-ayah", type=int, default=None, help="(کاتێک تەنها یەک سورەتە) ئایەتی یەکەم")
    ap.add_argument("--to-ayah", type=int, default=None, help="(کاتێک تەنها یەک سورەتە) ئایەتی کۆتایی")
    ap.add_argument("--yes", action="store_true", help="هیچ پرسیارێک مەکە (تەنها ئەوانەی لە سەرەوە دیاریت کردوون)")
    ap.add_argument("--quran", default=None, help="بێ ئەمە: DATA_QURAN\\quran-no-tashkeel.json")
    ap.add_argument("--out", default=os.path.join(base, "FILE_QURAN", "FILE_QURAN_AYAT_FINSH"))
    ap.add_argument("--redo", action="store_true", help="ئەو سورەتانەش بکەوە کە لە finsh_surah دان")
    ap.add_argument("--words-only", action="store_true",
                    help="تەنها فایلی وشەکان (.json) دروست بکە؛ هیچ فایلی دەنگی ناگۆڕێت و سەرچاوە ناگوازرێتەوە")
    ap.add_argument("--model", default="small", help="Whisper: tiny/base/small/medium/large-v3")
    ap.add_argument("--plan-only", action="store_true", help="تەنها پشکنین، هیچ فایلێک مەبڕە")
    ap.add_argument("--cache-dir", default=os.path.join(base, "_cache"))
    ap.add_argument("--reuse-plan", action="store_true", help="plan.json بەکاربهێنە (دوای دەستکاری)")
    ap.add_argument("--review-clips", action="store_true", help="کلیپی ٤ چرکەیی بۆ سنوورە گومانلێکراوەکان (لە ERROR\\review)")
    ap.add_argument("--check-everyayah", metavar="RECITER", help="وەک Alafasy_128kbps")
    ap.add_argument("--everyayah-tol", type=float, default=0.35)
    ap.add_argument("--precise", choices=["all", "off"], default="all",
                    help="ڕێکخستنی ورد بە مۆدێلی دەنگی عەرەبی (all) یان بێ ئەو (off)")
    ap.add_argument("--aligner-model", default=DEFAULT_ALIGNER)
    ap.add_argument("--anchor-q", type=float, default=2.5)
    ap.add_argument("--max-seg", type=float, default=150.0)
    ap.add_argument("--ctc-min-conf", type=float, default=-3.0)
    ap.add_argument("--lead", type=float, default=0.12, help="چەند چرکە پێش یەکەم پیت ئایەتی نوێ دەست پێدەکات")
    ap.add_argument("--long-pause", type=float, default=1.0, help="وەستانی درێژتر لەمە: هەموو بێدەنگییەکە لای ئایەتی پێشوو دەمێنێتەوە")
    ap.add_argument("--leak-s", type=float, default=0.25)
    ap.add_argument("--decode-min", type=float, default=0.50)
    ap.add_argument("--min-pause", type=float, default=0.8)
    args = ap.parse_args()

    qpath = None
    for cand in ("quran-no-tashkeel.json", "quran-full.json"):
        p = args.quran or os.path.join(base, "DATA_QURAN", cand)
        if os.path.exists(p):
            qpath = p
            break
    if not qpath:
        sys.exit("quran JSON not found in DATA_QURAN")
    quran = json.load(open(qpath, encoding="utf-8"))
    args.uth = None
    up_ = os.path.join(base, "DATA_QURAN", "quran-full.json")
    if os.path.exists(up_):
        args.uth = json.load(open(up_, encoding="utf-8"))
    else:
        print("! DATA_QURAN\\quran-full.json نەدۆزرایەوە، فایلی وشەکان دروست ناکرێت")

    root = None
    for d in SRC_DIRNAMES:
        p = os.path.join(base, "FILE_QURAN", d)
        if os.path.isdir(p):
            root = p
            break
    if not root:
        sys.exit("source folder FILE_QURAN\\FLIE_QURAN_SURAH_NO_CUT not found")
    persons = list_persons(root)
    if not persons:
        sys.exit(f"no person folders inside {root}")

    # ---------------------------------------------------------------- پرسیارەکان (بە ئینگلیزی)
    if args.person is None and not args.yes:
        print("Available persons:")
        for p in persons:
            pend = len(audio_files(os.path.join(root, p)))
            fin = len(audio_files(os.path.join(root, p, FINISH_DIR)))
            print(f"  - {p}   (pending: {pend}, finished: {fin})")
        print()
    person = None
    while person is None:
        name = args.person if args.person is not None else ask_text("name person: ")
        hit = [p for p in persons if p.lower() == name.strip().lower()]
        if hit:
            person = hit[0]
        else:
            print(f'  person "{name}" not found. Available: {", ".join(persons)}')
            if args.person is not None or args.yes:
                sys.exit(1)
    start = args.start if args.start is not None else (1 if args.yes else ask_int("start surah: ", 1, 1, 114))
    end = args.end if args.end is not None else (114 if args.yes else ask_int("end surah: ", 114, 1, 114))
    if end < start:
        start, end = end, start
    ayah_range = None
    if start == end:
        nv = len(quran[start - 1]["verses"])
        fa, ta = args.from_ayah, args.to_ayah
        if fa is None and ta is None and not args.yes:
            print(f"  surah {start} has {nv} ayahs. Press Enter for the whole surah.")
            fa = ask_int("start ayah: ", 1, 1, nv)
            ta = ask_int("end ayah: ", nv, 1, nv)
        fa, ta = fa or 1, ta or nv
        if ta < fa:
            fa, ta = ta, fa
        ayah_range = (fa, ta)
    args.person = person
    args.ayah_range = ayah_range
    args.out = os.path.join(args.out, person)

    person_dir = os.path.join(root, person)
    jobs, bad = collect_jobs(person_dir, args.redo or args.words_only)
    for p in bad:
        print(f"! ژمارەی سورەت لە ناوی ئەم فایلەدا نەدۆزرایەوە، بازدرا: {os.path.basename(p)}")
    jobs = [j for j in jobs if start <= j["n"] <= end]
    print(f"\nدەقی ئایەتەکان: {qpath}")
    rng = f"surah {start}" + (f" (ayah {ayah_range[0]}-{ayah_range[1]})" if ayah_range else "") if start == end \
        else f"surahs {start}-{end}"
    print(f"person: {person} | {rng} | {len(jobs)} file(s) to process\n")
    if not jobs:
        print("Nothing to do: no pending audio files for this person in that range "
              "(already finished files are in finsh_surah; use --redo to process them again).")
        return
    if not args.yes and not args.plan_only and not args.words_only:
        migrate_legacy_cache(args.cache_dir, person, jobs)
    for j in jobs:
        try:
            process(j, quran, args)
        except Exception as ex:                       # یەک سورەت کێشەی هەبوو، ئەوانی تر بەردەوام دەبن
            import traceback
            print(f"! {os.path.basename(j['src'])}: هەڵە ({type(ex).__name__}: {ex})")
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "_CRASHES.txt"), "a", encoding="utf-8") as lg:
                lg.write(f"{os.path.basename(j['src'])}\n{traceback.format_exc()}\n")


if __name__ == "__main__":
    main()
