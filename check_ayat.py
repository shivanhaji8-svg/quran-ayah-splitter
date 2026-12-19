#!/usr/bin/env python3
"""
check_ayat.py - ئایەتە بڕدراوەکان دەپشکنێت و ئەوانەی گومانیان لێیە ڕیز دەکات (هیچ فایلێک ناگۆڕێت).

ئاستی ١ (چەند چرکە):  ئایەتەکان هەموویان هەن؟ فایلی زیادە/تێکچوو؟ ERROR؟ words.json و plan.json گومانیان هەیە؟
ئاستی ٢ (خێرا، بێ مۆدێل): فایل لە ناو دەنگێکی بەرزدا دەست پێدەکات/تەواو دەبێت؟ درێژیی نائاسایی؟
ئاستی ٣ (--deep، هێواش): مۆدێلی دەنگی عەرەبی لەسەر هەر فایلێک: تەواوی دەقی ئایەتەکە دەگونجێت؟
          دەنگی ئایەتی تر لە سەرەتا/کۆتاییدا هەیە؟ کۆتایی ئایەتی پێشوو چووەتە سەرەتای ئەمەوە؟

ئەنجام:  D:\\AYAT_BAY_AYAT\\CHECK\\<قاری>\\CHECK_REPORT.txt  (بەپێی گومان ڕیز کراوە)
         D:\\AYAT_BAY_AYAT\\CHECK\\<قاری>\\clips\\  (٢.٥ چرکەی سەرەتا و کۆتایی ئەو ئایەتانەی گومانلێکراون)

بەکارهێنان:
    python check_ayat.py
    python check_ayat.py --person rizgar_kurdy --start 1 --end 60 --yes
    python check_ayat.py --deep                      (ئاستی ٣ ـیش)
"""
import argparse, json, os, re, shutil, subprocess, sys
from difflib import SequenceMatcher

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_quran_test as M

# ----------------------------------------------------------------- نمرەی گومان (زۆرتر = گومانی زۆرتر)
SCORE = {
    "missing": 100, "unreadable": 100, "extra": 40, "in_error": 50,
    "words_mismatch": 15, "words_lowconf": 20, "plan_decode": 20, "plan_flags": 15, "plan_match": 10,
    "start_loud": 12, "end_loud": 8, "rate": 20, "long_lead": 10,      # نیشانەی لاواز: لە خوێندنەوەی بەیەکەوەدا ئاساییە
    "cov_low": 45, "excess": 40, "lead_speech": 50, "trail_speech": 50,
    "first_at_edge": 35, "last_at_edge": 35, "leak_prev": 70, "leak_next": 70,
    "lead_extra": 45, "miss_start": 45, "trail_extra": 45, "miss_end": 45,
}
MSG = {
    "missing": "ئەم ئایەتە فایلی نییە", "unreadable": "فایلەکە تێکچووە یان زۆر کورتە",
    "extra": "فایلێکی زیادە (ژمارەی ئایەتەکەی لە سورەتەکەدا نییە)",
    "in_error": "پرۆگرامی بڕین خۆی لە ERROR دایناوە",
    "words_mismatch": "درێژیی فایلەکە لەگەڵ words.json ناگونجێت (بڕینەکە دوای دروستکردنی words.json گۆڕاوە؟)",
    "words_lowconf": "کاتی وشەکان بە Whisper/نزیکەیی دانراون، نەک ڕێکخستنی ورد",
    "plan_decode": "لە کاتی بڕیندا گونجانی دەق نزم بوو", "plan_flags": "لە کاتی بڕیندا ئاگادارکردنەوەی هەبوو",
    "plan_match": "لە کاتی بڕیندا کەمتر لە ٧٠٪ی وشەکان یەک هاتبوون",
    "start_loud": "فایلەکە لە ناو دەنگێکی بەرزدا دەست پێدەکات (ڕەنگە نیوەی وشە بێت)",
    "end_loud": "فایلەکە لە ناو دەنگێکی بەرزدا تەواو دەبێت", "rate": "درێژیی ئایەتەکە نائاساییە بەراورد بە پیتەکانی",
    "long_lead": "بێدەنگیی درێژ لە سەرەتای فایلەکەدایە",
    "cov_low": "مۆدێل کەمتر لە نیوەی پیتەکانی دەقی ڕاستی بیست", "excess": "مۆدێل پیتی زۆری تر بیست کە لە دەقی ئایەتەکەدا نین",
    "lead_speech": "پێش یەکەم وشە دەنگی تر هەیە", "trail_speech": "دوای دوایین وشە دەنگی تر هەیە",
    "first_at_edge": "یەکەم پیت لە سەرەتای فایلەکەدا دەست پێدەکات (بڕاو؟)",
    "last_at_edge": "دوایین پیت لە کۆتایی فایلەکەدا تەواو دەبێت (بڕاو؟)",
    "leak_prev": "فایلەکە بە کۆتایی ئایەتی پێشوو دەست پێدەکات", "leak_next": "فایلەکە بە سەرەتای ئایەتی دواتر تەواو دەبێت",
    "lead_extra": "چەند پیتێکی زیادە پێش دەستپێکی دەقی ئایەتەکە بیستراوە (کۆتایی ئایەتی پێشوو؟)",
    "miss_start": "یەکەم پیتەکانی ئایەتەکە نەبیستراون (فایلەکە دواکەوتووە/یەکەم وشە بڕاوە؟)",
    "trail_extra": "چەند پیتێکی زیادە دوای کۆتایی دەقی ئایەتەکە بیستراوە (سەرەتای ئایەتی دواتر؟)",
    "miss_end": "دوایین پیتەکانی ئایەتەکە نەبیستراون (کۆتایی بڕاوە؟)",
}


class Verse:
    def __init__(self, n, v, path):
        self.n, self.v, self.path = n, v, path
        self.issues = []          # (code, extra-text)
        self.dur = None

    def add(self, code, extra=""):
        if code not in [c for c, _ in self.issues]:
            self.issues.append((code, extra))

    @property
    def score(self):
        return sum(SCORE[c] for c, _ in self.issues)


def ffprobe_duration(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out)
    except Exception:
        return None


def letters_of(text):
    return "".join(M.words_of(text))


# ================================================================= ئاستی ١ و ٢
def check_surah(person, sdir, folder, quran, args):
    n = int(folder[:3])
    suffix = ""
    m = re.search(r"_(\d+)$", folder)
    if m:
        suffix = m.group(0)
    texts = {v["id"]: v["text"] for v in quran[n - 1]["verses"]}
    nv = len(texts)
    pat = re.compile(rf"^{n:03d}_(\d{{3}}){re.escape(suffix)}(\.\w+)$")
    found = {}
    for f in sorted(os.listdir(sdir)):
        mm = pat.match(f)
        if mm and f.lower().endswith(M.MEDIA_EXT):
            found[int(mm.group(1))] = os.path.join(sdir, f)
    res = {}
    for v in range(1, nv + 1):
        vs = Verse(n, v, found.get(v))
        res[v] = vs
        if v not in found:
            vs.add("missing")
    for v in sorted(found):
        if v != 0 and v not in texts:
            vs = Verse(n, v, found[v]); vs.add("extra"); res[v] = vs

    # ERROR folder: کۆپیی ئەو ئایەتانەی پرۆگرام خۆی گومانی لێ بووە
    edir = os.path.join(sdir, "ERROR")
    if os.path.isdir(edir):
        for f in os.listdir(edir):
            mm = pat.match(f)
            if mm and int(mm.group(1)) in res:
                res[int(mm.group(1))].add("in_error")

    # plan.json (کاش)
    plan_path = os.path.join(args.cache_dir, person, folder, "plan.json")
    if os.path.exists(plan_path):
        try:
            plan = json.load(open(plan_path, encoding="utf-8"))
            for it in plan["verses"]:
                vs = res.get(it["verse"])
                if not vs:
                    continue
                if it.get("decode") is not None and it["decode"] < 0.6:
                    vs.add("plan_decode", f"{it['decode']:.2f}")
                if it.get("flags"):
                    vs.add("plan_flags", it["flags"][0][:70])
                if it.get("match", 1) < 0.7:
                    vs.add("plan_match", f"{it['match']:.0%}")
        except Exception:
            pass

    # words.json
    wp = None
    for cand in (os.path.join(sdir, folder), os.path.join(sdir, "WORDS")):
        if os.path.isdir(cand):
            js = [x for x in os.listdir(cand) if re.fullmatch(r"\d{3}_words.*\.json", x)]
            if js:
                wp = os.path.join(cand, js[0])
                break
    words = {}
    if wp:
        try:
            for it in json.load(open(wp, encoding="utf-8"))["verses"]:
                words[it["verse"]] = it
        except Exception:
            pass

    # دەنگ
    rates = {}
    for v, vs in res.items():
        if not vs.path or v not in texts:
            continue
        vs.dur = ffprobe_duration(vs.path)
        if not vs.dur or vs.dur < 0.2 or os.path.getsize(vs.path) < 500:
            vs.add("unreadable")
            continue
        wd = words.get(v)
        if wd:
            if abs(wd.get("duration", vs.dur) - vs.dur) > 0.15:
                vs.add("words_mismatch", f"{wd.get('duration'):.2f} بەرانبەر {vs.dur:.2f}")
            ws = wd.get("words", [])
            if ws and sum(1 for w in ws if w.get("timing") != "ctc") / len(ws) >= 0.3:
                vs.add("words_lowconf", f"{sum(1 for w in ws if w.get('timing') != 'ctc')}/{len(ws)}")
        rates[v] = len(letters_of(texts[v])) / vs.dur
        try:
            x = M.load_audio(vs.path)
            e = M.energy_track(x)
            if len(e) < 20:
                vs.add("unreadable")
                continue
            db = 20 * np.log10(e + 1e-9)
            L = np.percentile(db, 80)
            if db[2] - L > -9:
                vs.add("start_loud", f"{db[2] - L:+.0f} dB")
            if db[-3] - L > -9:
                vs.add("end_loud", f"{db[-3] - L:+.0f} dB")
            lead = np.argmax(db > L - 15) * 0.01
            if lead > args.max_lead:
                vs.add("long_lead", f"{lead:.1f} چرکە")
        except Exception:
            vs.add("unreadable")
    if rates:
        med = float(np.median(list(rates.values())))
        for v, r in rates.items():
            if r > med * 1.8 or r < med / 1.8:
                res[v].add("rate", f"{r:.1f} پیت/چرکە، ناوەند {med:.1f}")
    return res, texts, suffix


# ================================================================= ئاستی ٣ (مۆدێل)
def deep_metrics(lp, al, expected_words, dur):
    """لە emissionsی یەک فایل: گونجانی دەق، دەنگی زیادە، دەستپێک/کۆتایی پیتەکان (دەگەڕێنێتەوە dict)."""
    blank = al["blank"]
    exp = "".join(expected_words)
    dec = M.greedy_text(lp, al)
    sm = SequenceMatcher(None, dec, exp, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    out = {"dec": dec, "cov": matched / max(1, len(exp)), "prec": matched / max(1, len(dec)) if dec else 0.0}
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
    if blocks and len(exp) >= 8:                       # چەند پیتی زیادە/نەبیستراو لە سەرەتا و کۆتایی
        f, l = blocks[0], blocks[-1]
        out.update({"lead_extra": f.a, "miss_start": f.b,
                    "trail_extra": len(dec) - (l.a + l.size), "miss_end": len(exp) - (l.b + l.size)})
    toks = []
    for w in expected_words:
        toks += M.word_tokens(w, al["vocab"])
    res = M.ctc_align(lp, toks, blank) if len(toks) > 1 and len(lp) > len(toks) else None
    if res is not None:
        fs, fe, _ = res
        tf, tl = fs[0] * M.CTC_FRAME, (fe[-1] + 1) * M.CTC_FRAME
        vow = [al["vocab"][c] for c in "اوي" if c in al["vocab"]]
        out.update({"tf": float(tf), "tl": float(tl),
                    "lead_mass": M._mass(lp, blank, 0.0, max(0.0, tf - 0.12)),
                    "trail_mass": M._mass(lp, blank, tl + 0.15, dur, exclude=[int(toks[-1])] + vow)})
    return out


def apply_deep(res, texts, dm, args):
    """dm = {verse: metrics}. نیشانەکان دەخاتە سەر Verse و پشکنینی لکاندن (leak) دەکات."""
    for v, m in dm.items():
        vs = res[v]
        if m["cov"] < 0.55:
            vs.add("cov_low", f"{m['cov']:.2f}")
        if m["dec"] and m["prec"] < 0.55:
            vs.add("excess", f"{m['prec']:.2f}")
        for key, thr in (("lead_extra", 4), ("miss_start", 3), ("trail_extra", 6), ("miss_end", 5)):
            if m.get(key, 0) >= thr:                   # سنووری ئەم ژمارانە لەسەر بڕینی دروستی ڕاستەقینە دیاری کراون
                vs.add(key, str(m[key]))
        if "tf" in m:
            if m["tf"] <= 0.02:
                vs.add("first_at_edge")
            if vs.dur and m["tl"] >= vs.dur - 0.02:
                vs.add("last_at_edge")
            if m["lead_mass"] > args.leak_s:
                vs.add("lead_speech", f"{m['lead_mass']:.2f}s")
            if m["trail_mass"] > args.leak_s:
                vs.add("trail_speech", f"{m['trail_mass']:.2f}s")
    vs_sorted = sorted(v for v in dm if v in texts)
    for a, b in zip(vs_sorted, vs_sorted[1:]):
        if b != a + 1:
            continue
        la, lb = letters_of(texts[a]), letters_of(texts[b])
        K = 12
        head_b, tail_a = dm[b]["dec"][:K], dm[a]["dec"][-K:]
        if len(head_b) >= 5 and M._coverage(head_b, la[-K:]) >= 0.6 and \
                M._coverage(head_b, la[-K:]) > M._coverage(head_b, lb[:K]) + 0.15:
            res[b].add("leak_prev")
        if len(tail_a) >= 5 and M._coverage(tail_a, lb[:K]) >= 0.6 and \
                M._coverage(tail_a, lb[:K]) > M._coverage(tail_a, la[-K:]) + 0.15:
            res[a].add("leak_next")


def run_deep(person, folder, res, texts, args, al):
    cache_path = os.path.join(args.cache_dir, person, folder, "check_deep.json")
    cache = {}
    if os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, encoding="utf-8"))
        except Exception:
            cache = {}
    dm = {}
    for v, vs in res.items():
        if not vs.path or v not in texts or not vs.dur:
            continue
        key = os.path.basename(vs.path)
        sig = [os.path.getsize(vs.path), int(os.path.getmtime(vs.path))]
        if key in cache and cache[key].get("sig") == sig:
            dm[v] = cache[key]["m"]
            continue
        x = M.load_audio(vs.path)
        lp = M.emissions(al, x, 0.0)
        dm[v] = deep_metrics(lp, al, M.words_of(texts[v]), vs.dur)
        cache[key] = {"sig": sig, "m": dm[v]}
    json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
    apply_deep(res, texts, dm, args)


# ================================================================= ڕاپۆرت
def make_clip(src, out, start, length):
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", src, "-vn", "-ss", f"{max(0.0, start):.3f}",
                    "-t", f"{length:.3f}", out], check=True)


def ask_text(p):
    return input(p).strip()


def ask_int(p, d, lo, hi):
    while True:
        t = ask_text(p)
        if not t:
            return d
        if t.isdigit() and lo <= int(t) <= hi:
            return int(t)
        print(f"  please enter a number between {lo} and {hi} (or press Enter for {d})")


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="پشکنینی ئایەتە بڕدراوەکان")
    ap.add_argument("--person"); ap.add_argument("--start", type=int); ap.add_argument("--end", type=int)
    ap.add_argument("--yes", action="store_true", help="هیچ پرسیارێک مەکە")
    ap.add_argument("--deep", action="store_true", help="ئاستی ٣: مۆدێلی دەنگ لەسەر هەر فایلێک (هێواش)")
    ap.add_argument("--min-score", type=int, default=30, help="کەمترین نمرە بۆ ئەوەی لە ڕاپۆرتدا بێت")
    ap.add_argument("--clips", type=int, default=40, help="چەند ئایەتی گومانلێکراوترین کلیپیان بۆ دروست بکرێت (٠ = نا)")
    ap.add_argument("--max-lead", type=float, default=0.7)
    ap.add_argument("--leak-s", type=float, default=0.25)
    ap.add_argument("--out", default=os.path.join(base, "FILE_QURAN", "FILE_QURAN_AYAT_FINSH"))
    ap.add_argument("--cache-dir", default=os.path.join(base, "_cache"))
    ap.add_argument("--check-dir", default=os.path.join(base, "CHECK"))
    ap.add_argument("--aligner-model", default=M.DEFAULT_ALIGNER)
    args = ap.parse_args()

    qpath = os.path.join(base, "DATA_QURAN", "quran-no-tashkeel.json")
    if not os.path.exists(qpath):
        sys.exit("DATA_QURAN\\quran-no-tashkeel.json not found")
    quran = json.load(open(qpath, encoding="utf-8"))
    persons = [p for p in sorted(os.listdir(args.out)) if os.path.isdir(os.path.join(args.out, p))] if os.path.isdir(args.out) else []
    if not persons:
        sys.exit(f"no person folders in {args.out}")
    if args.person is None and not args.yes:
        print("Available persons:")
        for p in persons:
            k = len([d for d in os.listdir(os.path.join(args.out, p)) if re.match(r"\d{3} ", d)])
            print(f"  - {p}   ({k} surah folders)")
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
    if not args.deep and not args.yes:
        args.deep = ask_text("deep check with the AI model (slow)? y/n [n]: ").lower().startswith("y")

    pdir = os.path.join(args.out, person)
    folders = sorted(d for d in os.listdir(pdir) if re.match(r"\d{3} ", d) and os.path.isdir(os.path.join(pdir, d))
                     and start <= int(d[:3]) <= end)
    print(f"\nperson: {person} | surahs {start}-{end} | {len(folders)} surah folder(s) | deep: {'yes' if args.deep else 'no'}\n")
    al = None
    if args.deep:
        args.precise = "all"
        al = M.get_aligner(args)
        if al is None:
            print("! the AI model could not be loaded; continuing without the deep check")
    all_v, summary = [], []
    for folder in folders:
        sdir = os.path.join(pdir, folder)
        res, texts, suffix = check_surah(person, sdir, folder, quran, args)
        if al is not None:
            try:
                run_deep(person, folder, res, texts, args, al)
            except Exception as ex:
                print(f"! {folder}: deep check failed ({type(ex).__name__}: {ex})")
        flagged = [v for v in res.values() if v.score >= args.min_score]
        summary.append((folder, sum(1 for v in res.values() if v.path), len(texts), len(flagged)))
        all_v += list(res.values())
        print(f"[{folder[:3]}] {folder}: {sum(1 for v in res.values() if v.path)}/{len(texts)} files | suspicious: {len(flagged)}")

    sus = sorted((v for v in all_v if v.score >= args.min_score), key=lambda v: (-v.score, v.n, v.v))
    odir = os.path.join(args.check_dir, person)
    os.makedirs(odir, exist_ok=True)
    rp = os.path.join(odir, "CHECK_REPORT.txt")
    with open(rp, "w", encoding="utf-8") as f:
        f.write(f"CHECK REPORT - {person} - surahs {start}-{end} - deep: {'yes' if al else 'no'}\n")
        f.write(f"files checked: {sum(1 for v in all_v if v.path)} | suspicious (score >= {args.min_score}): {len(sus)}\n\n")
        f.write("ئایەتەکان بەپێی گومان ڕیز کراون (نمرەی زۆرتر = دەبێت پێشتر گوێی لێ بگریت)\n" + "=" * 70 + "\n")
        for v in sus:
            f.write(f"\n[{v.score:3d}]  {v.n:03d}_{v.v:03d}   {os.path.basename(v.path) if v.path else '(فایل نییە)'}\n")
            for c, extra in v.issues:
                f.write(f"        - {MSG[c]}" + (f"  ({extra})" if extra else "") + "\n")
            if v.path:
                f.write(f"        {v.path}\n")
        f.write("\n\n" + "=" * 70 + "\nPer surah: folder | files/expected | suspicious\n")
        for folder, got, exp, nf in summary:
            f.write(f"  {folder}: {got}/{exp} | {nf}\n")
    if args.clips and sus:
        cdir = os.path.join(odir, "clips")
        shutil.rmtree(cdir, ignore_errors=True)
        os.makedirs(cdir, exist_ok=True)
        k = 0
        for v in sus:
            if not v.path or not v.dur or k >= args.clips:
                continue
            tag = f"{v.n:03d}_{v.v:03d}"
            make_clip(v.path, os.path.join(cdir, f"{tag}_head.mp3"), 0.0, 2.5)
            make_clip(v.path, os.path.join(cdir, f"{tag}_tail.mp3"), v.dur - 2.5, 2.5)
            k += 1
    print(f"\nsuspicious verses: {len(sus)}  (score >= {args.min_score})")
    for v in sus[:15]:
        print(f"  [{v.score:3d}] {v.n:03d}_{v.v:03d}: " + " | ".join(MSG[c] for c, _ in v.issues)[:150])
    print(f"\nreport: {rp}")
    if args.clips and sus:
        print(f"listening clips (first/last 2.5 s of the top {min(args.clips, len(sus))}): {os.path.join(odir, 'clips')}")


if __name__ == "__main__":
    main()
