"""Step 3a (automatic labels): Genius lyrics + long-form forced alignment -> data/labels/<song_id>.txt

Replaces hand labeling in Audacity. For each song:

  1. lyrics  fetch the Genius page in songs.csv (lyrics_url) into data/lyrics/<song_id>.txt,
             keeping only sections sung by Carti (sections credited only to a feature are
             dropped; sections with no artist credit are kept). If a song has no URL, or
             Genius blocks the request, paste the lyrics into data/lyrics/<song_id>.txt by
             hand (one sung line per line; [Section: Artist] headers are understood).
  2. align   run a wav2vec2 CTC character model (facebook/wav2vec2-large-960h-lv60-self,
             NOT Whisper, so the evaluation is not biased toward Whisper) over the whole
             Demucs vocal stem and force-align the full lyric to it (CTC Viterbi). Each line
             gets a start, end, and confidence (mean posterior of its aligned characters).
             Low-confidence or implausibly fast lines are dropped (lyric not actually sung
             there, a feature's verse, a repeat Genius did not write out, ...), and the kept
             neighbouring lines are merged into 3-15 s spans.
  3. writes  data/labels/<song_id>.txt in the Audacity label format, so
             `python -m carti_asr.data.segment` works unchanged. Per-line diagnostics go to
             data/lyrics/<song_id>.lines.csv (git-ignored).

    python -m carti_asr.data.autolabel lyrics
    python -m carti_asr.data.autolabel align            # add --overwrite to replace existing labels

Caveat for the talk/writeup: references are Genius text aligned automatically, not hand
checked. Genius is not always exactly what is sung, and ad-libs in parentheses are dropped.
Listen to a few clips per style and report how many references were wrong.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from carti_asr.config import add_common_args, load_config
from carti_asr.data.download import read_songs

# --------------------------------------------------------------------------- lyrics

_SECTION = re.compile(r"^\s*\[([^\]]*)\]\s*$")


def carti_lines(raw: str) -> list[str]:
    """Lyric lines from Carti's sections only.

    "[Verse 2: Lil Uzi Vert]" -> dropped; "[Chorus: Playboi Carti & Kid Cudi]" -> kept;
    "[Chorus]" (no credit) -> kept, since the page is Carti's song.
    """
    keep, out = True, []
    for line in raw.splitlines():
        m = _SECTION.match(line)
        if m:
            header = m.group(1)
            keep = ":" not in header or "carti" in header.split(":", 1)[1].lower()
            continue
        if keep and line.strip():
            out.append(line.strip())
    return out


def fetch_genius(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup
    html = requests.get(url, timeout=30, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}).text
    soup = BeautifulSoup(html, "html.parser")
    blocks = soup.select('div[data-lyrics-container="true"]')
    if not blocks:
        raise RuntimeError("no lyrics found on page (blocked, or page layout changed)")
    text = []
    for b in blocks:
        for junk in b.select('[data-exclude-from-selection="true"]'):
            junk.decompose()                      # "N Contributors ... Lyrics" header, ads
        for br in b.find_all("br"):
            br.replace_with("\n")
        text.append(b.get_text())
    return "\n".join(text)


def lyrics_cmd(cfg, args):
    out_dir = Path(cfg["paths"].get("lyrics_dir", "data/lyrics")); out_dir.mkdir(parents=True, exist_ok=True)
    for r in read_songs(cfg["paths"]["songs_csv"]).itertuples():
        dest = out_dir / f"{r.song_id}.txt"
        if dest.exists() and not args.overwrite:
            print(f"[have] {r.song_id} {r.title}")
            continue
        url = getattr(r, "lyrics_url", None)
        if not isinstance(url, str) or not url.startswith("http"):
            print(f"[MISS] {r.song_id} {r.title}: no lyrics_url -> paste lyrics into {dest}")
            continue
        try:
            dest.write_text(fetch_genius(url), encoding="utf-8")
            n = len(carti_lines(dest.read_text(encoding="utf-8")))
            print(f"[got ] {r.song_id} {r.title}: {n} Carti lines")
        except Exception as e:                    # keep going; report at the end
            print(f"[FAIL] {r.song_id} {r.title}: {e} -> paste lyrics into {dest}")
        time.sleep(1.0)


# Used when configs/default.yaml has no `autolabel:` section (values there override these).
DEFAULTS = dict(model="facebook/wav2vec2-large-960h-lv60-self", min_line_score=0.2, max_chars_per_s=25,
                max_gap_s=1.5, min_span_s=2.0, target_span_s=10.0, max_span_s=15.0, pad_s=0.15)

# --------------------------------------------------------------------------- alignment text

_NUMBERS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten", "100": "hundred"}


def clean_line(line: str) -> str:
    """Reference text for a line: ad-libs in parentheses dropped (Genius ad-libs are often
    other voices or not in the stem), everything else as written."""
    line = re.sub(r"\([^)]*\)", " ", line)
    return " ".join(line.replace("’", "'").split())


def align_words(line: str) -> list[str]:
    """Upper-case A-Z/' words for the CTC character vocabulary."""
    words = []
    for w in re.sub(r"[^a-z0-9' ]", " ", line.lower().replace("-", " ")).split():
        w = _NUMBERS.get(w, w)
        w = re.sub(r"[^a-z']", "", w).strip("'")
        if w:
            words.append(w.upper())
    return words


# --------------------------------------------------------------------------- CTC forced alignment

def ctc_viterbi(logp: np.ndarray, tokens: list[int], blank: int) -> np.ndarray:
    """Best CTC path for `tokens` through log-probs `logp` (T x V).

    Returns, for every frame, the index of the token it is assigned to, or -1 for blank.
    Standard CTC topology: blanks between tokens, repeats need a blank in between.
    """
    T, L = logp.shape[0], len(tokens)
    ext = np.full(2 * L + 1, blank); ext[1::2] = tokens
    S = len(ext)
    if T < L:
        raise ValueError("audio too short for this many characters")
    skip_ok = np.zeros(S, bool)
    skip_ok[3::2] = ext[3::2] != ext[1:-2:2]       # may jump over a blank between different tokens
    em = logp[:, ext]                               # T x S emission scores
    neg = -np.inf
    alpha = np.full(S, neg); alpha[0] = em[0, 0]; alpha[1] = em[0, 1]
    bp = np.zeros((T, S), np.int8)
    for t in range(1, T):
        stay = alpha
        step = np.concatenate(([neg], alpha[:-1]))
        skip = np.concatenate(([neg, neg], alpha[:-2])); skip[~skip_ok] = neg
        cand = np.stack([stay, step, skip])
        bp[t] = cand.argmax(0)
        alpha = cand.max(0) + em[t]
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    return np.where(path % 2 == 1, path // 2, -1)


def frame_logprobs(y: np.ndarray, sr: int, model, processor, chunk_s: float = 30.0) -> np.ndarray:
    import torch
    out = []
    n = int(chunk_s * sr)
    with torch.no_grad():
        for i in range(0, len(y), n):
            piece = y[i:i + n]
            if len(piece) < sr // 10:
                break
            iv = processor(piece, sampling_rate=sr, return_tensors="pt").input_values.to(model.device)
            out.append(torch.log_softmax(model(iv).logits[0].float(), -1).cpu().numpy())
    return np.concatenate(out)


def align_song(y, sr, lines, model, processor) -> pd.DataFrame:
    vocab = processor.tokenizer.get_vocab()
    blank, sep = processor.tokenizer.pad_token_id, vocab["|"]
    tokens, owner = [], []                          # owner[i] = line index of token i
    for li, line in enumerate(lines):
        for w in align_words(line):
            ids = [vocab[c] for c in w if c in vocab]
            if tokens:
                tokens.append(sep); owner.append(li)
            tokens += ids; owner += [li] * len(ids)
    owner, tok_arr = np.array(owner), np.array(tokens)
    logp = frame_logprobs(y, sr, model, processor)
    sec_per_frame = len(y) / sr / logp.shape[0]
    tok_of_frame = ctc_viterbi(logp, tokens, blank)
    rows = []
    for li, line in enumerate(lines):
        tok = np.clip(tok_of_frame, 0, None)
        frames = np.flatnonzero((tok_of_frame >= 0) & (owner[tok] == li) & (tok_arr[tok] != sep))
        n_chars = int(((owner == li) & (tok_arr != sep)).sum())
        if not len(frames) or not n_chars:
            continue
        probs = np.exp(logp[frames, tok_arr[tok_of_frame[frames]]])
        start, end = frames[0] * sec_per_frame, (frames[-1] + 1) * sec_per_frame
        rows.append(dict(line_idx=li, text=line, start=round(start, 3), end=round(end, 3),
                         score=round(float(probs.mean()), 3),
                         chars_per_s=round(n_chars / max(end - start, 1e-3), 1)))
    return pd.DataFrame(rows)


def group_spans(lines: pd.DataFrame, a: dict) -> list[tuple[float, float, str]]:
    """Merge consecutive kept lines into spans of about min..max seconds."""
    spans, cur = [], None
    for r in lines.itertuples():
        if not r.keep:
            if cur: spans.append(cur); cur = None
            continue
        if cur and (r.start - cur[1] <= a["max_gap_s"]) and (r.end - cur[0] <= a["max_span_s"]) \
                and (cur[1] - cur[0] < a["min_span_s"] or r.end - cur[0] <= a["target_span_s"]):
            cur = (cur[0], r.end, cur[2] + " " + r.text)
        else:
            if cur: spans.append(cur)
            cur = (r.start, r.end, r.text)
    if cur: spans.append(cur)
    pad = a["pad_s"]
    return [(max(0.0, s - pad), e + pad, t) for s, e, t in spans if a["min_span_s"] <= e - s <= 30]


def align_cmd(cfg, args):
    import librosa
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    a, p = {**DEFAULTS, **cfg.get("autolabel", {})}, cfg["paths"]
    sr = cfg["audio"]["sample_rate"]
    lyr_dir, lab_dir = Path(p.get("lyrics_dir", "data/lyrics")), Path(p["labels_dir"])
    lab_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(a["model"])
    model = AutoModelForCTC.from_pretrained(a["model"]).to(device).eval()
    summary = []
    for r in read_songs(p["songs_csv"]).itertuples():
        dest, lyr = lab_dir / f"{r.song_id}.txt", lyr_dir / f"{r.song_id}.txt"
        stem = Path(p["stems_dir"]) / f"{r.song_id}.wav"
        if dest.exists() and not args.overwrite:
            print(f"[have] {r.song_id}: {dest} exists (use --overwrite)"); continue
        if not lyr.exists() or not stem.exists():
            print(f"[skip] {r.song_id}: missing {'lyrics' if not lyr.exists() else 'stem'}"); continue
        lines = [l for l in (clean_line(x) for x in carti_lines(lyr.read_text(encoding="utf-8")))
                 if align_words(l)]
        y, _ = librosa.load(stem, sr=sr, mono=True)
        t0 = time.time()
        df = align_song(y, sr, lines, model, processor)
        df["keep"] = (df.score >= a["min_line_score"]) & (df.chars_per_s <= a["max_chars_per_s"]) \
                     & (df.end - df.start >= 0.4)
        df.to_csv(lyr_dir / f"{r.song_id}.lines.csv", index=False)
        spans = group_spans(df, a)
        dest.write_text("".join(f"{s:.3f}\t{e:.3f}\t{t}\n" for s, e, t in spans), encoding="utf-8")
        mins = sum(e - s for s, e, _ in spans) / 60
        print(f"[ ok ] {r.song_id} {r.style:6s} kept {int(df.keep.sum())}/{len(df)} lines -> "
              f"{len(spans)} spans, {mins:.1f} min  ({time.time() - t0:.0f}s)")
        summary.append(dict(song_id=r.song_id, style=r.style, lines=len(df), kept=int(df.keep.sum()),
                            spans=len(spans), minutes=round(mins, 2)))
    if summary:
        s = pd.DataFrame(summary)
        print("\nMinutes of labeled audio per style:\n", s.groupby("style")[["spans", "minutes"]].sum())


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("command", choices=["lyrics", "align"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    {"lyrics": lyrics_cmd, "align": align_cmd}[args.command](cfg, args)


if __name__ == "__main__":
    main()
