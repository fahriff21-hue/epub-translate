#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Translate EPUB → DOCX + open in Word.

Usage:
    python3 epub_translate.py <epub_path> [output_docx] [--limit N]

Requires:
    pip install onnxruntime sentencepiece python-docx

Model:
    models/nllb-200-600M-onnx-ort (relative to this script)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os
import re
import zipfile
import time
import struct
import html as htmlmod
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).parent.resolve()
MODEL_DIR  = SCRIPT_DIR / "models" / "nllb-200-600M-onnx-ort"
DEFAULT_LIMIT = 80   # increase with --limit N

# ── locate epub ──────────────────────────────────────────────────────────────
def find_epub(path):
    p = Path(path).resolve()
    if p.exists(): return p
    for c in [SCRIPT_DIR / path, SCRIPT_DIR / "DokumenSampel" / path]:
        if c.exists(): return c
    raise FileNotFoundError(f"EPUB tidak ditemukan: {path}")

# ── ONNX NLLB translator ──────────────────────────────────────────────────────
class NllbOnnx:
    """NLLB-200 ONNX translator mirroring the C# NllbTranslator recipe:
    - source: [src_lang] + (sp_id+1) + [eos]
    - decoder seed: [2 (decoder_start), tgt_lang]
    - step 0 uses decoder_model.onnx, step 1+ uses decoder_with_past_model.onnx
    - greedy argmax with no-repeat-3gram and min-length 4
    """

    def __init__(self, model_dir, src_lang="jpn_Jpan", tgt_lang="ind_Latn"):
        import onnxruntime as ort
        import sentencepiece as spm
        import json as _json
        self.src_lang = src_lang; self.tgt_lang = tgt_lang

        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(model_dir / "sentencepiece.bpe.model"))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(model_dir / "encoder_model.onnx"), opts,
            providers=["CPUExecutionProvider"])
        self.dec0 = ort.InferenceSession(str(model_dir / "decoder_model.onnx"), opts,
            providers=["CPUExecutionProvider"])
        self.dec_past = ort.InferenceSession(
            str(model_dir / "decoder_with_past_model.onnx"), opts,
            providers=["CPUExecutionProvider"])

        cfg = _json.loads((model_dir / "generation_config.json").read_text())
        self.eos = int(cfg.get("eos_token_id", 2))
        self.pad = int(cfg.get("pad_token_id", 1))
        self.decoder_start = int(cfg.get("decoder_start_token_id", 2))
        self.min_len = 4
        self.no_repeat = 3
        self.num_heads = 16
        self.head_dim = 64
        self.past_in_names = [i.name for i in self.dec_past.get_inputs()
                              if i.name.startswith("past_key_values.")]

        self.lang_tokens = {}
        tj = _json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        for a in tj.get("added_tokens", []):
            c = a.get("content", "")
            if "_" in c:
                self.lang_tokens[c] = a.get("id")
        if src_lang not in self.lang_tokens:
            raise KeyError(f"language token {src_lang} not found")
        if tgt_lang not in self.lang_tokens:
            raise KeyError(f"language token {tgt_lang} not found")

    # -- tokenization --------------------------------------------------------
    def _src_ids(self, text):
        ids = [self.lang_tokens[self.src_lang]]
        ids += [i + 1 for i in self.sp.EncodeAsIds(text)]
        ids.append(self.eos)
        return ids

    def _decode_tokens(self, ids):
        ids = [i for i in ids if i not in (self.eos, self.pad)]
        return self.sp.DecodeIds([i - 1 for i in ids]).strip()

    # -- greedy decode -------------------------------------------------------
    @staticmethod
    def _banned(seq, n):
        banned = set()
        if n <= 0 or len(seq) < n - 1: return banned
        start = len(seq) - (n - 1)
        for i in range(0, len(seq) - n + 1):
            if all(seq[i + k] == seq[start + k] for k in range(n - 1)):
                banned.add(seq[i + n - 1])
        return banned

    def _argmax(self, logits_row, seq, allow_eos):
        import numpy as np
        row = logits_row.copy()
        if not allow_eos:
            row[self.eos] = -np.inf
        banned = self._banned(seq, self.no_repeat)
        for b in banned:
            if 0 <= b < row.shape[0]:
                row[b] = -np.inf
        return int(np.argmax(row))

    def translate_one(self, text, max_len=256):
        if not text.strip():
            return ""
        import numpy as np
        src_ids = self._src_ids(text)
        src_len = len(src_ids)
        enc_ids = np.array([src_ids], dtype=np.int64)
        enc_mask = np.ones((1, src_len), dtype=np.int64)
        enc_out = self.enc.run(None, {"input_ids": enc_ids, "attention_mask": enc_mask})[0]

        lang_id = self.lang_tokens[self.tgt_lang]
        seed = np.array([[self.decoder_start, lang_id]], dtype=np.int64)

        # step 0
        outs = self.dec0.run(None, {
            "input_ids": seed,
            "encoder_hidden_states": enc_out,
            "encoder_attention_mask": enc_mask})
        logits = outs[0]
        out_names = [o.name for o in self.dec0.get_outputs()]
        past = {}
        for name, val in zip(out_names, outs):
            if name.startswith("present."):
                past["past_key_values." + name[len("present."):]] = val

        generated = []
        next_tok = self._argmax(logits[0, -1, :], generated,
                                allow_eos=len(generated) + 1 >= self.min_len)
        if next_tok == self.eos:
            return ""
        generated.append(next_tok)

        # step 1+
        for _ in range(1, max_len):
            feed = {
                "input_ids": np.array([[next_tok]], dtype=np.int64),
                "encoder_attention_mask": enc_mask,
            }
            for name in self.past_in_names:
                feed[name] = past[name]
            outs = self.dec_past.run(None, feed)
            logits = outs[0]
            out_names = [o.name for o in self.dec_past.get_outputs()]
            for name, val in zip(out_names, outs):
                if name.startswith("present."):
                    past["past_key_values." + name[len("present."):]] = val
            next_tok = self._argmax(logits[0, -1, :], generated,
                                    allow_eos=len(generated) + 1 >= self.min_len)
            if next_tok == self.eos:
                break
            generated.append(next_tok)

        return self._decode_tokens(generated)

    def translate_batch(self, texts, max_len=256):
        return [self.translate_one(t, max_len) for t in texts]

# ── EPUB parser ──────────────────────────────────────────────────────────────
# ── EPUB parser ──────────────────────────────────────────────────────────────
class EpubParser:
    def __init__(self, path):
        self.path = path; self.z = zipfile.ZipFile(path)
        rootfile = re.search(r'full-path="([^"]+)"',
            self.z.read("META-INF/container.xml").decode()).group(1)
        self.opf_dir = str(Path(rootfile).parent) + ("/" if str(Path(rootfile).parent) != "." else "")
        root = self.z.read(rootfile).decode()
        self.manifest = dict(re.findall(
            r'<item\s[^>]*id="([^"]+)"[^>]*href="([^"]+)"', root))
        self.spine = re.findall(r'<itemref\s[^>]*idref="([^"]+)"', root)

    def _resolve(self, href):
        return self.z.read(self.opf_dir + href.lstrip("/"))

    def extract_blocks(self, limit=None):
        blocks = []; count = 0
        for item_id in self.spine:
            if limit and count >= limit: break
            href = self.manifest.get(item_id)
            if not href or not re.search(r'\.xhtml?$', href, re.I): continue
            try: html_src = self._resolve(href).decode("utf-8", errors="ignore")
            except Exception: continue
            body_m = re.search(r'<body[^>]*>(.*?)</body>', html_src, re.S)
            if not body_m: continue
            body = re.sub(r'<script[^>]*>.*?</script>', '', body_m.group(1), flags=re.S)
            body = re.sub(r'<style[^>]*>.*?</style>', '', body, flags=re.S)
            body = re.sub(r'<ruby>.*?</ruby>', '', body, flags=re.S)
            for _, ht in re.findall(r'<h([1-4])[^>]*>(.*?)</h\1>', body, re.S):
                t = re.sub(r'<[^>]+>', '', ht).strip()
                if t:
                    blocks.append(("HEADING:" + t, None)); count += 1
                    if limit and count >= limit: break
            for para in re.findall(r'<p[^>]*>(.*?)</p>', body, re.S):
                t = re.sub(r'<[^>]+>', '', para).strip()
                if len(t) > 5:
                    blocks.append((t, None)); count += 1
                    if limit and count >= limit: break
        return blocks

# ── DOCX generator ───────────────────────────────────────────────────────────
def make_docx(text_blocks, title, author, output_path):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0); section.page_height = Cm(29.7)
    section.left_margin = Cm(1.8); section.right_margin = Cm(1.8)
    section.top_margin = Cm(2.0); section.bottom_margin = Cm(2.0)

    def add_heading(text):
        h = doc.add_paragraph(); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = h.add_run(text); r.font.name = "Cambria Math"
        r.font.size = Pt(25); r.font.bold = True

    def add_para(text, center=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(text); r.font.name = "Cambria Math"; r.font.size = Pt(16)
        return p

    # Title
    add_para(f"📖 {title}", center=True)
    add_para(f"Terjemahan otomatis — NLLB-200 (jpn\u2192ind)\n{author}", center=True)
    doc.add_page_break()

    # Content: group by 3 paragraphs
    batch = []
    for orig, trans in text_blocks:
        if orig.startswith("HEADING:"):
            if batch:
                for b in batch: add_para(b)
                batch = []
            add_heading(orig[8:].strip())
        else:
            batch.append(trans if trans else orig)
            if len(batch) >= 3:
                for b in batch: add_para(b)
                batch = []
    for b in batch: add_para(b)

    doc.save(str(output_path))
    print(f"✅ DOCX disimpan: {output_path}")

def open_in_word(path):
    if not path.exists(): return
    try:
        import win32com.client
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = True
        word.Documents.Open(str(path.resolve()))
        print(f"✅ Dibuka di Microsoft Word")
    except Exception as e:
        print(f"✅ DOCX sudah jadi: {path}")
        print(f"   (buka manual dengan Word — {e})")

# ── main ─────────────────────────────────────────────────────────────────────
def main():
    args = list(sys.argv[1:])
    if "--limit" in args:
        i = args.index("--limit")
        limit = int(args[i+1]); args = args[:i]+args[i+2:]
    else: limit = DEFAULT_LIMIT

    if not args:
        print("Usage: python3 epub_translate.py <epub_path> [output_docx] [--limit N]")
        sys.exit(1)

    epub_path = find_epub(args[0])
    out_path = Path(args[1]) if len(args) >= 2 else \
               epub_path.parent / (epub_path.stem + " -terjemahan.docx")

    print(f"\n📚 {epub_path.name}  (limit={limit} blok)")
    print("="*60)

    print("\n🔍 Parse EPUB...")
    epub = EpubParser(epub_path)
    blocks = epub.extract_blocks(limit=limit)
    print(f"   {len(blocks)} blok ditemukan")

    if not MODEL_DIR.exists():
        print(f"\n⚠️ Model tidak ditemukan: {MODEL_DIR}")
        print("   Buat DOCX tanpa terjemahan...")
        make_docx([(b, None) for b,_ in blocks], epub_path.stem, "tanpa terjemahan", out_path)
        open_in_word(out_path); return

    print(f"\n🦾 Load NLLB ONNX ({MODEL_DIR.name})...")
    t0 = time.time()
    tlator = NllbOnnx(MODEL_DIR)
    print(f"   ready ({time.time()-t0:.1f}s)")

    print(f"\n🌐 Terjemahkan {len(blocks)} blok (jpn\u2192ind)...")
    print("   Rata-rata ~3-5 detik/blok (CPU). Tekan Ctrl+C untuk berhenti early.\n")

    trans_blocks = []
    for i, (orig, _) in enumerate(blocks):
        if orig.startswith("HEADING:"):
            trans_blocks.append((orig, orig[8:].strip()))
        else:
            # split into sentences for better quality
            parts = re.split(r'(?<=[。！？.!?])\s*', orig)
            parts = [p.strip() for p in parts if p.strip()]
            trans = " ".join(tlator.translate_one(p) for p in parts) if parts else ""
            trans_blocks.append((orig, trans))
        if (i+1) % 10 == 0 or (i+1) == len(blocks):
            el = time.time()-t0; rate = (i+1)/el if el else 0
            eta = (len(blocks)-i-1)/rate/60 if rate else 0
            print(f"   {i+1}/{len(blocks)}  {el:.0f}s  ~{rate:.1f} blk/s  ETA {eta:.0f}m")

    print(f"\n📄 Generate DOCX...")
    make_docx(trans_blocks, epub_path.stem, "NLLB-200 jpn\u2192ind", out_path)
    open_in_word(out_path)

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("\n⏹ stopped"); sys.exit(1)
    except Exception as e: print(f"❌ Error: {e}"); sys.exit(1)
