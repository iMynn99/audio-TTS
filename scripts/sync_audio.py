#!/usr/bin/env python3
"""
Incremental, resumable Neural TTS MP3 generator for audio-TTS.
Content-addresses normalized text using the first 16 hex chars of SHA-1.
Supports parallel workers for fast batch synthesis & MP3 encoding.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time


def normalize_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def hash_text_key(text: str) -> str:
    norm = normalize_text_key(text)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def load_corpus(path: str, default_lang: str = "en"):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    dedup = {}
    for item in raw:
        if isinstance(item, str):
            text = re.sub(r"\s+", " ", item).strip()
            lang = default_lang
        elif isinstance(item, dict):
            text = re.sub(r"\s+", " ", str(item.get("text", ""))).strip()
            lang = str(item.get("lang") or default_lang).strip().lower()
        else:
            continue
        if not text:
            continue
        h = hash_text_key(text)
        key = (lang, h)
        if key not in dedup:
            dedup[key] = {"lang": lang, "hash": h, "text": text}
    return list(dedup.values())


def rebuild_index(repo_root: str, langs=("en",)):
    lang_map = {}
    total = 0
    for lang in langs:
        lang_dir = os.path.join(repo_root, lang)
        if not os.path.isdir(lang_dir):
            continue
        hashes = sorted(
            fn[:-4]
            for fn in os.listdir(lang_dir)
            if fn.endswith(".mp3") and os.path.getsize(os.path.join(lang_dir, fn)) > 200
        )
        lang_map[lang] = hashes
        total += len(hashes)

    manifest = {
        "version": 1,
        "format": "mp3",
        "hashAlgo": "sha1-16",
        "total": total,
        "langs": lang_map,
    }
    index_path = os.path.join(repo_root, "index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, separators=(",", ":"))
    return manifest


def encode_wav_to_mp3(ffmpeg_bin: str, wav_path: str, mp3_path: str, bitrate: str = "32k"):
    tmp_mp3 = f"{mp3_path}.tmp"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        wav_path,
        "-ac",
        "1",
        "-ar",
        "22050",
        "-b:a",
        bitrate,
        "-f",
        "mp3",
        tmp_mp3,
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_mp3, mp3_path)


def run_piper_worker(
    worker_id: int,
    piper_bin: str,
    model_path: str,
    ffmpeg_bin: str,
    items,
    repo_root: str,
    bitrate: str,
    batch_size: int,
    omp_threads: int,
    progress_state: dict,
    lock: threading.Lock,
):
    if not items:
        return 0
    done = 0
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(max(1, omp_threads))
    with tempfile.TemporaryDirectory(prefix=f"piper_w{worker_id}_") as wav_dir:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            jsonl_lines = []
            wav_targets = []
            for idx, item in enumerate(chunk):
                lang_dir = os.path.join(repo_root, item["lang"])
                os.makedirs(lang_dir, exist_ok=True)
                wav_path = os.path.join(wav_dir, f"{start + idx}_{item['hash']}.wav")
                mp3_path = os.path.join(lang_dir, f"{item['hash']}.mp3")
                jsonl_lines.append(json.dumps({"text": item["text"], "output_file": wav_path}))
                wav_targets.append((wav_path, mp3_path))

            payload = "\n".join(jsonl_lines) + "\n"
            proc = subprocess.run(
                [piper_bin, "--model", model_path, "--json-input"],
                input=payload,
                text=True,
                capture_output=True,
                env=env,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Worker {worker_id} Piper failed: {proc.stderr}")

            for wav_path, mp3_path in wav_targets:
                if os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
                    encode_wav_to_mp3(ffmpeg_bin, wav_path, mp3_path, bitrate=bitrate)
                    os.remove(wav_path)
                    done += 1
                    with lock:
                        progress_state["done"] += 1

            with lock:
                total_done = progress_state["done"]
                total = progress_state["total"]
                elapsed = time.time() - progress_state["t0"]
                rate = total_done / elapsed if elapsed > 0 else 0
                eta = (total - total_done) / rate if rate > 0 else 0
                print(
                    f"[sync_audio] {total_done}/{total} ({rate:.2f}/s, ETA {eta:.0f}s)",
                    flush=True,
                )
    return done


def main():
    parser = argparse.ArgumentParser(description="Sync normalized corpus audio to audio-TTS MP3 store.")
    parser.add_argument("--input", required=True, help="JSON file of strings or {text, lang} objects.")
    parser.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--lang", default="en")
    parser.add_argument("--piper", default="/tmp/tts_gen/piper/piper")
    parser.add_argument("--model", default="/tmp/tts_gen/en_US-lessac-medium.onnx")
    parser.add_argument("--ffmpeg", default="/tmp/tts_gen/ffmpeg")
    parser.add_argument("--bitrate", default="32k")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for incremental batch runs")
    args = parser.parse_args()

    items = load_corpus(args.input, default_lang=args.lang)
    missing = []
    for item in items:
        mp3_path = os.path.join(args.repo, item["lang"], f"{item['hash']}.mp3")
        if not (os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 200):
            missing.append(item)

    if args.limit > 0:
        missing = missing[: args.limit]

    print(
        f"[sync_audio] Corpus unique: {len(items)}, Missing to generate: {len(missing)}, Workers: {args.workers}",
        flush=True,
    )
    if missing:
        workers = max(1, min(args.workers, len(missing)))
        shards = [missing[i::workers] for i in range(workers)]
        progress_state = {"done": 0, "total": len(missing), "t0": time.time()}
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    run_piper_worker,
                    wid,
                    args.piper,
                    args.model,
                    args.ffmpeg,
                    shard,
                    args.repo,
                    args.bitrate,
                    args.batch_size,
                    args.omp_threads,
                    progress_state,
                    lock,
                )
                for wid, shard in enumerate(shards)
            ]
            for fut in as_completed(futures):
                fut.result()

    manifest = rebuild_index(args.repo, langs=("en",))
    print(f"[sync_audio] Done! Total indexed MP3s: {manifest['total']}", flush=True)


if __name__ == "__main__":
    main()
