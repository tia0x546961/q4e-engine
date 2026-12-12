#!/usr/bin/env python3
"""
P2 Step 1: Sparse HTTP-Range fetcher for Qwen/Qwen4-35B-A3B native BF16 dense tensors.
Fetches ONLY the 890 language-model non-expert / non-PLE-table / non-embed / non-visual
BF16 tensors (~4.63 GB out of ~72 GB total repo!) using coalesced HTTP Range requests
with 8-thread parallel download + automatic resume/retry, and packs them into a single
valid safetensors file `/mnt/data/ai-models/qwen4-35b-a3b/bf16_dense_only.safetensors`.
"""

import argparse
import concurrent.futures
import json
import os
import struct
import sys
import time
import urllib.request
from collections import defaultdict

USER_AGENT = "Mozilla/5.0 (q4e-bf16-dense-fetcher/1.0)"


def http_get_bytes(url: str, start: int | None = None, end_inclusive: int | None = None, retries: int = 6) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if start is not None and end_inclusive is not None:
        headers["Range"] = f"bytes={start}-{end_inclusive}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if start is not None and end_inclusive is not None:
                    want = end_inclusive - start + 1
                    if len(data) != want:
                        raise IOError(f"Short Range read: got {len(data)}, expected {want}")
                return data
        except Exception as e:
            last_err = e
            wait_s = min(15.0, 1.2 * (2 ** attempt))
            print(f"[fetch-warn] attempt {attempt+1}/{retries} failed ({url} [{start}..{end_inclusive}]): {e}; retry in {wait_s:.1f}s",
                  file=sys.stderr, flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {url} [{start}..{end_inclusive}] after {retries} retries: {last_err}")


def is_target_dense_key(k: str) -> bool:
    if k.startswith("model.visual."):
        return False
    if ".mlp.experts." in k:
        return False
    if ".ple_embedding." in k:
        return False
    if "embed_tokens.weight" in k:
        return False
    if "mtp." in k:
        return False
    return k == "lm_head.weight" or k.startswith("model.language_model.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--base-url", default="https://huggingface.co")
    ap.add_argument("--out", default="/mnt/data/ai-models/qwen4-35b-a3b/bf16_dense_only.safetensors")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-chunk-mb", type=int, default=24)
    ap.add_argument("--coalesce-gap-kb", type=int, default=512)
    args = ap.parse_args()

    if os.path.exists(args.out) and os.path.getsize(args.out) > 4_500_000_000:
        with open(args.out, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        n_keys = len([k for k in hdr.keys() if k != "__metadata__"])
        max_end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
        if os.path.getsize(args.out) == 8 + hlen + max_end and n_keys >= 880:
            print(f"[fetch] Verified existing complete file: {args.out} ({n_keys} tensors, {os.path.getsize(args.out)/1e9:.3f} GB)")
            return

    t0 = time.time()
    idx_url = f"{args.base_url}/{args.repo}/resolve/main/model.safetensors.index.json"
    print(f"[fetch] Fetching index {idx_url} ...", flush=True)
    wm = json.loads(http_get_bytes(idx_url).decode("utf-8"))["weight_map"]

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, sh in wm.items():
        if is_target_dense_key(k):
            by_shard[sh].append(k)

    shards = sorted(by_shard.keys())
    print(f"[fetch] Matched {sum(len(v) for v in by_shard.values())} target dense tensors across {len(shards)} shards", flush=True)

    # 1. Fetch safetensors headers for those shards in parallel
    def fetch_shard_header(sh: str):
        surl = f"{args.base_url}/{args.repo}/resolve/main/{sh}"
        hlen = struct.unpack("<Q", http_get_bytes(surl, 0, 7))[0]
        hdr = json.loads(http_get_bytes(surl, 8, 8 + hlen - 1).decode("utf-8"))
        return sh, surl, 8 + hlen, hdr

    shard_meta = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(shards))) as ex:
        for sh, surl, data_base, hdr in ex.map(fetch_shard_header, shards):
            shard_meta[sh] = (surl, data_base, hdr)

    # 2. Build output safetensors header (64-byte aligned offsets) & coalesced download jobs
    out_hdr = {"__metadata__": {"source_repo": args.repo, "subset": "language_model_bf16_dense_only"}}
    cur_out_off = 0
    # Each tensor item: (key, shard, src_abs_start, length, dst_rel_off)
    items = []
    for sh in shards:
        surl, data_base, hdr = shard_meta[sh]
        # Sort by source offset inside shard so adjacent tensors coalesce into large sequential Range reads!
        sh_keys = sorted(by_shard[sh], key=lambda k: hdr[k]["data_offsets"][0])
        for k in sh_keys:
            info = hdr[k]
            b0, b1 = info["data_offsets"]
            nbytes = b1 - b0
            if (cur_out_off & 63) != 0:
                cur_out_off = (cur_out_off + 63) & ~63
            out_hdr[k] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [cur_out_off, cur_out_off + nbytes],
            }
            items.append((k, sh, data_base + b0, nbytes, cur_out_off))
            cur_out_off += nbytes

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with spaces so (8 + len(hdr_bytes)) is 64-byte aligned!
    pad = (64 - ((8 + len(hdr_bytes)) & 63)) & 63
    hdr_bytes += b" " * pad
    out_data_base = 8 + len(hdr_bytes)
    total_file_bytes = out_data_base + cur_out_off

    # Coalesce ranges within each shard (up to max_chunk_mb, bridging gaps <= coalesce_gap_kb)
    max_chunk = args.max_chunk_mb * 1024 * 1024
    max_gap = args.coalesce_gap_kb * 1024
    # Job: (surl, range_start, range_end_incl, [(slice_off_in_buf, length, dst_abs_file_off), ...])
    jobs = []
    by_sh_items = defaultdict(list)
    for it in items:
        by_sh_items[it[1]].append(it)

    total_payload_bytes = 0
    total_wire_bytes = 0
    for sh in shards:
        surl = shard_meta[sh][0]
        lst = by_sh_items[sh]
        i = 0
        while i < len(lst):
            _, _, s0, ln0, d0 = lst[i]
            r_start = s0
            r_end = s0 + ln0
            slices = [(0, ln0, out_data_base + d0)]
            total_payload_bytes += ln0
            j = i + 1
            while j < len(lst):
                _, _, sj, lnj, dj = lst[j]
                gap = sj - r_end
                new_len = (sj + lnj) - r_start
                if gap <= max_gap and new_len <= max_chunk:
                    slices.append((sj - r_start, lnj, out_data_base + dj))
                    r_end = sj + lnj
                    total_payload_bytes += lnj
                    j += 1
                else:
                    break
            # Split single huge tensor (> max_chunk, e.g. 1 GB lm_head.weight) into parallel max_chunk Range slices!
            if len(slices) == 1 and slices[0][1] > max_chunk:
                _, big_len, big_dst = slices[0]
                off = 0
                while off < big_len:
                    step = min(max_chunk, big_len - off)
                    jobs.append((surl, r_start + off, r_start + off + step - 1, [(0, step, big_dst + off)]))
                    total_wire_bytes += step
                    off += step
            else:
                jobs.append((surl, r_start, r_end - 1, slices))
                total_wire_bytes += (r_end - r_start)
            i = j

    print(f"[fetch] Planned {len(jobs)} coalesced Range requests | payload={total_payload_bytes/1e9:.3f} GB, wire={total_wire_bytes/1e9:.3f} GB -> {args.out}",
          flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp_out = args.out + ".part"
    fd = os.open(tmp_out, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, total_file_bytes)
        os.pwrite(fd, struct.pack("<Q", len(hdr_bytes)) + hdr_bytes, 0)

        done_bytes = 0
        done_jobs = 0

        def run_job(job):
            surl, rs, re_incl, slices = job
            buf = http_get_bytes(surl, rs, re_incl)
            written = 0
            for boff, blen, fdst in slices:
                mv = memoryview(buf)[boff:boff + blen]
                w = os.pwrite(fd, mv, fdst)
                if w != blen:
                    raise IOError(f"Short pwrite: {w} != {blen}")
                written += blen
            return written

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_job, jb) for jb in jobs]
            last_log = time.time()
            for fut in concurrent.futures.as_completed(futs):
                done_bytes += fut.result()
                done_jobs += 1
                now = time.time()
                if now - last_log >= 3.0 or done_jobs == len(jobs):
                    dt = max(1e-3, now - t0)
                    mbps = (done_bytes / 1e6) / dt
                    pct = 100.0 * done_bytes / max(1, total_payload_bytes)
                    print(f"[fetch] {done_jobs:3d}/{len(jobs)} ranges | {done_bytes/1e9:.3f}/{total_payload_bytes/1e9:.3f} GB ({pct:5.1f}%) | {mbps:6.1f} MB/s",
                          flush=True)
                    last_log = now

        os.fsync(fd)
    finally:
        os.close(fd)

    os.replace(tmp_out, args.out)
    dt = time.time() - t0
    print(f"[fetch] SUCCESS: wrote {args.out} ({total_file_bytes/1e9:.3f} GB, {len(items)} tensors) in {dt:.1f}s ({total_payload_bytes/1e6/dt:.1f} MB/s)",
          flush=True)


if __name__ == "__main__":
    main()
