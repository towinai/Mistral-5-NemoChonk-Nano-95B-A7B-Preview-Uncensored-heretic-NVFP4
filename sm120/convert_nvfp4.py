#!/usr/bin/env python3
"""Repack Mistral's NemoChonk-Nano MXFP4 routed experts as NVFP4 (same layout as sojufx's repack, which the
SM12x loader patch expects); every other tensor is copied byte for byte.

MXFP4 block (32 values): E2M1 codes with a power-of-two scale 2^(e-127), e = E8M0 byte.
NVFP4 block (16 values): E2M1 codes with an E4M3 scale, times one FP32 per-matrix scale (weight_scale_2).
Per matrix: weight_scale_2 = 2^(emax-127) / 256, emax = largest E8M0 byte in the matrix. A source block with
exponent e becomes two adjacent NVFP4 blocks with E4M3 scale 2^(e-emax+8); exact while e >= emax-17.
Packed bytes are unchanged (low nibble = earlier element, same as the source).
  usage: convert_nvfp4.py SRC_DIR OUT_DIR [shard_index ...]      (writes verification-<shard>.json per shard)
"""
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
EXP = re.compile(r"^(mtp_)?layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.weight$")


def dequant_mxfp4(w, s):
    lo, hi = w & 0xF, w >> 4
    v = E2M1[torch.stack([lo, hi], -1).flatten(-2).long()]
    sc = torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=-1)
    return v * sc


def dequant_nvfp4(w, s, s2):
    lo, hi = w & 0xF, w >> 4
    v = E2M1[torch.stack([lo, hi], -1).flatten(-2).long()]
    return v * s.float().repeat_interleave(16, dim=-1) * s2.float()


def convert(w, s):
    assert w.dtype == torch.uint8 and s.dtype == torch.uint8 and w.shape[1] * 2 == s.shape[1] * 32, (w.shape, s.shape)
    assert int(s.max()) < 255, "E8M0 NaN scale"
    emax = int(s.max())
    s2 = torch.tensor([2.0 ** (emax - 127) / 256.0], dtype=torch.float32)
    sc = torch.exp2(s.float() - 127.0) / s2                      # exact power of two
    sc4 = sc.repeat_interleave(2, dim=-1).to(torch.float8_e4m3fn)  # underflows to 0 below 2^-10
    return w.contiguous(), sc4.contiguous(), s2


def main():
    src, out = sys.argv[1], sys.argv[2]
    finalize = "finalize" in sys.argv[3:]
    only = {int(x) for x in sys.argv[3:] if x.isdigit()}
    os.makedirs(out, exist_ok=True)
    wm = json.load(open(f"{src}/consolidated.safetensors.index.json"))["weight_map"]
    files = sorted(set(wm.values()))
    t0 = time.time()
    for i, f in enumerate(files, 1):
        if finalize or (only and i not in only):
            continue
        tens, stat = {}, dict(matrices=0, exact_matrices=0, blocks=0, exact_blocks=0, max_rel_l2=0.0, sum_rel_l2=0.0,
                              spreads={}, worst=None)
        with safe_open(f"{src}/{f}", framework="pt") as h:
            keys = list(h.keys())
            for n in keys:
                m = EXP.match(n)
                if m is None and not n.endswith(".weight_scale"):
                    tens[n] = h.get_tensor(n)
                    continue
                if m is None:
                    continue                                   # expert scale: handled with its weight
                w, s = h.get_tensor(n), h.get_tensor(n + "_scale")
                nw, ns, s2 = convert(w, s)
                base = n[: -len(".weight")]
                tens[n], tens[base + ".weight_scale"], tens[base + ".weight_scale_2"] = nw, ns, s2
                ref, new = dequant_mxfp4(w, s), dequant_nvfp4(nw, ns, s2)
                diff = (ref - new)
                rel = float(diff.norm() / ref.norm().clamp_min(1e-30))
                bad = int(((ref - new).abs().view(w.shape[0], -1, 32).amax(-1) > 0).sum())
                stat["matrices"] += 1
                stat["exact_matrices"] += int(bad == 0)
                stat["blocks"] += s.numel()
                stat["exact_blocks"] += s.numel() - bad
                stat["sum_rel_l2"] += rel
                spread = int(s.max()) - int(s.min())
                stat["spreads"][spread] = stat["spreads"].get(spread, 0) + 1
                if rel > stat["max_rel_l2"]:
                    stat["max_rel_l2"], stat["worst"] = rel, n
            md = h.metadata()
        save_file(tens, f"{out}/{f}", metadata=md or {"format": "pt"})
        json.dump(stat, open(f"{out}/verification-{i}.json", "w"))
        print(f"shard {i}/{len(files)} {f}: {stat['matrices']} expert matrices, exact {stat['exact_matrices']}, "
              f"blocks exact {stat['exact_blocks']}/{stat['blocks']}, max rel L2 {stat['max_rel_l2']:.2e} [{time.time()-t0:.0f}s]", flush=True)
    if finalize:
        idx = json.load(open(f"{src}/consolidated.safetensors.index.json"))
        new_map = {}
        for i, f in enumerate(files, 1):
            with safe_open(f"{out}/{f}", framework="pt") as h:
                for k in h.keys():
                    new_map[k] = f
        total = sum(os.path.getsize(f"{out}/{f}") for f in files)
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))},
                  open(f"{out}/consolidated.safetensors.index.json", "w"), indent=1)
        p = json.load(open(f"{src}/params.json"))
        p["quantization"].update({"routed_experts_qformat": "nvfp4", "routed_experts_source_qformat": "mxfp4",
                                  "routed_experts_block_size_in": 16,
                                  "routed_experts_scale_format": "float8_e4m3fn",
                                  "routed_experts_global_scale_format": "float32"})
        p.setdefault("converted", {})["PackNvfp4RoutedExperts"] = True
        json.dump(p, open(f"{out}/params.json", "w"), indent=2)
        for f in os.listdir(src):
            if f.endswith(".safetensors") or f in ("consolidated.safetensors.index.json", "params.json") or f.startswith("."):
                continue
            s_, d_ = f"{src}/{f}", f"{out}/{f}"
            if os.path.isdir(s_):
                shutil.copytree(s_, d_, dirs_exist_ok=True)
            else:
                shutil.copy(s_, d_)
        print(f"CONVERT_OK {out} {total/1e9:.2f} GB {len(new_map)} tensors [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
