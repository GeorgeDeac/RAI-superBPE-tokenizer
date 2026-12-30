# SPDX-License-Identifier: Apache-2.0
# Adapted from ursuciprian/rai-lab (benchmarks/vocab_choice_blackwell.py)
# at e4485c861e30e808355e2a3860c5dc68e41a0b99. See LICENSE and docs/benchmarks.md.
"""
CUDA timing and Romanian fertility sample. Removed downloads and moved word-rate
projection out of the measured routine so each shape is timed once per seed.
"""
from __future__ import annotations

from typing import Any

PADDED_VOCAB = 98_304

# ADR 0005 non-embedding dense decoder shapes (Llama/Qwen3-style, GQA, QK-Norm, SwiGLU, tied)
ADR0005_SHAPES: tuple[dict[str, Any], ...] = (
    {"name": "150M", "n_layer": 12, "n_embd": 768, "n_head": 12, "n_kv_head": 4, "ffn": 2048, "train_bs": 4},
    {"name": "500M", "n_layer": 24, "n_embd": 1280, "n_head": 16, "n_kv_head": 4, "ffn": 3456, "train_bs": 2},
    {"name": "1B", "n_layer": 24, "n_embd": 1792, "n_head": 16, "n_kv_head": 8, "ffn": 4864, "train_bs": 1},
)

STRIP_DIACRITICS = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

# Built-in multi-domain Romanian benchmark paragraphs (institutional, legal, geo, tech, literary)
RO_FERTILITY_CORPUS: tuple[str, ...] = (
    "Constituția României garantează dreptul la protecția datelor cu caracter personal, iar autoritățile "
    "publice au obligația de a asigura transparența decizională și accesul neîngrădit al cetățenilor "
    "la informațiile de interes public în limba română, respectând integral diacriticele corecte.",
    "Banca Națională a României monitorizează stabilitatea prețurilor, administrează rezervele internaționale "
    "și supraveghează instituțiile de credit care operează în lei românești (RON) pe întreg teritoriul național, "
    "inclusiv în relația cu sistemul european al băncilor centrale.",
    "Conform articolului 5 din Regulamentul General privind Protecția Datelor (GDPR) și prevederilor AI Act, "
    "sistemele de inteligență artificială trebuie să minimizeze colectarea identificatorilor personali (CNP, "
    "IBAN, serie și număr de carte de identitate) și să prevină scurgerile accidentale în jurnalele de inferență.",
    "Lanțul Munților Carpați traversează România sub forma unui arc natural ce separă Transilvania de Moldova, "
    "Muntenia și Oltenia, în timp ce fluviul Dunărea formează la vărsarea în Marea Neagră rezervația biosferei "
    "Delta Dunării, una dintre cele mai bogate zone umede din Europa.",
    "În ingineria sistemelor de inferență pentru modele de limbaj, reducerea latenței pe token (TPOT) și "
    "creșterea debitului de generare depind atât de lățimea de bandă a memoriei GPU, cât și de dimensiunea "
    "vocabularului care determină direct costul proiecției finale lm_head și al stratului de embeddings.",
    "Marea Unire de la Alba Iulia din 1 decembrie 1918 a consfințit constituirea statului național unitar român, "
    "moment esențial al istoriei moderne alături de aderarea României la Uniunea Europeană la 1 ianuarie 2007 "
    "și integrarea completă în Spațiul Schengen.",
    "Spitalele județene de urgență și serviciul unic 112 coordonează intervențiile medicale rapide din județele "
    "Iași, Cluj, Timiș, Brașov, Constanța, Dolj și Municipiul București, utilizând protocoale standardizate "
    "pentru triajul pacienților și raportarea incidentelor critice.",
    "A fost odată ca niciodată, pe plaiurile Moldovei și ale Bucovinei, unde pădurile de brad se oglindeau în "
    "apele repezi ale Bistriței și ale Siretului, iar meșteșugarii păstrau din generație în generație obiceiurile "
    "satului românesc și graiul bogat în expresii regionale.",
)


def estimate_adr0005_params(shape: dict[str, Any], vocab_size: int) -> dict[str, int | float]:
    """Exact parameter count (non-embedding body vs tied embedding/lm_head)."""
    d = int(shape["n_embd"])
    L = int(shape["n_layer"])
    nh = int(shape["n_head"])
    nkv = int(shape["n_kv_head"])
    ffn = int(shape["ffn"])
    hd = d // nh
    # Per layer: Q(d*d) + K(d*nkv*hd) + V(d*nkv*hd) + O(d*d) + SwiGLU(3*d*ffn) + 2 RMSNorm(d) + 2 QK-Norm(hd)
    per_layer = (2 * d * d) + (2 * d * nkv * hd) + (3 * d * ffn) + (2 * d) + (2 * hd)
    body_params = L * per_layer + d  # final RMSNorm
    embed_params = vocab_size * d
    total_tied = body_params + embed_params
    return {
        "body_params": body_params,
        "embed_params": embed_params,
        "total_tied_params": total_tied,
        "embed_share_pct": round(100.0 * embed_params / max(1, total_tied), 2),
    }


def bench_shape(
    shape: dict[str, Any],
    vocab_padded: int = PADDED_VOCAB,
    seq_len: int = 1024,
    train_steps: int = 12,
    decode_steps: int = 32,
    kv_len: int = 512,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda")
    d = int(shape["n_embd"])
    L = int(shape["n_layer"])
    nh = int(shape["n_head"])
    nkv = int(shape["n_kv_head"])
    ffn = int(shape["ffn"])
    hd = d // nh
    bs = int(shape["train_bs"])

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = RMSNorm(d)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, nkv * hd, bias=False)
            self.v = nn.Linear(d, nkv * hd, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.qn = RMSNorm(hd)
            self.kn = RMSNorm(hd)
            self.n2 = RMSNorm(d)
            self.gu = nn.Linear(d, 2 * ffn, bias=False)
            self.down = nn.Linear(ffn, d, bias=False)

        def forward_train(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            h = self.n1(x)
            q = self.qn(self.q(h).view(B, T, nh, hd)).transpose(1, 2)
            k = self.kn(self.k(h).view(B, T, nkv, hd)).transpose(1, 2)
            v = self.v(h).view(B, T, nkv, hd).transpose(1, 2)
            if nh != nkv:
                rep = nh // nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o(y.transpose(1, 2).contiguous().view(B, T, C))
            g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
            return x + self.down(F.silu(g) * u)

        def forward_decode_step(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
            B, _, C = x.shape
            h = self.n1(x)
            q = self.qn(self.q(h).view(B, 1, nh, hd)).transpose(1, 2)
            # Single-step KV projection + SDPA against pre-allocated KV cache (real memory-bound decode)
            _k_new = self.kn(self.k(h).view(B, 1, nkv, hd)).transpose(1, 2)
            _v_new = self.v(h).view(B, 1, nkv, hd).transpose(1, 2)
            k_cache[:, :, -1:, :] = _k_new
            v_cache[:, :, -1:, :] = _v_new
            k = k_cache.repeat_interleave(nh // nkv, dim=1) if nh != nkv else k_cache
            v = v_cache.repeat_interleave(nh // nkv, dim=1) if nh != nkv else v_cache
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.o(y.transpose(1, 2).contiguous().view(B, 1, C))
            g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
            return x + self.down(F.silu(g) * u)

    class BenchLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_padded, d)
            self.blocks = nn.ModuleList([Block() for _ in range(L)])
            self.norm = RMSNorm(d)
            self.lm_head = nn.Linear(d, vocab_padded, bias=False)
            self.lm_head.weight = self.emb.weight

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = BenchLM().to(device=device, dtype=torch.bfloat16)

    # 1. Pretraining step benchmark (with separate CUDA timing for lm_head + cross_entropy forward)
    train_result: dict[str, Any]
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
        x_in = torch.randint(0, vocab_padded, (bs, seq_len), device=device)
        y_tgt = torch.randint(0, vocab_padded, (bs, seq_len), device=device)

        def _train_one() -> tuple[float, float]:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_h = torch.cuda.Event(enable_timing=True)
            ev_he = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            opt.zero_grad(set_to_none=True)
            ev_s.record()
            h = model.emb(x_in)
            for blk in model.blocks:
                h = blk.forward_train(h)
            h = model.norm(h)
            ev_h.record()
            logits = model.lm_head(h)
            loss = F.cross_entropy(logits.view(-1, vocab_padded), y_tgt.view(-1))
            ev_he.record()
            loss.backward()
            opt.step()
            ev_e.record()
            torch.cuda.synchronize()
            return ev_s.elapsed_time(ev_e), ev_h.elapsed_time(ev_he)

        # Warmup 2 steps
        for _ in range(2):
            _train_one()
        torch.cuda.reset_peak_memory_stats()
        step_ms_list: list[float] = []
        head_fwd_ms_list: list[float] = []
        for _ in range(train_steps):
            s_ms, h_ms = _train_one()
            step_ms_list.append(s_ms)
            head_fwd_ms_list.append(h_ms)

        mean_step_ms = sum(step_ms_list) / len(step_ms_list)
        mean_head_fwd_ms = sum(head_fwd_ms_list) / len(head_fwd_ms_list)
        toks_per_sec = round((bs * seq_len) / (mean_step_ms / 1000.0), 1)
        train_result = {
            "status": "ok",
            "batch_size": bs,
            "seq_len": seq_len,
            "step_ms": round(mean_step_ms, 2),
            "lm_head_ce_fwd_ms": round(mean_head_fwd_ms, 2),
            "lm_head_ce_fwd_share_pct": round(100.0 * mean_head_fwd_ms / max(mean_step_ms, 1e-6), 2),
            "train_tok_per_sec": toks_per_sec,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        del opt, x_in, y_tgt
    except torch.cuda.OutOfMemoryError:
        # Release Adam state before trying the independent decode measurements.
        opt = x_in = y_tgt = None
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        train_result = {"status": "oom", "batch_size": bs, "seq_len": seq_len}

    # 2. Autoregressive KV-cache decode benchmark (c=1, 4, 16)
    model.eval()
    decode_results: dict[str, Any] = {}
    with torch.no_grad():
        for conc in (1, 4, 16):
            torch.cuda.empty_cache()
            k_caches = [torch.randn(conc, nkv, kv_len, hd, device=device, dtype=torch.bfloat16) for _ in range(L)]
            v_caches = [torch.randn(conc, nkv, kv_len, hd, device=device, dtype=torch.bfloat16) for _ in range(L)]
            tok_in = torch.randint(0, vocab_padded, (conc, 1), device=device)

            def _decode_one() -> tuple[float, float]:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()
                h = model.emb(tok_in)
                for idx, blk in enumerate(model.blocks):
                    h = blk.forward_decode_step(h, k_caches[idx], v_caches[idx])
                h = model.norm(h)
                e1.record()
                _logits = model.lm_head(h)
                e2.record()
                torch.cuda.synchronize()
                return e0.elapsed_time(e2), e1.elapsed_time(e2)

            for _ in range(4):
                _decode_one()
            tot_ms = 0.0
            head_ms = 0.0
            for _ in range(decode_steps):
                t_ms, h_ms = _decode_one()
                tot_ms += t_ms
                head_ms += h_ms
            avg_step_ms = tot_ms / decode_steps
            avg_head_ms = head_ms / decode_steps
            dec_tps = round((conc * 1000.0) / max(avg_step_ms, 1e-6), 1)
            decode_results[f"c{conc}"] = {
                "concurrency": conc,
                "decode_tok_per_sec": dec_tps,
                "per_stream_tpot_ms": round(avg_step_ms, 2),
                "lm_head_ms": round(avg_head_ms, 3),
                "lm_head_share_pct": round(100.0 * avg_head_ms / max(avg_step_ms, 1e-6), 2),
            }
            del k_caches, v_caches, tok_in

    del model
    torch.cuda.empty_cache()
    return {
        "params": estimate_adr0005_params(shape, vocab_padded),
        "train": train_result,
        "decode": decode_results,
    }
