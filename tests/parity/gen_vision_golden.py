#!/usr/bin/env python3
"""Generate HF reference goldens for VisionEncoder (real mmproj-F16.gguf) and
Multimodal Qwen4-Exp LLM (3-D M-RoPE + PLE image_token_id + decode + MTP)."""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import gguf
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests" / "hip"))
sys.path.insert(0, str(REPO_ROOT / "ref"))

from transformers.models.qwen4_exp.configuration_qwen4_exp import (  # noqa: E402
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpVisionModel,
)


def _tensor_to_f32(t: gguf.ReaderTensor) -> torch.Tensor:
    arr = np.array(t.data)
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        f32 = arr.view(np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.F16:
        f32 = arr.view(np.float16).astype(np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u32 = arr.view(np.uint16).astype(np.uint32) << 16
        f32 = u32.view(np.float32)
    else:
        raise ValueError(f"Unsupported tensor type {t.tensor_type} for {t.name}")
    # GGUF shape is [ne0, ne1, ...] (innermost first); row-major numpy shape is reversed.
    shape = tuple(int(x) for x in reversed(t.shape))
    return torch.from_numpy(f32.reshape(shape).copy())


@torch.no_grad()
def gen_vit_golden(mmproj_path: Path, out_path: Path) -> None:
    print(f"[vit-oracle] Loading {mmproj_path} ...")
    r = gguf.GGUFReader(str(mmproj_path))
    tensors = {t.name: t for t in r.tensors}

    def get_u32(k: str, default: int | None = None) -> int:
        f = r.fields.get(k)
        if f is None:
            if default is None:
                raise KeyError(k)
            return default
        return int(f.contents())

    depth = get_u32("clip.vision.block_count")
    hidden = get_u32("clip.vision.embedding_length")
    inter = get_u32("clip.vision.feed_forward_length")
    heads = get_u32("clip.vision.attention.head_count")
    patch_size = get_u32("clip.vision.patch_size", 16)
    sm = get_u32("clip.vision.spatial_merge_size", 2)
    proj_dim = get_u32("clip.vision.projection_dim")
    num_pos = int(tensors["v.position_embd.weight"].shape[1])

    vcfg = Qwen4ExpVisionConfig(
        depth=depth,
        hidden_size=hidden,
        intermediate_size=inter,
        num_heads=heads,
        patch_size=patch_size,
        temporal_patch_size=2,
        spatial_merge_size=sm,
        in_channels=3,
        out_hidden_size=proj_dim,
        num_position_embeddings=num_pos,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
    )
    vcfg._attn_implementation = "eager"
    model = Qwen4ExpVisionModel(vcfg).eval().float()

    # Load exact GGUF weights into HF Qwen4ExpVisionModel
    w0 = _tensor_to_f32(tensors["v.patch_embd.weight"])  # [D, 3, P, P]
    w1 = _tensor_to_f32(tensors["v.patch_embd.weight.1"])  # [D, 3, P, P]
    # HF Conv3d weight is [D, 3, T=2, P, P]
    model.patch_embed.proj.weight.copy_(torch.stack([w0, w1], dim=2))
    model.patch_embed.proj.bias.copy_(_tensor_to_f32(tensors["v.patch_embd.bias"]))
    model.pos_embed.weight.copy_(_tensor_to_f32(tensors["v.position_embd.weight"]))

    for il in range(depth):
        pfx = f"v.blk.{il}."
        blk = model.blocks[il]
        blk.norm1.weight.copy_(_tensor_to_f32(tensors[pfx + "ln1.weight"]))
        blk.norm1.bias.copy_(_tensor_to_f32(tensors[pfx + "ln1.bias"]))
        blk.norm2.weight.copy_(_tensor_to_f32(tensors[pfx + "ln2.weight"]))
        blk.norm2.bias.copy_(_tensor_to_f32(tensors[pfx + "ln2.bias"]))
        blk.attn.qkv.weight.copy_(_tensor_to_f32(tensors[pfx + "attn_qkv.weight"]))
        blk.attn.qkv.bias.copy_(_tensor_to_f32(tensors[pfx + "attn_qkv.bias"]))
        blk.attn.proj.weight.copy_(_tensor_to_f32(tensors[pfx + "attn_out.weight"]))
        blk.attn.proj.bias.copy_(_tensor_to_f32(tensors[pfx + "attn_out.bias"]))
        blk.mlp.linear_fc1.weight.copy_(_tensor_to_f32(tensors[pfx + "ffn_up.weight"]))
        blk.mlp.linear_fc1.bias.copy_(_tensor_to_f32(tensors[pfx + "ffn_up.bias"]))
        blk.mlp.linear_fc2.weight.copy_(_tensor_to_f32(tensors[pfx + "ffn_down.weight"]))
        blk.mlp.linear_fc2.bias.copy_(_tensor_to_f32(tensors[pfx + "ffn_down.bias"]))

    model.merger.norm.weight.copy_(_tensor_to_f32(tensors["v.post_ln.weight"]))
    model.merger.norm.bias.copy_(_tensor_to_f32(tensors["v.post_ln.bias"]))
    model.merger.linear_fc1.weight.copy_(_tensor_to_f32(tensors["mm.0.weight"]))
    model.merger.linear_fc1.bias.copy_(_tensor_to_f32(tensors["mm.0.bias"]))
    model.merger.linear_fc2.weight.copy_(_tensor_to_f32(tensors["mm.2.weight"]))
    model.merger.linear_fc2.bias.copy_(_tensor_to_f32(tensors["mm.2.bias"]))

    # Test cases: list of batches, each batch is list of (t, h, w)
    cases = [
        [(1, 8, 8)],             # square
        [(1, 6, 12)],            # wide
        [(1, 12, 6)],            # tall
        [(1, 4, 6), (1, 6, 4)],  # multi-image packed batch
    ]
    rng = np.random.default_rng(20261207)
    patch_dim = 3 * patch_size * patch_size

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        # Magic 'EVIT' + n_cases + out_dim + patch_dim
        f.write(struct.pack("<IIII", 0x54495645, len(cases), proj_dim, patch_dim))
        for ci, grids in enumerate(cases):
            n_imgs = len(grids)
            total_p = sum(t * h * w for t, h, w in grids)
            patches_np = rng.uniform(-1.0, 1.0, size=(total_p, patch_dim)).astype(np.float32)
            # Duplicate across temporal_patch_size=2 for HF Conv3d input [N, 3, 2, P, P]
            p_t = torch.from_numpy(patches_np).view(total_p, 3, patch_size, patch_size)
            p_hf = torch.stack([p_t, p_t], dim=2).reshape(total_p, -1)
            grid_thw = torch.tensor(grids, dtype=torch.long)

            out = model(p_hf, grid_thw=grid_thw)
            merged = out.pooler_output.cpu().numpy().astype(np.float32)
            print(
                f"  case {ci}: grids={grids} patches={total_p} merged={merged.shape} "
                f"norm={np.linalg.norm(merged):.4f}"
            )
            f.write(struct.pack("<I", n_imgs))
            for t, h, w in grids:
                f.write(struct.pack("<III", t, h, w))
            f.write(patches_np.tobytes())
            f.write(merged.tobytes())
    print(f"[vit-oracle] Wrote {out_path}")


@torch.no_grad()
def gen_mm_llm_golden(out_dir: Path) -> None:
    """Generate a tiny qwen4exp GGUF (with MTP + PLE image_token_id=250 + M-RoPE [11,11,10])
    and HF Qwen4ExpForConditionalGeneration multimodal goldens."""
    import gen_tiny_gguf as gtg
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = 20261207
    _, built_gguf = gtg.build_tiny_gguf(out_dir, mode="fp32", seed=seed)
    gguf_path = out_dir / "model_mm.gguf"
    built_gguf.replace(gguf_path)
    print(f"[mm-llm-oracle] Wrote {gguf_path}")

    # Reconstruct the exact same FP32 weights that build_tiny_gguf wrote, and load into
    # HF Qwen4ExpForConditionalGeneration.
    tcfg = gtg.make_tiny_hf_config()
    torch.manual_seed(seed)
    causal = Qwen4ExpForCausalLM(tcfg).eval()
    state = {
        k: (v.detach().to(torch.float32) if v.is_floating_point() else v.detach().clone())
        for k, v in causal.state_dict().items()
    }
    for k, v in list(state.items()):
        if "hc_norm" in k or "norm" in k or "layernorm" in k:
            state[k] = torch.randn_like(v) * 0.05
        elif k.endswith("A_log"):
            state[k] = torch.randn_like(v) * 0.5 - 2.0
        elif k.endswith("dt_bias"):
            state[k] = torch.randn_like(v) * 0.2
        elif k.endswith("shared_expert_gate.weight"):
            state[k] = torch.randn_like(v) * 0.2
    causal.load_state_dict(state)

    vcfg = Qwen4ExpVisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        out_hidden_size=tcfg.hidden_size,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
    )
    IMAGE_TOK = 250
    VIDEO_TOK = 251
    cfg = Qwen4ExpConfig(
        text_config=tcfg,
        vision_config=vcfg,
        image_token_id=IMAGE_TOK,
        video_token_id=VIDEO_TOK,
        vision_start_token_id=248,
        vision_end_token_id=249,
    )
    cfg.text_config._attn_implementation = "eager"
    cfg._attn_implementation = "eager"

    model = Qwen4ExpForConditionalGeneration(cfg).eval().float()
    model.model.language_model.load_state_dict(causal.model.state_dict())
    model.lm_head.load_state_dict(causal.lm_head.state_dict())

    # Also write a tiny standalone MTP GGUF (blk.4.* cloning layer 3 QSA+MoE + nextn.*)
    # so test_vision can verify greedy MTP (d=1..3) token identity after multimodal prefill.
    mtp_path = out_dir / "mtp_mm.gguf"
    r_main = gguf.GGUFReader(str(gguf_path))
    mw = gguf.GGUFWriter(str(mtp_path), "qwen4exp")
    H = tcfg.hidden_size
    hc = tcfg.hc_count
    hcd = hc * H
    hclr = tcfg.hc_lowrank
    rng_mtp = np.random.default_rng(9999)
    # Copy layer 3 (QSA + MoE) tensors as blk.4.*
    for t in r_main.tensors:
        if t.name.startswith("blk.3."):
            arr = np.array(t.data).view(np.float32).reshape(tuple(reversed(t.shape))).copy()
            mw.add_tensor("blk.4." + t.name[len("blk.3."):], arr, raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.enorm.weight", np.ones((H,), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.hnorm.weight", np.ones((hcd,), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.eh_proj.weight", rng_mtp.normal(0.0, 0.04, size=(H, 2 * H)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.hc_head_norm.weight", np.ones((hcd,), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.hc_head_down.weight", rng_mtp.normal(0.0, 0.04, size=(hclr, hcd)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.add_tensor("blk.4.nextn.hc_head_up.weight", rng_mtp.normal(0.0, 0.04, size=(hcd, hclr)).astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    mw.write_header_to_file()
    mw.write_kv_data_to_file()
    mw.write_tensors_to_file()
    mw.close()
    print(f"[mm-llm-oracle] Wrote {mtp_path}")

    # Now run HF Qwen4ExpForConditionalGeneration on 2 multimodal scenarios:
    #   Scenario 0: 1 image (6x8 -> 3x4=12 tokens), text before (5) + image (12) + text after (12) = 29 tokens
    #               (crosses indexer_budget=16 sparse boundary!) + 16 decode steps.
    #   Scenario 1: 2 images (4x6 -> 6 tokens, 6x4 -> 6 tokens),
    #               text(5) + img0(6) + text(7) + img1(6) + text(13) = 37 tokens + 16 decode steps.
    rng = np.random.default_rng(777)
    H = tcfg.hidden_size
    V = tcfg.vocab_size
    n_dec = 16

    scenarios = [
        {
            "name": "single_image",
            "segments": [
                ("text", [1, 15, 42, 77, 248]),
                ("image", (1, 6, 8)),  # 3*4 = 12 tokens
                ("text", [249, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]),
            ],
        },
        {
            "name": "two_images",
            "segments": [
                ("text", [1, 11, 22, 33, 248]),
                ("image", (1, 4, 6)),  # 2*3 = 6 tokens
                ("text", [249, 55, 66, 77, 88, 99, 248]),
                ("image", (1, 6, 4)),  # 3*2 = 6 tokens
                ("text", [249, 12, 23, 34, 45, 56, 67, 78, 89, 101, 112, 123, 134]),
            ],
        },
    ]

    golden_path = out_dir / "golden_mm.bin"
    with open(golden_path, "wb") as f:
        # Magic 'EMML' + n_scenarios + H + V + n_dec
        f.write(struct.pack("<IIIII", 0x4C4D4D45, len(scenarios), H, V, n_dec))

        for sc in scenarios:
            input_ids_list: list[int] = []
            mm_types_list: list[int] = []
            img_grids: list[tuple[int, int, int]] = []
            img_offsets: list[int] = []
            img_embeds_list: list[np.ndarray] = []

            for kind, payload in sc["segments"]:
                if kind == "text":
                    input_ids_list.extend(payload)
                    mm_types_list.extend([0] * len(payload))
                else:
                    gt, gh, gw = payload
                    n_tok = gt * (gh // 2) * (gw // 2)
                    img_offsets.append(len(input_ids_list))
                    img_grids.append((gt, gh, gw))
                    input_ids_list.extend([IMAGE_TOK] * n_tok)
                    mm_types_list.extend([1] * n_tok)
                    emb = rng.normal(0.0, 0.5, size=(n_tok, H)).astype(np.float32)
                    img_embeds_list.append(emb)

            T = len(input_ids_list)
            input_ids = torch.tensor([input_ids_list], dtype=torch.long)
            mm_type_ids = torch.tensor([mm_types_list], dtype=torch.int)
            grid_thw = torch.tensor(img_grids, dtype=torch.long)

            # Build inputs_embeds with image embeddings scattered in
            inputs_embeds = model.model.get_input_embeddings()(input_ids).clone()
            for off, emb in zip(img_offsets, img_embeds_list):
                inputs_embeds[0, off : off + emb.shape[0]] = torch.from_numpy(emb)

            # Compute exact 3-D position_ids and rope_deltas via HF get_rope_index
            pos_3d, rope_deltas = model.model.get_rope_index(
                input_ids, mm_token_type_ids=mm_type_ids, image_grid_thw=grid_thw
            )
            rope_delta = int(rope_deltas.item())

            # Full prefill forward through language_model (with ple_input_ids = input_ids!)
            out_pf = model.model.language_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                position_ids=pos_3d,
                ple_input_ids=input_ids,
                use_cache=True,
            )
            pf_logits = model.lm_head(out_pf.last_hidden_state)[0].numpy().astype(np.float32)
            past = out_pf.past_key_values

            # 16 autoregressive greedy decode steps using rope_delta
            dec_tokens: list[int] = []
            dec_logits_list: list[np.ndarray] = []
            cur_tok = int(np.argmax(pf_logits[-1]))
            for step in range(n_dec):
                dec_tokens.append(cur_tok)
                seq_pos = T + step
                rpos = seq_pos + rope_delta
                p3 = torch.full((3, 1, 1), rpos, dtype=torch.long)
                tok_t = torch.tensor([[cur_tok]], dtype=torch.long)
                out_d = model.model.language_model(
                    input_ids=tok_t,
                    position_ids=p3,
                    past_key_values=past,
                    ple_input_ids=tok_t,
                    use_cache=True,
                )
                d_logits = model.lm_head(out_d.last_hidden_state)[0, 0].numpy().astype(np.float32)
                dec_logits_list.append(d_logits)
                past = out_d.past_key_values
                cur_tok = int(np.argmax(d_logits))

            dec_logits = np.stack(dec_logits_list, axis=0)
            print(
                f"  scenario '{sc['name']}': T={T} images={len(img_grids)} "
                f"rope_delta={rope_delta} dec_tokens={dec_tokens[:8]}..."
            )

            # Write scenario record
            f.write(struct.pack("<IIq", T, len(img_grids), rope_delta))
            f.write(np.array(input_ids_list, dtype=np.int32).tobytes())
            for off, (gt, gh, gw), emb in zip(img_offsets, img_grids, img_embeds_list):
                f.write(struct.pack("<IIII", off, gt, gh, gw))
                f.write(emb.tobytes())
            f.write(pf_logits.tobytes())
            f.write(np.array(dec_tokens, dtype=np.int32).tobytes())
            f.write(dec_logits.tobytes())

    print(f"[mm-llm-oracle] Wrote {golden_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mmproj", type=Path, default=None)
    ap.add_argument("--skip-vit", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    if not args.skip_vit and args.mmproj is not None:
        gen_vit_golden(args.mmproj, args.out / "vit_golden.bin")
    if not args.skip_llm:
        gen_mm_llm_golden(args.out)


if __name__ == "__main__":
    main()
