#!/usr/bin/env python3
"""
Idempotent llama.cpp converter patch for BharatGen Param2MoEForCausalLM.

Provenance: extends the integration approach from
militresearch/Param2-17B-A2.4B-Thinking-GGUF (scripts/patch_llama_cpp.py) with
EOG/EOS normalization (`<<|EOS|>>` and `<|im_end|>`) and defensive guards:
  1. Registers Param2MoEForCausalLM -> bailingmoe in conversion/__init__.py.
  2. Appends Param2MoEModel(BailingMoeV2Model) in conversion/bailingmoe.py:
     - get_vocab_base_pre fallback to 'qwen35' for Indic combining marks.
     - set_gguf_parameters sets rope_dimension_count and passes per-expert
       moe_intermediate_size (2048) instead of combined 4096.
     - set_vocab preserves super()'s token types and normalizes eos_token_id
       (<<|EOS|>>), eot_token_id (<|im_end|>), and CONTROL token marks.
     - modify_tensors emits lm_head.weight from model.word_embeddings.weight
       when tie_word_embeddings=True and lm_head.weight is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

PATCH_MARKER = "# --- SUBTOKEN_PARAM2MOE_PATCH ---"

PATCH_BLOCK = f'''

{PATCH_MARKER}
@ModelBase.register("Param2MoEForCausalLM", "modeling_param2moe.Param2MoEForCausalLM")
@ModelBase.example("bharatgenai/Param2-17B-A2.4B-Thinking")
class Param2MoEModel(BailingMoeV2Model):
    model_arch = gguf.MODEL_ARCH.BAILINGMOE2

    def get_vocab_base_pre(self, tokenizer) -> str:
        try:
            return super().get_vocab_base_pre(tokenizer)
        except NotImplementedError:
            from .base import logger
            logger.warning(
                "Param2 tokenizer chkhsh not in upstream table; using tokenizer.ggml.pre='qwen35'"
            )
            return "qwen35"

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        if (rope_dim := hparams.get("head_dim")) is None:
            rope_dim = hparams["hidden_size"] // hparams["num_attention_heads"]
        rope_params = getattr(self, "rope_parameters", None) or {{}}
        partial_factor = rope_params.get(
            "partial_rotary_factor", hparams.get("partial_rotary_factor", 1.0)
        )
        self.gguf_writer.add_rope_dimension_count(int(rope_dim * partial_factor))
        # bailingmoe2.cpp multiplies n_ff_shexp * n_expert_shared; pass per-expert size (2048).
        self.gguf_writer.add_expert_shared_feed_forward_length(
            hparams["moe_intermediate_size"]
        )

    def set_vocab(self):
        super().set_vocab()
        kv = self.gguf_writer.kv_data[0] if getattr(self.gguf_writer, "kv_data", None) else {{}}
        tokens_entry = kv.get("tokenizer.ggml.tokens")
        if tokens_entry is None:
            return
        raw_tokens = tokens_entry.value
        tokens = [
            t.decode("utf-8", errors="replace") if isinstance(t, (bytes, bytearray)) else str(t)
            for t in raw_tokens
        ]
        types_entry = kv.get("tokenizer.ggml.token_type")
        toktypes = list(types_entry.value) if types_entry is not None else None
        changed_types = False

        if "<<|EOS|>>" in tokens:
            eos_idx = tokens.index("<<|EOS|>>")
            self.gguf_writer.remove_key(gguf.Keys.Tokenizer.EOS_ID)
            self.gguf_writer.add_eos_token_id(eos_idx)
            if toktypes is not None and toktypes[eos_idx] != gguf.TokenType.CONTROL:
                toktypes[eos_idx] = gguf.TokenType.CONTROL
                changed_types = True
        if "<|im_end|>" in tokens:
            eot_idx = tokens.index("<|im_end|>")
            self.gguf_writer.remove_key(gguf.Keys.Tokenizer.EOT_ID)
            self.gguf_writer.add_eot_token_id(eot_idx)
            if toktypes is not None and toktypes[eot_idx] != gguf.TokenType.CONTROL:
                toktypes[eot_idx] = gguf.TokenType.CONTROL
                changed_types = True
        if changed_types and toktypes is not None:
            self.gguf_writer.remove_key(gguf.Keys.Tokenizer.TOKEN_TYPE)
            self.gguf_writer.add_token_types(toktypes)

    def modify_tensors(
        self, data_torch: Tensor, name: str, bid: int | None
    ) -> Iterable[tuple[str, Tensor]]:
        yield from super().modify_tensors(data_torch, name, bid)
        if (
            name == "model.word_embeddings.weight"
            and self.hparams.get("tie_word_embeddings", False)
            and "lm_head.weight" not in self.model_tensors
        ):
            yield from super().modify_tensors(data_torch, "lm_head.weight", bid)
'''


def patch_init(llama_cpp_dir: Path) -> bool:
    init_file = llama_cpp_dir / "conversion" / "__init__.py"
    if not init_file.exists():
        raise FileNotFoundError(f"Expected file not found: {init_file}")
    text = init_file.read_text(encoding="utf-8")
    if '"Param2MoEForCausalLM"' in text:
        print(f"Already patched: {init_file}")
        return False

    anchor = '"BailingMoeV2ForCausalLM": "bailingmoe",'
    if anchor not in text:
        raise RuntimeError(f"Could not find anchor {anchor!r} in {init_file}")
    replacement = (
        anchor
        + '\n    "Param2MoEForCausalLM": "bailingmoe",'
        + '\n    "modeling_param2moe.Param2MoEForCausalLM": "bailingmoe",'
    )
    init_file.write_text(text.replace(anchor, replacement, 1), encoding="utf-8", newline="\n")
    print(f"Successfully patched: {init_file}")
    return True


def patch_bailingmoe(llama_cpp_dir: Path) -> bool:
    target = llama_cpp_dir / "conversion" / "bailingmoe.py"
    if not target.exists():
        raise FileNotFoundError(f"Expected file not found: {target}")
    text = target.read_text(encoding="utf-8")
    if PATCH_MARKER in text or "class Param2MoEModel(" in text:
        print(f"Already patched: {target}")
        return False

    target.write_text(text.rstrip() + "\n\n" + PATCH_BLOCK.lstrip("\n"), encoding="utf-8", newline="\n")
    print(f"Successfully patched: {target}")
    return True


def patch_llama_cpp(llama_cpp_dir: Path) -> dict[str, bool]:
    return {
        "init_patched": patch_init(llama_cpp_dir),
        "bailingmoe_patched": patch_bailingmoe(llama_cpp_dir),
    }


def main() -> None:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/llama.cpp")
    patch_llama_cpp(repo)


if __name__ == "__main__":
    main()
