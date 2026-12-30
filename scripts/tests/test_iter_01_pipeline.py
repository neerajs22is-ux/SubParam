"""Unit and idempotency tests for the CPU-only iter_01 pipeline."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from iter_01.grade_ifeval import verify_constraint
from iter_01.schemas import (
    INDIC_LANGS,
    ROMAN_LANGS,
    VALID_TENSOR_TYPES,
    SchemaValidationError,
    validate_imatrix_manifest_output,
    validate_router_pareto_output,
    validate_router_stats_input,
    validate_tensor_type_manifest_output,
)
from patch_llama_cpp_param2 import PATCH_MARKER, patch_llama_cpp


class TestIter01Schemas(unittest.TestCase):
    def test_rejects_bad_router_stats_shape(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_router_stats_input({"n_layers": 10, "num_experts": 64, "counts": {}, "weight_sums": {}})

    def test_rejects_hard_pruning_enabled(self) -> None:
        bad = {
            "schema_version": "iter_01.router_pareto.v1",
            "source_sha256": "a" * 64,
            "n_layers": 20,
            "num_experts": 64,
            "hard_pruning_enabled": True,
            "renormalization_guard": "none",
            "entropy_by_group": {},
            "cross_lingual_jaccard_top16": {},
            "cold_tail_overlap": {},
            "pareto_frontier": [],
            "tier_assignments": [],
        }
        with self.assertRaises(SchemaValidationError):
            validate_router_pareto_output(bad)

    def test_rejects_invalid_tensor_types_iq3_xs_and_iq2_m(self) -> None:
        base_layers = [
            {
                "router_layer_idx": i,
                "gguf_blk": i + 1,
                "cold_indic_experts": 6,
                "edge_guarded": (i + 1) in (1, 20),
                "bucket": "DENSE_GUARD" if (i + 1) in (1, 20) else "MODERATE",
            }
            for i in range(20)
        ]
        for bad_type in ("IQ3_XS", "IQ2_M"):
            profs = {
                pid: {
                    "recipe_sha256": "b" * 64,
                    "rule_count": 167,
                    "bucket_types": {
                        "DENSE_GUARD": {"gate_up": "Q4_K", "down": "Q4_K"},
                        "MODERATE": {"gate_up": bad_type if pid == "P2" else "Q3_K", "down": "Q3_K"},
                        "SPARSE_COLD": {"gate_up": "IQ2_S", "down": "IQ3_XXS"},
                    },
                }
                for pid in ("P1", "P2", "P3", "P4")
            }
            manifest = {
                "schema_version": "iter_01.tensor_type_manifest.v1",
                "source_router_stats_sha256": "a" * 64,
                "anchor_pin_type": "Q6_K",
                "anchored_tensor_count": 107,
                "routed_expert_tensor_count": 60,
                "hard_pruning_enabled": False,
                "layers": base_layers,
                "profiles": profs,
            }
            with self.assertRaises(SchemaValidationError):
                validate_tensor_type_manifest_output(manifest)

    def test_rejects_imatrix_budget_mismatch(self) -> None:
        bad = {
            "schema_version": "iter_01.imatrix_manifest.v2",
            "seed": 42,
            "corpus_file": "indic_imatrix_corpus.txt",
            "corpus_sha256": "a" * 64,
            "total_blocks": 580,
            "total_bytes": 450000,
            "by_group": {lg: {"blocks": 10} for lg in (*INDIC_LANGS, *ROMAN_LANGS, "en")},
            "en_control_corpus_file": "en_imatrix_corpus.txt",
            "en_control_sha256": "b" * 64,
            "en_control_bytes": 200000,
            "matched_budget_ratio_en_vs_indic": 0.44,
        }
        with self.assertRaises(SchemaValidationError):
            validate_imatrix_manifest_output(bad)


class TestIFEvalConstraints(unittest.TestCase):
    def test_json_format_json_and_ast(self) -> None:
        self.assertTrue(verify_constraint('```json\n{"a": 1}\n```', "detectable_format:json_format", {}))
        self.assertTrue(verify_constraint("{'a': [1, 2]}", "detectable_format:json_format", {}))
        self.assertFalse(verify_constraint("not valid json", "detectable_format:json_format", {}))

    def test_punctuation_and_quotes(self) -> None:
        self.assertTrue(verify_constraint("hello world", "punctuation:no_comma", {}))
        self.assertFalse(verify_constraint("hello, world", "punctuation:no_comma", {}))
        self.assertTrue(verify_constraint('"quoted reply"', "startend:quotation", {}))
        self.assertFalse(verify_constraint("unquoted reply", "startend:quotation", {}))

    def test_two_responses_and_title(self) -> None:
        self.assertTrue(verify_constraint("First answer\n******\nSecond answer", "combination:two_responses", {}))
        self.assertFalse(verify_constraint("Same\n******\nSame", "combination:two_responses", {}))
        self.assertTrue(verify_constraint("<<My Title>>\nBody", "detectable_format:title", {}))
        self.assertFalse(verify_constraint("My Title\nBody", "detectable_format:title", {}))

    def test_bullets_and_end_checker(self) -> None:
        self.assertTrue(verify_constraint("- one\n- two", "detectable_format:number_bullet_lists", {"num_bullets": 2}))
        self.assertFalse(verify_constraint("- one", "detectable_format:number_bullet_lists", {"num_bullets": 2}))
        self.assertTrue(verify_constraint("All done. Hope that helps!", "startend:end_checker", {"end_phrase": "Hope that helps!"}))
        self.assertFalse(verify_constraint("All done.", "startend:end_checker", {"end_phrase": "Hope that helps!"}))

    def test_response_language_indic(self) -> None:
        self.assertTrue(verify_constraint("भारत की राजधानी नई दिल्ली है।", "language:response_language", {"language": "hi"}))
        self.assertFalse(verify_constraint("New Delhi is the capital of India.", "language:response_language", {"language": "hi"}))


class TestPipelineIdempotency(unittest.TestCase):
    def test_double_run_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, str(ROOT / "scripts" / "iter_01_pipeline.py"), "--out-dir", td]
            r1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
            h1 = (Path(td) / "artifact_checksums.json").read_text(encoding="utf-8")
            r2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
            h2 = (Path(td) / "artifact_checksums.json").read_text(encoding="utf-8")
            self.assertEqual(r1.returncode, 0)
            self.assertEqual(r2.returncode, 0)
            self.assertEqual(h1, h2)
            parsed = json.loads(h1)
            self.assertEqual(len(parsed), 13)

            im_manifest = json.loads((Path(td) / "imatrix_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(0.85 <= im_manifest["matched_budget_ratio_en_vs_indic"] <= 1.15)

            for pid in ("P1", "P2", "P3", "P4"):
                lines = [
                    ln.strip()
                    for ln in (Path(td) / f"tensor_types_{pid}.txt").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(len(lines), 167)
                anchors = [ln for ln in lines if "_exps" not in ln]
                routed = [ln for ln in lines if "_exps" in ln]
                self.assertEqual(len(anchors), 107)
                self.assertEqual(len(routed), 60)
                for ln in anchors:
                    self.assertTrue(ln.startswith("^") and ln.endswith("$=Q6_K"), f"bad anchor rule: {ln}")
                for ln in routed:
                    self.assertTrue(ln.startswith("^") and "$=" in ln, f"unanchored routed rule: {ln}")
                    _, gtype = ln.rsplit("=", 1)
                    self.assertIn(gtype, VALID_TENSOR_TYPES, f"invalid routed type: {gtype}")


class TestPatchAndQuantFactory(unittest.TestCase):
    def test_patch_llama_cpp_param2_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            conv = Path(td) / "conversion"
            conv.mkdir()
            init_p = conv / "__init__.py"
            bm_p = conv / "bailingmoe.py"
            init_p.write_text(
                'TEXT_MODEL_MAP = {\n    "BailingMoeV2ForCausalLM": "bailingmoe",\n}\n',
                encoding="utf-8",
            )
            bm_p.write_text("class BailingMoeV2Model:\n    pass\n", encoding="utf-8")

            first = patch_llama_cpp(Path(td))
            self.assertEqual(first, {"init_patched": True, "bailingmoe_patched": True})
            init_txt = init_p.read_text(encoding="utf-8")
            bm_txt = bm_p.read_text(encoding="utf-8")
            self.assertIn("Param2MoEForCausalLM", init_txt)
            for token in ("qwen35", "moe_intermediate_size", "eot_token_id", "eos_token_id", "lm_head.weight", "remove_key"):
                self.assertIn(token, bm_txt)
            self.assertEqual(bm_txt.count(PATCH_MARKER), 1)

            second = patch_llama_cpp(Path(td))
            self.assertEqual(second, {"init_patched": False, "bailingmoe_patched": False})
            self.assertEqual(bm_p.read_text(encoding="utf-8").count(PATCH_MARKER), 1)

    def test_cell4_kld_regexes_match_llama_perplexity_output(self) -> None:
        sample_blob = (
            "====== Perplexity statistics ======\n"
            "Mean PPL(Q)                   :   7.342696 ±   1.280941\n"
            "Mean PPL(base)                :   7.342694 ±   1.280941\n"
            "====== KL divergence statistics ======\n"
            "Mean    KLD:  -0.000001 ±   0.000001\n"
            "Maximum KLD:   0.000048\n"
            "====== Token probability statistics ======\n"
            "Same top p: 100.000 ± 0.000 %\n"
        )
        import re

        nb = json.loads((ROOT / "colab" / "SubToken_L4_QuantFactory.ipynb").read_text(encoding="utf-8"))
        cell4_src = "".join(nb["cells"][4]["source"])
        tree = ast.parse(cell4_src)
        patterns: dict[str, re.Pattern[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name.endswith("_RE") and isinstance(node.value, ast.Call) and node.value.args:
                    pat_str = ast.literal_eval(node.value.args[0])
                    patterns[name] = re.compile(pat_str, re.IGNORECASE)
        self.assertEqual(set(patterns), {"MEAN_KLD_RE", "MAX_KLD_RE", "PPL_Q_RE", "PPL_BASE_RE", "SAME_TOP_RE"})
        self.assertEqual(float(patterns["MEAN_KLD_RE"].search(sample_blob).group(1)), -0.000001)  # type: ignore[union-attr]
        self.assertEqual(float(patterns["MAX_KLD_RE"].search(sample_blob).group(1)), 0.000048)  # type: ignore[union-attr]
        self.assertEqual(float(patterns["PPL_Q_RE"].search(sample_blob).group(1)), 7.342696)  # type: ignore[union-attr]
        self.assertEqual(float(patterns["PPL_BASE_RE"].search(sample_blob).group(1)), 7.342694)  # type: ignore[union-attr]
        self.assertEqual(float(patterns["SAME_TOP_RE"].search(sample_blob).group(1)), 100.0)  # type: ignore[union-attr]

    def test_quant_factory_notebook_invariants(self) -> None:
        nb = json.loads((ROOT / "colab" / "SubToken_L4_QuantFactory.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 6)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"cell_{idx}")
                if idx == 2:
                    self.assertIn("patch_llama_cpp_param2.py", src)
                    self.assertIn("LLAMA_CPP_COMMIT = 'b20d25c0039729d5377509de1e1cd3fb6fe7e910'", src)
                    self.assertLess(
                        src.index("subprocess.run(['python3', str(PATCH_SCRIPT)"),
                        src.index("str(LLAMA_DIR / 'convert_hf_to_gguf.py')"),
                    )
                    self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=native", src)
                    self.assertIn("LLAMA_DIR / 'gguf-py'", src)
                    self.assertIn("sys.path.insert(0, str(LLAMA_DIR / 'gguf-py'))", src)
                    self.assertIn("tpl_field.contents()", src)
                    self.assertIn("HF_DIR / 'chat_template.jinja'", src)
                    self.assertIn("enable_thinking is false", src)
                    self.assertIn("assert len(tensor_names) == 292", src)
                    self.assertIn("shutil.rmtree(HF_DIR)", src)
                if idx == 3:
                    self.assertIn("BF16_NCMOE = '12'", src)
                    self.assertIn("'-ncmoe', BF16_NCMOE", src)
                    self.assertEqual(src.count("'-ncmoe', BF16_NCMOE"), 2)
                    self.assertIn("sha256_file(REF_LOGITS)", src)
                    self.assertNotIn("REF_LOGITS.read_bytes()", src)
                    self.assertIn("out_file.exists() and out_file.stat().st_size > 1024", src)
                if idx == 4:
                    self.assertIn("du.free >= 15 * (1024 ** 3)", src)
                    self.assertIn("kl_cliff_report.json", src)
                    self.assertIn("done_names", src)
                    self.assertIn("COPY_PASSING_TO_DRIVE", src)
                    self.assertIn("out_gguf.unlink()", src)
                    self.assertIn("--allow-requantize' not in qcmd", src)
                    req_lines = [
                        ln.strip()
                        for ln in src.splitlines()
                        if "--allow-requantize" in ln and not ln.strip().startswith("#")
                    ]
                    self.assertGreaterEqual(len(req_lines), 1)
                    for ln in req_lines:
                        self.assertTrue(ln.startswith("assert "), f"unexpected --allow-requantize usage: {ln}")
                if idx == 5:
                    self.assertIn("[CELL5_ERROR]", src)
                    self.assertIn("runtime.unassign()", src)

    def test_gate1_replay_notebook_invariants(self) -> None:
        import re

        nb_path = ROOT / "colab" / "SubToken_L4_Gate1_Replay.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 7)
        srcs = ["".join(c["source"]) for c in nb["cells"]]
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                ast.parse(srcs[i], filename=f"replay_cell_{i}")

        # Cell 2: strict bf16 structural verification + all 4 binaries
        self.assertIn("assert len(tnames) == 292", srcs[2])
        self.assertIn("enable_thinking is false", srcs[2])
        self.assertIn("llama-bench", srcs[2])
        self.assertIn("llama-server", srcs[2])

        # Cell 3 & 4: chunk-matched refs, disk checks, 3 surgical labels only, NTHREADS passed, zero --allow-requantize
        self.assertIn("--chunks 32", srcs[3])
        self.assertIn("REF_INDIC.stat().st_size > 1024**3", srcs[3])
        self.assertIn("NTHREADS", srcs[4])
        self.assertIn("_free_gb < 28.5", srcs[4])
        self.assertNotIn("S3_7.5gib", srcs[4])
        self.assertNotIn("S4_6.8gib", srcs[4])
        self.assertIn("'--allow-requantize' not in cmd", srcs[4])

        # Cell 5: verified parse_kld & parse_kld_chunks regexes against real Phase 1 log, raw output saved, no premature finally unassign
        tree = ast.parse(srcs[5])
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_kld")
        pats = [
            ast.literal_eval(node.args[0])
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "g"
            and node.args
        ]
        self.assertEqual(len(pats), 8)
        sample_log = (
            "   8       7.6118 ±    0.4526       0.01496 ±    0.00875       0.05271 ±    0.00230     6.252 ±  0.304 %    88.725 ±  0.700 %\n"
            "  16       8.0202 ±    0.3439       0.02272 ±    0.00787       0.08113 ±    0.00234     7.512 ±  0.229 %    86.691 ±  0.532 %\n"
            "Mean PPL(Q)                   :   8.020197 ±   0.343851\n"
            "Mean PPL(base)                :   7.840007 ±   0.331559\n"
            "Mean    KLD:   0.081131 ±   0.002344\n"
            "Maximum KLD:   1.934698\n"
            "99.9%   KLD:   1.564014\n"
            "99.0%   KLD:   0.770333\n"
            "Median  KLD:   0.034438\n"
            "Same top p: 86.691 ± 0.532 %\n"
        )
        parsed = [float(re.search(p, sample_log, re.IGNORECASE).group(1)) for p in pats]  # type: ignore[union-attr]
        self.assertEqual(parsed, [0.081131, 1.934698, 1.564014, 0.770333, 0.034438, 8.020197, 7.840007, 86.691])
        # Verify parse_kld_chunks regex extracts real Phase 1 chunk 8 (4K) & chunk 16 (8K) accurately
        fn_chunks = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_kld_chunks")
        chunk_call = next(
            node
            for node in ast.walk(fn_chunks)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compile"
            and node.args
        )
        chunk_pat = re.compile(ast.literal_eval(chunk_call.args[0]), re.MULTILINE)
        chunk_res = {int(m.group(1)): {"mean_kld": float(m.group(2)), "same_top_p": float(m.group(3))} for m in chunk_pat.finditer(sample_log)}
        self.assertEqual(chunk_res[8], {"mean_kld": 0.05271, "same_top_p": 88.725})
        self.assertEqual(chunk_res[16], {"mean_kld": 0.08113, "same_top_p": 86.691})
        self.assertIn("kld_raw_indic_", srcs[5])
        self.assertIn("kld_raw_en_", srcs[5])
        self.assertIn("en_imatrix_corpus.txt", srcs[5])
        self.assertIn("kld_saturation_curve.json", srcs[5])
        self.assertIn("long_context_kv_bench.json", srcs[5])
        self.assertIn("bench_depth d={d} failed", srcs[5])
        self.assertIn("--chunks 32 -ngl 99 -ncmoe 0 --kl-divergence", srcs[5])
        self.assertIn("kld_8k_phase1", srcs[5])
        self.assertNotIn("AUTO_UNASSIGN = True", srcs[5])

        # Cell 6: auto-picks winner -> FULL tier_F (9,788) + ECE + gsm8k_indic inflation + pass^3 + Admission + AUTO_UNASSIGN
        self.assertIn("pick_free_port", srcs[6])
        self.assertNotIn("8080", srcs[6])
        self.assertIn("tier_F.jsonl", srcs[6])
        self.assertIn("tier_F_comparison.json", srcs[6])
        self.assertIn("tier_F_comparison.md", srcs[6])
        self.assertNotIn("tier_P_comparison", srcs[6])
        self.assertIn("winner_selection.json", srcs[6])
        self.assertIn("Auto-selected winner for FULL tier_F", srcs[6])
        self.assertIn("S1_9.0gib", srcs[6])
        self.assertIn("S2_8.2gib", srcs[6])
        self.assertIn("Path('/content/quants_gate1')", srcs[6])
        self.assertIn("compute_ece_and_regimes", srcs[6])
        self.assertIn("s2_gsm8k_indic_mean_think_tok", srcs[6])
        self.assertIn("winner_pass3_reliability.json", srcs[6])
        self.assertNotIn("s2_pass3_reliability.json", srcs[6])
        self.assertIn("post_json('/v1/chat/completions', p3_req)", srcs[6])
        self.assertIn("gate1_admission_manifest.json", srcs[6])
        self.assertIn("hardware_tier_ladder", srcs[6])
        self.assertIn("AUTO_UNASSIGN = True", srcs[6])
        self.assertIn("runtime.unassign()", srcs[6].split("finally:")[-1])


if __name__ == "__main__":
    unittest.main()
