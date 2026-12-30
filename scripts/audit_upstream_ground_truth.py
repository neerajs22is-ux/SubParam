#!/usr/bin/env python3
"""
Deterministic Upstream Integrity Gate (Part A).

Fetches pinned Hugging Face API metadata for upstream BharatGen checkpoints
and—when HF_TOKEN is present in the environment—inspects raw tokenizer files
to distinguish upstream HF properties from GGUF converter/loader artifacts.
Never prints or writes credentials.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "upstream_ground_truth.json"

REPOS = [
    "bharatgenai/Param2-17B-A2.4B-Thinking",
    "bharatgenai/Patram1.5-7B",
]


def fetch_json(url: str, token: str | None = None) -> dict:
    headers = {"User-Agent": "SubToken-UpstreamAudit/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def audit_repo(repo_id: str, token: str | None) -> dict:
    meta = fetch_json(f"https://huggingface.co/api/models/{repo_id}", token=token)
    sha = meta.get("sha")
    card = meta.get("cardData") or {}
    entry: dict = {
        "repo_id": repo_id,
        "commit_sha": sha,
        "last_modified": meta.get("lastModified"),
        "gated": meta.get("gated"),
        "license": card.get("license"),
        "tags": meta.get("tags") or [],
        "raw_tokenizer_audit": {
            "status": "uninspected_gated_or_no_token",
            "token_8016_source": "converter_gguf_or_unverified",
            "special_eog_ids_source": "converter_gguf_or_unverified",
        },
    }
    if repo_id.endswith("Param2-17B-A2.4B-Thinking") and sha:
        try:
            tc = fetch_json(f"https://huggingface.co/{repo_id}/raw/{sha}/tokenizer_config.json", token=token)
            tok = fetch_json(f"https://huggingface.co/{repo_id}/raw/{sha}/tokenizer.json", token=token)
            vocab = (tok.get("model") or {}).get("vocab") or {}
            inv = {v: k for k, v in vocab.items()}
            added = {a["id"]: a for a in tok.get("added_tokens") or []}
            t8016 = inv.get(8016)
            entry["raw_tokenizer_audit"] = {
                "status": "verified_from_raw_hf_commit",
                "bos_token": tc.get("bos_token"),
                "eos_token": tc.get("eos_token"),
                "chat_template_has_enable_thinking": "enable_thinking" in str(tc.get("chat_template") or ""),
                "token_8016_vocab_value": t8016,
                "token_8016_added": added.get(8016),
                "token_8016_source": "upstream_hf" if t8016 == "" else "converter_gguf",
                "special_eog_ids_source": "converter_gguf",
            }
        except urllib.error.HTTPError as exc:
            entry["raw_tokenizer_audit"]["http_status"] = exc.code
    return entry


def main() -> None:
    token = os.environ.get("HF_TOKEN") or None
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "token_supplied": bool(token),
        "repos": {r: audit_repo(r, token) for r in REPOS},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    for r, info in report["repos"].items():
        print(f"  {r}: sha={info['commit_sha']} | license={info['license']} | tok_audit={info['raw_tokenizer_audit']['status']}")


if __name__ == "__main__":
    main()
