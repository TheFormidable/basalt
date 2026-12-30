"""Qwen3.5 from a GGUF: every tensor is served from the `gguf` section as it is stored."""
from __future__ import annotations

from pathlib import Path

from . import Arch, gguf_stem, register

APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")


class Qwen35(Arch):
    name = "qwen35"
    side_sections = False
    mmproj_only = True
    projector_type = "qwen3vl_merger"

    def license(self, kv):
        lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return str(kv.get("general.name") or gguf_stem(first_gguf))


register(Qwen35())
