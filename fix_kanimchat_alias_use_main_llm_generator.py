#!/usr/bin/env python3
# Unify alias generation with the application's shared LLM generator.
from __future__ import annotations

import argparse
import ast
import datetime as dt
import shutil
from pathlib import Path


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Blok '{label}' harus ditemukan tepat satu kali; ditemukan {count}."
        )
    return source.replace(old, new, 1)


def patch_generator(source: str) -> str:
    source = replace_once(
        source,
        "def _make_config(model, thinking=True):",
        "def _make_config(model, thinking=True, response_mime_type=None):",
        "_make_config signature",
    )
    source = replace_once(
        source,
        "    return types.GenerateContentConfig(**options)\n",
        "    if response_mime_type:\n"
        "        options[\"response_mime_type\"] = response_mime_type\n"
        "    return types.GenerateContentConfig(**options)\n",
        "_make_config JSON response option",
    )
    source = replace_once(
        source,
        "def _try_model(model, prompt, on_chunk=None):",
        "def _try_model(model, prompt, on_chunk=None, response_mime_type=None):",
        "_try_model signature",
    )
    source = replace_once(
        source,
        "    config = _make_config(model)\n",
        "    config = _make_config(model, response_mime_type=response_mime_type)\n",
        "_try_model initial config",
    )
    source = replace_once(
        source,
        "                    config = _make_config(model, thinking=False)\n",
        "                    config = _make_config(\n"
        "                        model, thinking=False,\n"
        "                        response_mime_type=response_mime_type,\n"
        "                    )\n",
        "_try_model thinking retry config",
    )

    start_marker = "def generate_answer(prompt: str) -> str:\n"
    end_marker = "\ndef generate_answer_stream(\n"
    start = source.find(start_marker)
    end = source.find(end_marker, start + len(start_marker))
    if start < 0 or end < 0:
        raise RuntimeError("Blok generate_answer() tidak ditemukan dengan lengkap.")

    replacement = '''def _generate_with_format(
    prompt: str,
    *,
    response_mime_type: str | None = None,
) -> str:
    # Generate content through the shared model, API version and key policy.
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt kosong atau tidak valid")

    if not KEYS:
        terminal_detail("Kredensial API tersedia", 0)
        terminal_note("Tidak ada GEMINI_API_KEY yang dapat digunakan.", level="error")
        raise LLMUnavailableError(
            "GEMINI_API_KEY belum dikonfigurasi. Tambahkan GEMINI_API_KEY "
            "(dan opsional GEMINI_API_KEY_1 sampai _5) pada environment."
        )

    for index, model in enumerate(MODEL_CHAIN):
        answer = _try_model(
            model,
            prompt,
            response_mime_type=response_mime_type,
        )
        if answer is not None:
            if index:
                terminal_note(f"Jawaban berhasil dibuat menggunakan model {model}.")
            return answer

    raise LLMUnavailableError(
        f"Model Gemini yang dikunci ({LLM_MODEL}) gagal atau tidak tersedia. "
        "Perpindahan ke model lain dinonaktifkan. Periksa error Gemini di log di atas."
    )


def generate_answer(prompt: str) -> str:
    # Normal chatbot response; behavior remains the same.
    return _generate_with_format(prompt)


def generate_json_content(prompt: str) -> str:
    # Structured JSON response using the same shared Gemini policy.
    return _generate_with_format(
        prompt,
        response_mime_type="application/json",
    )
'''
    return source[:start] + replacement + source[end:]


def patch_alias_generator(source: str) -> str:
    source = replace_once(
        source,
        "import json\nimport re\nimport threading\nimport time\n\n"
        "from google import genai\n"
        "from google.genai import types\n\n"
        "import config\n",
        "import json\nimport re\n\n"
        "from LLM.generator import generate_json_content, LLMUnavailableError\n",
        "alias generator imports",
    )

    old_config_start = "API_KEYS = list(dict.fromkeys(\n"
    old_config_end = "MAX_ALIASES = 20\n"
    start = source.find(old_config_start)
    end = source.find(old_config_end, start)
    if start < 0 or end < 0:
        raise RuntimeError("Blok API_KEYS / LLM_MODEL alias tidak ditemukan.")
    end += len(old_config_end)
    source = source[:start] + "BATCH_SIZE = 20\nMAX_ALIASES = 20\n" + source[end:]

    section_start = source.find("# GEMINI CLIENT & RATE LIMITER\n")
    section_end = source.find("# ERROR HANDLING\n", section_start)
    if section_start < 0 or section_end < 0:
        raise RuntimeError("Blok client/rate limiter alias tidak ditemukan.")
    source = (
        source[:section_start]
        + "# GEMINI REQUEST POLICY\n"
          "# Client, API version, model, key rotation and retries are delegated\n"
          "# to LLM.generator so chatbot and alias generation share one policy.\n\n\n"
        + source[section_end:]
    )

    request_start_marker = "def _generate_content_with_failover(prompt):\n"
    request_end_marker = "\n\n# ============================================================\n# ALIAS CLEANING"
    request_start = source.find(request_start_marker)
    request_end = source.find(request_end_marker, request_start)
    if request_start < 0 or request_end < 0:
        raise RuntimeError("Fungsi _generate_content_with_failover() tidak ditemukan.")

    wrapper = '''def _generate_content_with_failover(prompt):
    # Use exactly the same model, API version and API-key policy as chat.
    try:
        response_text = generate_json_content(prompt)
        return _clean_json_response(response_text)
    except LLMUnavailableError as error:
        print(f"[ALIAS] Generator LLM utama tidak tersedia: {error}")
        return None
    except Exception as error:
        print(f"[ALIAS] Gagal menghasilkan alias: {type(error).__name__}: {error}")
        return None
'''
    return source[:request_start] + wrapper + source[request_end:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".", help="Root folder proyek KanimChat")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    generator_path = project / "LLM" / "generator.py"
    alias_path = project / "database" / "alias_generator.py"

    print("KANIMCHAT — UNIFY ALIAS WITH MAIN LLM GENERATOR")
    print(f"Project  : {project}")
    print(f"Generator: {generator_path}")
    print(f"Alias    : {alias_path}")

    if not generator_path.is_file() or not alias_path.is_file():
        print("[FAIL] Salah satu file target tidak ditemukan. Tidak ada perubahan.")
        return 2

    generator_source = generator_path.read_text(encoding="utf-8-sig")
    alias_source = alias_path.read_text(encoding="utf-8-sig")

    if (
        "def generate_json_content(prompt: str) -> str:" in generator_source
        and "from LLM.generator import generate_json_content, LLMUnavailableError" in alias_source
        and "genai.Client" not in alias_source
    ):
        ast.parse(generator_source, filename=str(generator_path))
        ast.parse(alias_source, filename=str(alias_path))
        print("[OK] Integrasi alias sudah memakai LLM.generator.")
        print("[PASS] Kedua file memiliki sintaks Python valid.")
        return 0

    try:
        new_generator = patch_generator(generator_source)
        new_alias = patch_alias_generator(alias_source)
        ast.parse(new_generator, filename=str(generator_path))
        ast.parse(new_alias, filename=str(alias_path))
    except Exception as exc:
        print(f"[FAIL] Pemeriksaan awal: {type(exc).__name__}: {exc}")
        print("[INFO] Tidak ada file yang diubah.")
        return 3

    backup_root = project.parent / (
        f"{project.name}_SafetyBackup_UnifiedLLM_"
        f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    backup_root.mkdir(parents=True, exist_ok=False)
    backup_generator = backup_root / "LLM" / "generator.py"
    backup_alias = backup_root / "database" / "alias_generator.py"
    backup_generator.parent.mkdir(parents=True, exist_ok=True)
    backup_alias.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(generator_path, backup_generator)
    shutil.copy2(alias_path, backup_alias)

    try:
        generator_path.write_text(new_generator, encoding="utf-8")
        alias_path.write_text(new_alias, encoding="utf-8")

        written_generator = generator_path.read_text(encoding="utf-8")
        written_alias = alias_path.read_text(encoding="utf-8")
        ast.parse(written_generator, filename=str(generator_path))
        ast.parse(written_alias, filename=str(alias_path))

        checks = {
            "JSON public function": "def generate_json_content(prompt: str) -> str:" in written_generator,
            "API version remains shared": 'API_VERSION = (os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta") or "v1beta").strip()' in written_generator,
            "alias imports shared generator": "from LLM.generator import generate_json_content, LLMUnavailableError" in written_alias,
            "no private alias SDK client": "genai.Client" not in written_alias,
            "no separate alias model": "LLM_MODEL = config.LLM_MODEL" not in written_alias,
        }
        failed = [label for label, ok in checks.items() if not ok]
        if failed:
            raise RuntimeError("Post-write check gagal: " + ", ".join(failed))
    except Exception as exc:
        shutil.copy2(backup_generator, generator_path)
        shutil.copy2(backup_alias, alias_path)
        print(f"[FAIL] Post-write check: {type(exc).__name__}: {exc}")
        print("[INFO] Kedua file dipulihkan dari backup.")
        print(f"Backup: {backup_root}")
        return 4

    print("[PASS] Alias memakai model dari LLM.generator (LLM_MODEL).")
    print("[PASS] Alias memakai API_VERSION yang sama (default v1beta).")
    print("[PASS] Alias memakai seluruh API key dan rotasi dari generator utama.")
    print("[PASS] Mode JSON ditambahkan tanpa mengubah generate_answer() normal.")
    print("[PASS] Kedua file lolos pemeriksaan sintaks Python.")
    print(f"Backup: {backup_root}")
    print("[INFO] Tidak ada perubahan .env, database, atau embedding.")
    print()
    print("Verifikasi setelah patch:")
    print("python -m py_compile .\\LLM\\generator.py .\\database\\alias_generator.py")
    print("python -c \"from LLM.generator import LLM_MODEL, API_VERSION, KEYS; "
          "print('Model:', LLM_MODEL); print('API version:', API_VERSION); "
          "print('API keys:', len(KEYS))\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
