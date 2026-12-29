from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
TARGET = ROOT / "LLM" / "generator.py"
BACKUP_ROOT = ROOT / "backup" / "gemini_single_model"

MODEL_CHAIN_LINE = re.compile(r"(?m)^MODEL_CHAIN\s*=.*$")


def _validate_source(source: str) -> None:
    required = (
        "LLM_MODEL = resolve_model(",
        "def _try_model(",
        "def generate_answer(",
        "_try_model(model, prompt)",
    )
    missing = [marker for marker in required if marker not in source]
    if missing:
        raise RuntimeError(
            "Struktur LLM/generator.py tidak sesuai dengan versi yang didukung. "
            "Marker tidak ditemukan: " + ", ".join(missing)
        )
    ast.parse(source)


def _is_locked(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MODEL_CHAIN"
            for target in node.targets
        ):
            value = node.value
            return (
                isinstance(value, ast.List)
                and len(value.elts) == 1
                and isinstance(value.elts[0], ast.Name)
                and value.elts[0].id == "LLM_MODEL"
            )
    return False


def transform(source: str) -> str:
    _validate_source(source)
    if _is_locked(source):
        return source

    matches = list(MODEL_CHAIN_LINE.finditer(source))
    if len(matches) != 1:
        raise RuntimeError(
            "Penanda MODEL_CHAIN harus ditemukan tepat satu kali; "
            f"ditemukan {len(matches)} kali. File tidak diubah."
        )

    # Kunci satu-satunya model generator ke LLM_MODEL. Variabel
    # LLM_FALLBACK_MODELS, jika masih ada di .env, sengaja tidak digunakan.
    updated = MODEL_CHAIN_LINE.sub("MODEL_CHAIN = [LLM_MODEL]", source, count=1)

    # Perjelas log agar tidak lagi memberi kesan ada pergantian model.
    updated = updated.replace(
        'f"thinking={_thinking_label(model)} | timeout={TIMEOUT_SECONDS:g}s | "\n'
        '        f"fallback-models={len(MODEL_CHAIN)-1}"',
        'f"thinking={_thinking_label(model)} | timeout={TIMEOUT_SECONDS:g}s | "\n'
        '        "model-lock=ON"',
    )
    updated = updated.replace(
        '"tidak mencoba key lain karena key satu project berbagi kuota. Pindah model."',
        '"tidak mencoba model atau provider lain; model dikunci sesuai LLM_MODEL."',
    )
    updated = updated.replace(
        '"tidak membuang waktu mencoba semua key. Pindah model fallback."',
        '"tidak mencoba model atau provider lain; model tetap dikunci sesuai LLM_MODEL."',
    )
    updated = updated.replace(
        'print(f"[Gemini] Model {model} tidak tersedia; coba model fallback.")',
        'print(f"[Gemini] Model {model} tidak tersedia; fallback model dinonaktifkan.")',
    )
    updated = updated.replace(
        '"""Fast Gemini generator with ENV config, key validation rotation and model failover."""',
        '"""Fixed-model Gemini generator with API-key rotation and no model failover."""',
    )
    updated = updated.replace(
        '"""All configured Gemini models are temporarily unavailable."""',
        '"""The configured Gemini model is unavailable; model fallback is disabled."""',
    )
    updated = updated.replace(
        '"Semua model Gemini pada MODEL_CHAIN sedang tidak tersedia atau gagal."',
        'f"Model Gemini yang dikunci ({LLM_MODEL}) gagal atau tidak tersedia. "\n'
        '        "Perpindahan ke model lain dinonaktifkan. Periksa error Gemini di log di atas."',
    )

    _validate_source(updated)
    if not _is_locked(updated):
        raise RuntimeError("Validasi gagal: MODEL_CHAIN belum terkunci ke LLM_MODEL.")
    return updated


def _backup_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return BACKUP_ROOT / f"LLM__generator.py.{stamp}.bak"


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def check() -> int:
    if not TARGET.is_file():
        print(f"[GAGAL] File tidak ditemukan: {TARGET}")
        return 2
    source = TARGET.read_text(encoding="utf-8")
    try:
        planned = transform(source)
    except Exception as exc:
        print(f"[GAGAL] {exc}")
        return 2

    if planned == source:
        print("[SESUAI] Generator sudah dikunci ke satu model: LLM_MODEL.")
    else:
        print("[SIAP] Akan mengunci MODEL_CHAIN menjadi [LLM_MODEL].")
    print("[INFO] LLM_FALLBACK_MODELS tidak akan digunakan oleh generator.")
    print("[INFO] Rotasi API key Gemini tetap boleh berjalan untuk model yang sama.")
    print("[INFO] Database, embedding, dan retrieval tidak disentuh.")
    return 0


def apply() -> int:
    if not TARGET.is_file():
        print(f"[GAGAL] File tidak ditemukan: {TARGET}")
        return 2
    source = TARGET.read_text(encoding="utf-8")
    try:
        updated = transform(source)
    except Exception as exc:
        print(f"[GAGAL] {exc}")
        print("Tidak ada file yang diubah.")
        return 2

    if updated == source:
        print("[SUDAH SESUAI] Generator sudah menggunakan satu model saja.")
        return 0

    backup = _backup_path()
    try:
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TARGET, backup)
        _write_atomic(TARGET, updated)
        # Verify the exact written file after replacement.
        written = TARGET.read_text(encoding="utf-8")
        _validate_source(written)
        if not _is_locked(written):
            raise RuntimeError("Verifikasi setelah penulisan gagal.")
    except Exception as exc:
        if backup.exists():
            try:
                shutil.copy2(backup, TARGET)
            except Exception as rollback_error:
                print(f"[PERINGATAN] Rollback otomatis gagal: {rollback_error}")
        print(f"[GAGAL] {exc}")
        return 2

    print("[BERHASIL] Gemini generator sekarang terkunci ke satu model.")
    print("[MODEL] Menggunakan nilai LLM_MODEL dari konfigurasi environment.")
    print("[FALLBACK] Pergantian ke model Gemini lain dinonaktifkan.")
    print("[KEY ROTATION] Rotasi API key Gemini tetap aktif untuk model yang sama.")
    print(f"[BACKUP] {backup.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Kunci Gemini generator ke satu model LLM_MODEL tanpa model fallback."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Periksa perubahan tanpa menulis file.")
    mode.add_argument("--apply", action="store_true", help="Terapkan patch dengan backup otomatis.")
    args = parser.parse_args()
    return check() if args.check else apply()


if __name__ == "__main__":
    raise SystemExit(main())
