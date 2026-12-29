"""Fixed-model Gemini generator with API-key rotation and no model failover."""
import os
import threading
import time
from datetime import datetime, timedelta

from dotenv import load_dotenv
from google import genai
from google.genai import types
from util.terminal_report import terminal_debug, terminal_detail, terminal_note

# Railway sudah menyuntikkan Variables ke os.environ. Jangan biarkan .env lokal
# yang ikut ter-deploy menimpa nilai Variables dari Railway.
load_dotenv(override=False)

RATE_LIMIT_COOLDOWN = 65
DAILY_FALLBACK_COOLDOWN = 6 * 3600


def _env_int(name, default):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return int(default)
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} harus berupa bilangan bulat.") from exc


def _env_float(name, default):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} harus berupa angka.") from exc


# Timeout per percobaan. 60 detik x percobaan ulang terasa "hang"; 45 detik cukup untuk
# prompt ~8-10 ribu token. Bisa diubah lewat LLM_TIMEOUT_SECONDS di .env.
TIMEOUT_SECONDS = max(20.0, _env_float("LLM_TIMEOUT_SECONDS", 45))
# Error 503/504/timeout dari Gemini biasanya sementara: coba ulang pada model & key yang sama.
TRANSIENT_RETRIES = max(0, _env_int("LLM_TRANSIENT_RETRIES", 1))
TRANSIENT_RETRY_DELAY = max(0.0, _env_float("LLM_TRANSIENT_RETRY_DELAY", 3))
# google-genai >= 3.0 defaults Gemini Developer API to v1. Some preview models
# (including gemini-3-flash-preview) are only exposed on v1beta.
API_VERSION = (os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta") or "v1beta").strip()
TRANSIENT_COOLDOWN = max(0.0, _env_float("LLM_TRANSIENT_COOLDOWN", 8))
MAX_OUTPUT_TOKENS = max(4096, _env_int("LLM_MAX_OUTPUT_TOKENS", 4096))
THINKING_LEVEL = os.getenv("LLM_THINKING_LEVEL", "minimal").strip().lower()
THINKING_LEVEL = None if THINKING_LEVEL in {"", "off", "none", "disabled", "false", "0"} else THINKING_LEVEL

# Override per model, contoh: gemini-3.6-flash:minimal,gemini-3.8-flash:off.
def _load_model_thinking_levels():
    raw = os.getenv("LLM_THINKING_LEVELS", "").strip()
    result = {}
    for entry in raw.split(","):
        if not entry.strip():
            continue
        if ":" not in entry:
            raise ValueError("LLM_THINKING_LEVELS harus berbentuk model:level, dipisahkan koma.")
        model_name, level = entry.split(":", 1)
        model_name = model_name.strip().lower()
        level = level.strip().lower()
        result[model_name] = None if level in {"", "off", "none", "disabled", "false", "0"} else level
    return result

MODEL_THINKING_LEVELS = _load_model_thinking_levels()
THINKING_BUDGET = _env_int("LLM_THINKING_BUDGET", -1)
_TEMPERATURE = os.getenv("LLM_TEMPERATURE", "").strip()

MODELS = {
    "gemini-2.5-flash": {"family": "2.5", "aliases": ("2.5-flash",)},
    "gemini-3-flash-preview": {"family": "3", "aliases": ("3-flash",)},
    "gemini-3.5-flash": {"family": "3", "aliases": ()},
    "gemini-3.5-flash-lite": {"family": "3", "aliases": ("3.5-flash-lite",)},
    "gemini-3.6-flash": {"family": "3", "aliases": ("3.6-flash",)},
    "gemini-3.7-flash": {"family": "3", "aliases": ("3.7-flash",)},
    "gemini-3.8-flash": {"family": "3", "aliases": ("3.8-flash",)},
}
_ALIASES = {
    alias: name
    for name, info in MODELS.items()
    for alias in (name, *info["aliases"])
}


def resolve_model(value):
    key = str(value or "").strip().strip("'\"").lower()
    if key.startswith("models/"):
        key = key[7:]
    if key in _ALIASES:
        return _ALIASES[key]
    if key.startswith("gemini-"):
        MODELS[key] = {"family": "2.5" if key.startswith("gemini-2") else "3", "aliases": ()}
        return key
    raise ValueError(f"Nama model tidak valid: {value!r}")


LLM_MODEL = resolve_model(os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"))
_fallback_raw = os.getenv("LLM_FALLBACK_MODELS")
if _fallback_raw is None:
    _fallback_raw = "gemini-3.8-flash"
_fallback_models = [x.strip() for x in _fallback_raw.split(",") if x.strip()]
MODEL_CHAIN = [LLM_MODEL]

KEY_NAMES = (
    "GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3", "GEMINI_API_KEY_4", "GEMINI_API_KEY_5",
)
KEYS = []
_seen = set()
for _name in KEY_NAMES:
    _value = (os.getenv(_name) or "").strip()
    if _value and _value not in _seen:
        KEYS.append((_name, _value))
        _seen.add(_value)
if not KEYS:
    terminal_note(
        "Kunci akses layanan AI belum dikonfigurasi. Periksa GEMINI_API_KEY pada environment.",
        level="warning",
    )

_http = types.HttpOptions(
    api_version=API_VERSION,
    timeout=int(TIMEOUT_SECONDS * 1000),
)
CLIENTS = {name: genai.Client(api_key=key, http_options=_http) for name, key in KEYS}

try:
    MAX_KEY_ATTEMPTS = max(1, min(len(KEYS), _env_int("LLM_MAX_KEY_ATTEMPTS", len(KEYS))))
except ValueError:
    raise

_lock = threading.Lock()
_key_cursor = 0
_dead_keys = set()
_cooldown = {}
LAST_CALL = {}


class LLMUnavailableError(RuntimeError):
    """The configured Gemini model is unavailable; model fallback is disabled."""


def _thinking_level_for_model(model):
    """Resolve thinking level per model; the observed 3.8 fallback rejects MINIMAL."""
    if model in MODEL_THINKING_LEVELS:
        return MODEL_THINKING_LEVELS[model]
    # Model fallback ini secara eksplisit menolak thinking_level=MINIMAL pada log pengguna.
    if model == "gemini-3.8-flash":
        return None
    return THINKING_LEVEL


def _make_config(model, thinking=True, response_mime_type=None):
    options = {
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    if _TEMPERATURE:
        options["temperature"] = _env_float("LLM_TEMPERATURE", 0.2)
    elif MODELS[model]["family"] == "2.5":
        options["temperature"] = 0.2

    if thinking:
        try:
            if MODELS[model]["family"] == "3":
                level = _thinking_level_for_model(model)
                if level:
                    options["thinking_config"] = types.ThinkingConfig(thinking_level=level)
            elif THINKING_BUDGET >= 0:
                options["thinking_config"] = types.ThinkingConfig(thinking_budget=THINKING_BUDGET)
        except Exception as exc:
            terminal_debug("Thinking config tidak didukung SDK", f"{type(exc).__name__}: {exc}")
    if response_mime_type:
        options["response_mime_type"] = response_mime_type
    return types.GenerateContentConfig(**options)


def _thinking_label(model):
    if MODELS[model]["family"] == "3":
        return _thinking_level_for_model(model) or "off/default"
    return f"budget={THINKING_BUDGET}" if THINKING_BUDGET >= 0 else "default"


def _error_code(error):
    for attr in ("code", "status_code"):
        try:
            value = getattr(error, attr, None)
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    return None


def _has(error, *terms):
    message = str(error).upper()
    return any(term in message for term in terms)


def _is_invalid_key(error):
    return _error_code(error) in (401, 403) or _has(
        error, "API_KEY_INVALID", "INVALID API KEY", "API KEY NOT VALID",
        "UNAUTHENTICATED", "PERMISSION_DENIED", "API KEY EXPIRED",
    )


def _is_quota(error):
    return _error_code(error) == 429 or _has(error, "RESOURCE_EXHAUSTED", "QUOTA", "TOO MANY REQUESTS")


def _is_daily_quota(error):
    return _has(error, "PERDAY", "PER_DAY", "PER DAY", "DAILY")


def _is_transient(error):
    return _error_code(error) in (408, 500, 502, 503, 504) or _has(
        error, "UNAVAILABLE", "INTERNAL", "TIMEOUT", "TIMED OUT",
        "DEADLINE_EXCEEDED", "CONNECTION RESET", "CONNECTION ERROR",
    )


def _is_thinking_rejected(error):
    return "thinking" in str(error).lower() and any(
        term in str(error).lower() for term in ("unsupported", "not supported", "invalid")
    )


def _next_daily_reset_seconds():
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("America/Los_Angeles"))
        reset = (now + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
        return max(60, (reset - now).total_seconds())
    except Exception:
        return DAILY_FALLBACK_COOLDOWN


def _pick_key(model, excluded):
    global _key_cursor
    now = time.time()
    with _lock:
        for offset in range(len(KEYS)):
            index = (_key_cursor + offset) % len(KEYS)
            name, _secret = KEYS[index]
            if name in excluded or name in _dead_keys:
                continue
            if _cooldown.get((name, model), 0) <= now:
                _key_cursor = (index + 1) % len(KEYS)
                return name
    return None


def _mark(name, model, seconds):
    with _lock:
        _cooldown[(name, model)] = time.time() + max(0.0, float(seconds))


def _try_model(model, prompt, on_chunk=None, response_mime_type=None):
    """Try a key; rotate further only for key-auth errors, not shared 503/429."""
    config = _make_config(model, response_mime_type=response_mime_type)
    thinking = True
    excluded = set()
    last_error = None
    max_attempts = MAX_KEY_ATTEMPTS

    terminal_note(
        f"Menggunakan model {model}. Permintaan dikirim dengan batas waktu "
        f"{TIMEOUT_SECONDS:g} detik."
    )
    terminal_detail("Model AI yang dikonfigurasi", model)
    terminal_detail("Kredensial API tersedia", len(KEYS))
    terminal_detail("Batas waktu per request", f"{TIMEOUT_SECONDS:g} detik")
    terminal_detail("Maksimum percobaan kredensial", max_attempts)
    terminal_debug("Mode pemrosesan AI", _thinking_label(model))
    terminal_debug("Ukuran instruksi", f"{len(prompt):,} karakter")

    for attempt in range(1, max_attempts + 1):
        key_name = _pick_key(model, excluded)
        if key_name is None:
            break
        excluded.add(key_name)
        transient_tries = 0
        while True:
            try:
                terminal_note(
                    f"Menghubungi layanan AI (percobaan {attempt} dari {max_attempts})."
                )
                started = time.perf_counter()
                if on_chunk is None:
                    response = CLIENTS[key_name].models.generate_content(
                        model=model, contents=prompt, config=config
                    )
                    answer = getattr(response, "text", None)
                    usage = getattr(response, "usage_metadata", None)
                else:
                    # Jalur streaming untuk evaluasi batch: potongan teks diteruskan
                    # ke callback saat diterima agar waktu selesai tiap item terukur.
                    streamed_parts = []
                    usage = None
                    response = None
                    # Sinyal None mereset pengukuran jika SDK harus retry stream
                    # di dalam _try_model (misalnya transient error di tengah stream).
                    on_chunk(None)
                    stream = CLIENTS[key_name].models.generate_content_stream(
                        model=model, contents=prompt, config=config
                    )
                    for chunk in stream:
                        response = chunk
                        chunk_text = getattr(chunk, "text", None)
                        if isinstance(chunk_text, str) and chunk_text:
                            streamed_parts.append(chunk_text)
                            on_chunk(chunk_text)
                        chunk_usage = getattr(chunk, "usage_metadata", None)
                        if chunk_usage is not None:
                            usage = chunk_usage
                    answer = "".join(streamed_parts)

                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError("Gemini mengembalikan jawaban kosong")
                elapsed = time.perf_counter() - started
                terminal_note(f"Layanan AI selesai memproses permintaan dalam {elapsed:.2f} detik.")
                terminal_detail("Model yang menghasilkan jawaban", model)
                terminal_detail("Kredensial yang berhasil digunakan", key_name)
                terminal_detail("Waktu respons Gemini", f"{elapsed:.2f} detik")
                if usage:
                    terminal_detail(
                        "Token prompt / jawaban",
                        f"{getattr(usage, 'prompt_token_count', '-')} / "
                        f"{getattr(usage, 'candidates_token_count', '-')}",
                    )
                    terminal_debug(
                        "Token thinking",
                        getattr(usage, "thoughts_token_count", None),
                    )
                with _lock:
                    LAST_CALL.update({"model": model, "key": key_name})
                return answer.strip()

            except Exception as error:
                last_error = error
                terminal_note(
                    f"Layanan AI mengembalikan kendala: {type(error).__name__}.",
                    level="warning",
                )

                if thinking and _is_thinking_rejected(error):
                    thinking = False
                    config = _make_config(
                        model, thinking=False,
                        response_mime_type=response_mime_type,
                    )
                    terminal_note(
                        "Pengaturan pemrosesan lanjutan tidak didukung; sistem mencoba ulang dengan pengaturan standar.",
                        level="warning",
                    )
                    continue

                if _is_invalid_key(error):
                    with _lock:
                        _dead_keys.add(key_name)
                    terminal_note(
                        "Kredensial layanan AI ditolak. Sistem mencoba kredensial lain yang tersedia.",
                        level="warning",
                    )
                    break

                if _is_quota(error):
                    cooldown = _next_daily_reset_seconds() if _is_daily_quota(error) else RATE_LIMIT_COOLDOWN
                    _mark(key_name, model, cooldown)
                    terminal_note(
                        "Batas penggunaan layanan AI tercapai. Sistem tidak berpindah model atau penyedia layanan.",
                        level="warning",
                    )
                    return None

                if _is_transient(error):
                    transient_tries += 1
                    if transient_tries <= TRANSIENT_RETRIES:
                        wait = TRANSIENT_RETRY_DELAY * transient_tries
                        terminal_note(
                            f"Server AI sedang sibuk. Sistem mencoba ulang dalam {wait:g} detik "
                            f"(percobaan ulang {transient_tries}/{TRANSIENT_RETRIES}).",
                            level="warning",
                        )
                        time.sleep(wait)
                        continue
                    _mark(key_name, model, TRANSIENT_COOLDOWN)
                    terminal_note(
                        "Server AI sedang sibuk atau melewati batas waktu. "
                        "Model yang dikonfigurasi tetap dipertahankan.",
                        level="warning",
                    )
                    return None

                # Model tak tersedia/retired: fallback mungkin masih berfungsi.
                msg = str(error).lower()
                if _error_code(error) == 404 or "model not found" in msg or "model is not found" in msg:
                    terminal_note(
                        f"Model AI {model} tidak tersedia. Perpindahan ke model lain dinonaktifkan.",
                        level="error",
                    )
                    return None
                raise

    if last_error:
        terminal_note(
            "Semua kredensial yang tersedia untuk model AI ini sudah dicoba.",
            level="error",
        )
    return None


def _generate_with_format(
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

def generate_answer_stream(
    prompt: str,
    on_chunk=None,
) -> str:
    """Generate jawaban melalui streaming, tetap memakai model/key policy yang sama.

    on_chunk menerima delta teks sesegera mungkin setelah SDK menerimanya.
    Fungsi generate_answer() non-streaming yang dipakai aplikasi tetap tidak berubah.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt kosong atau tidak valid")

    if not KEYS:
        terminal_detail("Kredensial API tersedia", 0)
        terminal_note("Tidak ada GEMINI_API_KEY yang dapat digunakan.", level="error")
        raise LLMUnavailableError(
            "GEMINI_API_KEY belum dikonfigurasi. Tambahkan GEMINI_API_KEY "
            "(dan opsional GEMINI_API_KEY_1 sampai _5) pada environment."
        )

    callback = on_chunk or (lambda _chunk: None)
    for index, model in enumerate(MODEL_CHAIN):
        answer = _try_model(model, prompt, on_chunk=callback)
        if answer is not None:
            if index:
                terminal_note(f"Jawaban streaming berhasil dibuat menggunakan model {model}.")
            return answer

    raise LLMUnavailableError(
        f"Model Gemini yang dikunci ({LLM_MODEL}) gagal atau tidak tersedia. "
        "Perpindahan ke model lain dinonaktifkan. Periksa error Gemini di log di atas."
    )