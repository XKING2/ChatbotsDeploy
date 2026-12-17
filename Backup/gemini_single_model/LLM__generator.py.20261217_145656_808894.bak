"""Fast Gemini generator with ENV config, key validation rotation and model failover."""
import os
import threading
import time
from datetime import datetime, timedelta

from dotenv import load_dotenv
from google import genai
from google.genai import types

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


# Request batch berisi context cukup panjang; 15 detik terlalu agresif.
TIMEOUT_SECONDS = max(60.0, _env_float("LLM_TIMEOUT_SECONDS", 60))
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
MODEL_CHAIN = list(dict.fromkeys([LLM_MODEL, *(resolve_model(x) for x in _fallback_models)]))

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
    print("[Gemini] PERINGATAN: GEMINI_API_KEY tidak ditemukan pada environment. "
          "Tambahkan GEMINI_API_KEY di Railway → service Flask → Variables.")

_http = types.HttpOptions(
    api_version=API_VERSION,
    timeout=int(TIMEOUT_SECONDS * 1000),
)
CLIENTS = {name: genai.Client(api_key=key, http_options=_http) for name, key in KEYS}
print(f"[Gemini] API version={API_VERSION}")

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
    """All configured Gemini models are temporarily unavailable."""


def _thinking_level_for_model(model):
    """Resolve thinking level per model; the observed 3.8 fallback rejects MINIMAL."""
    if model in MODEL_THINKING_LEVELS:
        return MODEL_THINKING_LEVELS[model]
    # Model fallback ini secara eksplisit menolak thinking_level=MINIMAL pada log pengguna.
    if model == "gemini-3.8-flash":
        return None
    return THINKING_LEVEL


def _make_config(model, thinking=True):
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
            print(f"[Gemini] Thinking config tidak didukung SDK: {exc}")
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


def _try_model(model, prompt):
    """Try a key; rotate further only for key-auth errors, not shared 503/429."""
    config = _make_config(model)
    thinking = True
    excluded = set()
    last_error = None
    max_attempts = MAX_KEY_ATTEMPTS

    print(
        f"[Gemini] model={model} | prompt={len(prompt):,} karakter | "
        f"thinking={_thinking_label(model)} | timeout={TIMEOUT_SECONDS:g}s | "
        f"fallback-models={len(MODEL_CHAIN)-1}"
    )

    for attempt in range(1, max_attempts + 1):
        key_name = _pick_key(model, excluded)
        if key_name is None:
            break
        excluded.add(key_name)
        while True:
            try:
                print(f"[Gemini] {key_name} call {attempt}/{max_attempts} untuk {model}")
                started = time.perf_counter()
                response = CLIENTS[key_name].models.generate_content(
                    model=model, contents=prompt, config=config
                )
                answer = getattr(response, "text", None)
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError("Gemini mengembalikan jawaban kosong")
                elapsed = time.perf_counter() - started
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    print(
                        "[Gemini] Selesai %.2fs | input=%s output=%s thoughts=%s" % (
                            elapsed,
                            getattr(usage, "prompt_token_count", None),
                            getattr(usage, "candidates_token_count", None),
                            getattr(usage, "thoughts_token_count", None),
                        )
                    )
                else:
                    print(f"[Gemini] Selesai dalam {elapsed:.2f} detik")
                with _lock:
                    LAST_CALL.update({"model": model, "key": key_name})
                return answer.strip()

            except Exception as error:
                last_error = error
                print(f"[Gemini] ERROR {key_name}: {type(error).__name__}: {str(error)[:220]}")

                if thinking and _is_thinking_rejected(error):
                    thinking = False
                    config = _make_config(model, thinking=False)
                    print("[Gemini] Ulang satu kali tanpa thinking config")
                    continue

                if _is_invalid_key(error):
                    with _lock:
                        _dead_keys.add(key_name)
                    print(f"[Gemini] {key_name} ditolak; pindah key karena error autentikasi")
                    break

                if _is_quota(error):
                    cooldown = _next_daily_reset_seconds() if _is_daily_quota(error) else RATE_LIMIT_COOLDOWN
                    _mark(key_name, model, cooldown)
                    print(
                        f"[Gemini] Kuota/rate limit pada model {model}; "
                        "tidak mencoba key lain karena key satu project berbagi kuota. Pindah model."
                    )
                    return None

                if _is_transient(error):
                    _mark(key_name, model, TRANSIENT_COOLDOWN)
                    print(
                        f"[Gemini] Server Gemini sedang sibuk/timeout pada {model}; "
                        "tidak membuang waktu mencoba semua key. Pindah model fallback."
                    )
                    return None

                # Model tak tersedia/retired: fallback mungkin masih berfungsi.
                msg = str(error).lower()
                if _error_code(error) == 404 or "model not found" in msg or "model is not found" in msg:
                    print(f"[Gemini] Model {model} tidak tersedia; coba model fallback.")
                    return None
                raise

    if last_error:
        print(f"[Gemini] {model} gagal; key autentikasi yang tersisa sudah dicoba.")
    return None


def generate_answer(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt kosong atau tidak valid")

    # Validasi saat benar-benar membutuhkan LLM, bukan ketika modul di-import.
    # Ini memungkinkan makeadmin.py mengimpor app.py tanpa harus memanggil Gemini.
    if not KEYS:
        raise LLMUnavailableError(
            "GEMINI_API_KEY belum dikonfigurasi. Tambahkan GEMINI_API_KEY "
            "(dan opsional GEMINI_API_KEY_1 sampai _5) pada Railway Variables "
            "untuk service Flask, atau isi di file .env saat development lokal."
        )

    for index, model in enumerate(MODEL_CHAIN):
        answer = _try_model(model, prompt)
        if answer is not None:
            if index:
                print(f"[Gemini] Berhasil memakai model fallback: {model}")
            return answer

    raise LLMUnavailableError(
        "Semua model Gemini pada MODEL_CHAIN sedang tidak tersedia atau gagal."
    )
