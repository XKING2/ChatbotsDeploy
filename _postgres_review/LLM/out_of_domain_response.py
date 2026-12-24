"""Build natural, single-language responses for out-of-domain questions.

This module does not call the LLM and never tries to answer the out-of-domain
request. It only acknowledges the topic the user asked about and explains the
immigration-only scope of the chatbot.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


_LANGUAGE_CODES = {
    "id": "id",
    "en": "en",
    "ja": "ja",
    "zh": "zh",
    "ru": "ru",
}

_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

_ID_WORDS = {
    "apa", "bagaimana", "gimana", "cara", "perbaiki", "memperbaiki",
    "tolong", "bantu", "saya", "bisa", "apakah", "kenapa", "mengapa",
    "yang", "untuk", "dengan", "ini", "itu", "tidak", "mohon", "dan",
    "di", "ke", "dari", "buat", "pasang", "memasang", "berapa",
}
_EN_WORDS = {
    "how", "what", "why", "where", "when", "who", "can", "could",
    "do", "does", "is", "are", "the", "a", "an", "my", "your",
    "please", "help", "fix", "repair", "install", "build", "make",
    "with", "for", "to", "i", "me", "you",
}


@lru_cache(maxsize=1)
def _get_lingua_detector():
    """Create one lazy detector for the five languages supported by the bot."""
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        return None, {}

    languages = (
        Language.INDONESIAN,
        Language.ENGLISH,
        Language.JAPANESE,
        Language.CHINESE,
        Language.RUSSIAN,
    )
    try:
        detector = LanguageDetectorBuilder.from_languages(*languages).build()
    except (AttributeError, TypeError, ValueError):
        return None, {}

    language_map = {
        Language.INDONESIAN: "id",
        Language.ENGLISH: "en",
        Language.JAPANESE: "ja",
        Language.CHINESE: "zh",
        Language.RUSSIAN: "ru",
    }
    return detector, language_map


def detect_question_language(question: str) -> str:
    """Detect Indonesian, English, Japanese, Chinese, or Russian.

    Script-based detection handles Japanese, Chinese, and Russian reliably.
    Lingua distinguishes Indonesian from English; a small lexical fallback is
    retained so unit tests and minimal deployments still work without Lingua.
    """
    text = unicodedata.normalize("NFKC", str(question or "")).strip()
    if not text:
        return "id"

    if _KANA_RE.search(text):
        return "ja"
    if _CYRILLIC_RE.search(text):
        return "ru"
    if _CJK_RE.search(text):
        return "zh"

    words = {word.casefold() for word in _WORD_RE.findall(text)}
    id_hits = len(words & _ID_WORDS)
    en_hits = len(words & _EN_WORDS)
    if id_hits >= 2 and id_hits > en_hits:
        return "id"
    if en_hits >= 2 and en_hits > id_hits:
        return "en"

    detector, language_map = _get_lingua_detector()
    if detector is not None:
        try:
            detected = detector.detect_language_of(text)
            code = language_map.get(detected)
            if code:
                return code
        except (RuntimeError, ValueError):
            pass

    if id_hits > en_hits:
        return "id"
    # English is the documented fallback for languages outside the chatbot's
    # five supported response languages.
    return "en"


def _strip_question_prefix(question: str, language: str) -> str:
    """Remove common question/opening words while retaining the requested topic."""
    patterns = {
        "id": (
            r"^(?:mohon\s+)?(?:tolong\s+)?(?:bantu(?:kan)?\s+(?:saya\s+)?)?",
            r"^(?:bisa(?:kah)?\s+)?(?:saya\s+)?(?:minta\s+)?",
            r"^(?:bagaimana|gimana|gmn)\s+(?:cara\s+)?",
            r"^cara\s+",
            r"^(?:apa\s+itu|apakah|apa|kenapa|mengapa|berapa|dimana|di\s+mana)\s+",
            r"^(?:jelaskan|terangkan)\s+",
        ),
        "en": (
            r"^(?:please\s+)?(?:could\s+you\s+tell\s+me\s+|can\s+you\s+tell\s+me\s+)",
            r"^(?:how\s+can\s+i|how\s+do\s+i|how\s+to)\s+",
            r"^(?:what\s+is|what\s+are|why\s+is|why\s+are)\s+",
            r"^(?:can\s+you|could\s+you|please|tell\s+me\s+about)\s+",
        ),
        "zh": (
            r"^(?:请问|请|如何|怎么才能|怎样才能|怎么|怎样|什么是|什么叫)\s*",
        ),
        "ja": (
            r"^(?:すみません、?|教えてください、?|どうやって|どのように|どうすれば)\s*",
        ),
        "ru": (
            r"^(?:пожалуйста,?\s*)?(?:подскажите,?\s*)?(?:как\s+мне\s+|как\s+)",
            r"^(?:что такое|почему)\s+",
        ),
    }

    topic = question
    # Remove layered openings such as "Tolong, bagaimana cara ..." without
    # accidentally dropping the actual topic from the user's question.
    while True:
        changed = False
        for pattern in patterns.get(language, ()):
            updated = re.sub(
                pattern, "", topic, count=1, flags=re.IGNORECASE
            ).strip()
            if updated != topic:
                topic = updated
                changed = True
                break
        if not changed:
            break

    if language == "ja":
        topic = re.sub(
            r"(?:には)?どうすれば(?:いい|よい)ですか$",
            "",
            topic,
        ).strip()
    return topic.strip(" \t\r\n。、，,.!?！？:：;；")


def _make_topic_label(topic: str, language: str) -> str:
    """Turn common verb-led fragments into concise topic labels."""
    if not topic:
        return ""

    if language == "id":
        topic = re.sub(
            r"^(?:perbaiki|memperbaiki|repair)\s+",
            "perbaikan ",
            topic,
            flags=re.IGNORECASE,
        )
        topic = re.sub(
            r"^(?:pasang|memasang|install)\s+",
            "pemasangan ",
            topic,
            flags=re.IGNORECASE,
        )
        topic = re.sub(r"^buat\s+", "pembuatan ", topic, flags=re.IGNORECASE)
    elif language == "en":
        topic = re.sub(
            r"^(?:fix|repair)\s+(?:(?:a|an|the)\s+)?(.+)$",
            r"\1 repair",
            topic,
            flags=re.IGNORECASE,
        )
        topic = re.sub(
            r"^install\s+(?:(?:a|an|the)\s+)?(.+)$",
            r"\1 installation",
            topic,
            flags=re.IGNORECASE,
        )

    topic = re.sub(r"\s+", " ", topic).strip()
    # The topic is displayed as data only, never sent to a model. Bound its
    # length and remove Markdown/control characters to keep the reply readable.
    topic = re.sub(r"[\x00-\x1f\x7f]", " ", topic)
    topic = re.sub(r"[*_`<>]", "", topic)
    topic = re.sub(r"\s+", " ", topic).strip(" \t\r\n\"'“”‘’")
    if len(topic) > 88:
        topic = topic[:85].rstrip() + "..."
    return topic


def build_out_of_domain_response(question: str) -> str:
    """Return a natural scope explanation in the language used by the user.

    No LLM call is made. The response names the user's topic when it can be
    extracted, but never provides instructions or facts about that topic.
    """
    language = detect_question_language(question)
    normalized = unicodedata.normalize("NFKC", str(question or ""))
    normalized = re.sub(r"\s+", " ", normalized).strip()
    topic = _make_topic_label(
        _strip_question_prefix(normalized, language),
        language,
    )

    if language == "id":
        if topic:
            return (
                f"Maaf, informasi tentang {topic} tidak termasuk dalam basis "
                "pengetahuan layanan keimigrasian saya. Chatbot ini dirancang "
                "khusus untuk membantu pertanyaan seputar layanan imigrasi, "
                "jadi saya belum dapat membantu pertanyaan umum di luar bidang tersebut."
            )
        return (
            "Maaf, pertanyaan tersebut berada di luar cakupan layanan saya. "
            "Chatbot ini dirancang khusus untuk membantu informasi layanan keimigrasian."
        )

    if language == "ja":
        if topic:
            return (
                f"申し訳ありませんが、「{topic}」に関する情報は、このチャットボットの"
                "入国管理サービス向け知識ベースの対象外です。このチャットボットは"
                "入国管理サービスに関する情報案内に特化しているため、一般的な質問には対応していません。"
            )
        return (
            "申し訳ありませんが、その質問は対応範囲外です。このチャットボットは"
            "入国管理サービスに関する情報案内に特化しています。"
        )

    if language == "zh":
        if topic:
            return (
                f"抱歉，关于“{topic}”的信息不属于本聊天机器人的移民服务知识库范围。"
                "本助手专门提供移民服务相关信息，因此无法处理这一范围之外的一般性问题。"
            )
        return (
            "抱歉，这个问题超出了本助手的服务范围。本助手专门提供移民服务相关信息。"
        )

    if language == "ru":
        if topic:
            return (
                f"Извините, информация по теме «{topic}» не входит в базу знаний этого чат-бота. "
                "Он предназначен специально для предоставления сведений об иммиграционных "
                "услугах и не отвечает на общие вопросы вне этой области."
            )
        return (
            "Извините, этот вопрос выходит за рамки возможностей чат-бота. "
            "Он предназначен специально для предоставления информации об иммиграционных услугах."
        )

    if topic:
        return (
            f"Sorry, information about {topic} is outside this chatbot's "
            "immigration-service knowledge base. This assistant is designed "
            "specifically to help with immigration-related services, so it cannot "
            "answer general questions outside that scope."
        )
    return (
        "Sorry, that question is outside this chatbot's scope. This assistant is "
        "designed specifically to provide information about immigration services."
    )


__all__ = ["build_out_of_domain_response", "detect_question_language"]
