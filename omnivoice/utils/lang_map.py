"""Language name to ISO 639-3 / ISO 639-1 code mapping."""

LANG_NAME_TO_ID = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "filipino": "fil",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "khmer": "km",
    "korean": "ko",
    "lao": "lo",
    "malay": "ms",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

LANG_NAMES = set(LANG_NAME_TO_ID.keys())
LANG_IDS = set(LANG_NAME_TO_ID.values())

_TITLE_EXCEPTIONS = {}


def lang_display_name(name: str) -> str:
    return _TITLE_EXCEPTIONS.get(name, name.title())


_ALL_LANGUAGES = ["Auto", "Vietnamese", "English"] + sorted(
    lang_display_name(n) for n in LANG_NAMES if n not in ("vietnamese", "english")
)
