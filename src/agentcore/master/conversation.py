"""Deterministic Turkish intents for common owner questions."""

import re
from enum import StrEnum


class Topic(StrEnum):
    GREETING = "greeting"
    TODAY = "today"
    HEALTH = "health"
    DATA = "data"
    CORNERS = "corners"
    MODELS = "models"
    FOOTBALL = "football"
    MATCH_COUNT = "match_count"
    PERFORMANCE = "performance"
    ERROR = "error"
    ETA = "eta"
    WATCH = "watch"


def topic(text: str) -> Topic | None:
    value = text.translate(str.maketrans("IİâÂ", "ıiaa")).lower().strip(" .!?")
    if value.startswith("/") or len(value) > 850:
        return None
    if re.fullmatch(r"(selam|merhaba|günaydın)([, ]+(nasılsın|iyi misin))?", value):
        return Topic.GREETING
    patterns = (
        (Topic.WATCH, r"(bitince|hazır olunca|tamamlandığında).*(haber ver|bildir|bana yaz)$"),
        (Topic.ETA, r"ne kadar kaldı$"),
        (Topic.TODAY, r"^bugün (ne yaptınız|ne yaptın|neler yapıldı)$"),
        (Topic.HEALTH, r"^sistem(de sorun var mı| sağlıklı mı| ne durumda)$"),
        (Topic.DATA, r"^veri (toplama|alımı|kapsamı) ne durumda$"),
        (Topic.CORNERS, r"^korner (modeli|işi) ne durumda( peki)?$"),
        (Topic.MODELS, r"^hangi (yapay zeka )?model(?:imiz|lerimiz|ler) çalışıyor$"),
        (Topic.MATCH_COUNT, r"^(bugün )?kaç maç(a (baktın|baktınız)| inceledin)( bugün)?$"),
        (Topic.FOOTBALL, r"^bugünkü araştırma sonuçlarını anlat$"),
        (Topic.PERFORMANCE, r"^tahmin(lerin|ler) (ne kadar isabetli|performansı nasıl)$"),
        (Topic.ERROR, r"^bu hatayı araştırabilir misin$"),
    )
    return next((item for item, pattern in patterns if re.search(pattern, value)), None)
