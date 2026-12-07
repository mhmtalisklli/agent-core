from enum import StrEnum


class Condition(StrEnum):
    ACQUISITION = "acquisition"
    EVALUATION = "evaluation"
    RECOVERY = "recovery"


LABELS = {
    Condition.ACQUISITION: "Bir sonraki başarılı maç verisi toplama partisi",
    Condition.EVALUATION: "Bir sonraki başarılı model değerlendirmesi",
    Condition.RECOVERY: "Bir sonraki doğrulanmış sistem toparlanması",
}


def condition_key(value: str) -> str:
    parts = value.split()
    if len(parts) == 2 and parts[0] == "coverage" and parts[1].isascii() and parts[1].isdigit():
        count = int(parts[1])
        if 1 <= count <= 100_000:
            return f"coverage:{count}"
    return Condition(value.strip()).value


def condition_label(key: str) -> str:
    if key.startswith("coverage:"):
        return f"Bu sezonda istatistiği doğrulanmış {key.partition(':')[2]} PitchAPI maçı"
    return LABELS[Condition(key)]
