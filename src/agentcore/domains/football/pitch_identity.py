"""Reviewed team names from the two PitchAPI season listings and local fixture sources."""

import re
import unicodedata

# Candidate equivalence applies only within a provisioned competition and season.
NAME_GROUPS = (
    ("Como", "Como 1907"),
    ("Telstar", "Telstar 1963"),
    ("Jagiellonia Białystok", "Jagiellonia Bialystok"),
    ("FC Heidenheim", "1. FC Heidenheim 1846"),
    ("St. Pauli", "FC St. Pauli 1910"),
    ("Wolfsburg", "VfL Wolfsburg"),
    ("Pisa", "AC Pisa 1909"),
    ("Heracles", "Heracles Almelo"),
    ("AVS Futebol SAD", "AVS"),
    ("Kairat Almaty", "FK Kairat"),
    ("Olympiacos", "PAE Olympiakos SFP"),
    ("Pafos FC", "Paphos FC"),
    ("Qarabag FK", "Qarabağ Ağdam FK"),
    ("Union St.Gilloise", "Royale Union Saint-Gilloise"),
    ("Young Boys", "BSC Young Boys"),
    ("Genk", "KRC Genk"),
    ("PAOK Thessaloniki", "PAOK Saloniki"),
    ("Ludogorets Razgrad", "PFC Ludogorets Razgrad"),
    ("Braga", "Sporting Braga"),
    ("Amed Sportif", "Amed"),
    ("Erzurumspor FK", "BB Erzurumspor"),
    ("Çorum FK", "Çorum"),
    ("Konyaspor", "Atiker Konyaspor"),
    ("Alanyaspor", "Aytemiz Alanyaspor"),
    ("Rizespor", "Çaykur Rizespor"),
    ("Başakşehir", "İstanbul Başakşehir"),
    ("Beşiktaş", "Besiktas Istanbul"),
    ("Athletic Club", "Athletic Bilbao"),
    ("Atlético Madrid", "Club Atlético de Madrid"),
    ("Celta Vigo", "RC Celta de Vigo"),
    ("Deportivo A Coruña", "RC Deportivo La Coruña"),
    ("Espanyol", "RCD Espanyol de Barcelona"),
    ("Racing Santander", "Real Racing Club de Santander"),
    ("Rayo Vallecano", "Rayo Vallecano de Madrid"),
    ("Real Betis", "Real Betis Balompié"),
    ("Real Sociedad", "Real Sociedad de Fútbol"),
    ("Bayer Leverkusen", "Bayer 04 Leverkusen"),
    ("Elversberg", "SV 07 Elversberg"),
    ("Hoffenheim", "TSG 1899 Hoffenheim", "TSG Hoffenheim"),
    ("Mainz 05", "1. FSV Mainz 05"),
    ("Paderborn", "SC Paderborn 07"),
    ("Schalke 04", "FC Schalke 04"),
    ("Inter", "FC Internazionale Milano", "Internazionale", "Inter Milan"),
    ("Milan", "AC Milan", "AC Mailand"),
    ("Juventus", "Juventus Turin"),
    ("Fiorentina", "ACF Fiorentina"),
    ("Bologna", "Bologna FC 1909"),
    ("Parma", "Parma Calcio 1913"),
    ("Sassuolo", "US Sassuolo Calcio"),
    ("Brest", "Stade Brestois 29"),
    ("Lens", "Racing Club de Lens"),
    ("Lyon", "Olympique Lyonnais", "Olympique Lyon"),
    ("Marseille", "Olympique de Marseille", "Olympique Marseille"),
    ("Rennes", "Stade Rennais FC 1901", "Stade Rennes"),
    ("Strasbourg", "RC Strasbourg Alsace"),
    ("Troyes", "ES Troyes AC"),
    ("AZ Alkmaar", "AZ"),
    ("Cambuur", "SC Cambuur-Leeuwarden"),
    ("FC Twente", "FC Twente '65"),
    ("Feyenoord", "Feyenoord Rotterdam"),
    ("NEC Nijmegen", "NEC"),
    ("PSV Eindhoven", "PSV"),
    ("Willem II", "Willem II Tilburg"),
    ("Académico Viseu", "Académico de Viseu FC"),
    ("Benfica", "Sport Lisboa e Benfica", "Benfica Lissabon"),
    ("Braga", "Sporting Clube de Braga"),
    ("Estoril", "GD Estoril Praia"),
    ("Sporting CP", "Sporting Clube de Portugal", "Sporting Lisbon"),
    ("Vitória de Guimarães", "Vitória Guimarães", "Vitória SC"),
    ("AEK Athens", "PAE AEK"),
    ("LASK", "LASK Linz"),
    ("Slavia Prague", "SK Slavia Praha"),
    ("Ararat Armenia", "FC Ararat-Armenia"),
    ("Celtic", "Celtic Glasgow"),
    ("Ferencváros", "Ferencváros Budapest"),
    ("Hapoel Beer Sheva", "Hapoel Beer Scheva"),
    ("OFI Crete", "OFI Kreta"),
    ("Olympiacos", "Olympiakos Piräus"),
    ("Omonia Nicosia", "Omonia Nikosia"),
    ("Salzburg", "FC Red Bull Salzburg"),
    ("Sparta Prague", "Sparta Prag"),
    ("Sturm Graz", "SK Puntigamer Sturm Graz"),
    ("Torreense", "SC União Torreense"),
    ("Union St.Gilloise", "Union Saint-Gilloise"),
    ("Viktoria Plzeň", "Viktoria Pilsen"),
)
AFFIXES = frozenset(
    {
        "ac",
        "afc",
        "aj",
        "as",
        "bc",
        "ca",
        "cd",
        "cf",
        "cfc",
        "cs",
        "fc",
        "fk",
        "kv",
        "ogc",
        "osc",
        "rc",
        "rcd",
        "rsc",
        "sbv",
        "sc",
        "sco",
        "sk",
        "ss",
        "ssc",
        "sv",
        "ud",
        "us",
        "calcio",
    }
)


def club_key(name: str) -> str:
    name = re.sub(r"\s*\([A-Z]{3}\)$", "", name)
    folded = unicodedata.normalize("NFKD", name.casefold().replace("ı", "i"))
    value = "".join(c for c in folded if not unicodedata.combining(c))
    words = re.findall(r"[a-z0-9]+", value)
    if words and words[0] == "1":
        words = words[1:]
    while len(words) > 1 and words[0] in AFFIXES:
        words.pop(0)
    while len(words) > 1 and words[-1] in AFFIXES:
        words.pop()
    return " ".join(words)


ALIASES = {club_key(name): club_key(group[0]) for group in NAME_GROUPS for name in group}


def normalized_club(name: str) -> str:
    key = club_key(name)
    return ALIASES.get(key, key)
