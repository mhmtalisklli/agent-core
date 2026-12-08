"""Explicitly bounded egress for ordinary project questions."""

import re

# Closed vocabulary for egress only. Tool selection remains model-driven.
PROJECT_TERMS = frozenset(
    """
acaba ajan ajanlar ajanların analiz analizi an anki anlat aşama aşamada avrupa
bugün bugünkü beraber bekleyen bilgi bilgisi birlikte bir bu bunlar çalışma
çalışan çalışanlar çalışıyor durum durumu durumda daha deney deneyi denetim
eksik en ev futbol geçerli genel geçmiş göster gol goller güncel hakkında hangi
hazır hem incele istatistik iş işlemler işleri işlerin kaç kadro kalan kapsam
kapsamı kart karşılaştır kaydedilen kısa kontrol korner kota kotası lig ligler
maç maçlar maçların maçları maçta model modeller modeli modellerimiz ne neler
nedir oldu olasılık onay oyun öğrenebilir özeti özetle özet performans performansı
plan program rapor raporu sonuç sonuçlar sonuçları son sistem sistemde şimdi
söyle şut tahmin tahminler tahmini takım takımlar tamamlandı tarihinde takip
tekrar test toplama toplam turnuva var veri veriler verisi verinin ver ye yeni
yok yorumla zaman zamanlama zamanda aç açık sağlıklı sistemin yürütücü
nasıl mı mi mu mü da de ve ile şu peki bana lütfen hangi durumunu neydi kadar
akşam akşama yarın sabah fikstür fikstürü sonuçlandı takvimi takvimde başlama
dosya durumun hata hatalar neden gecikti bekliyor veriyle iyi çalışmış hangiyle
değerlendir değerlendirme yorum yorumla gidişat ilerleme kıyas detay detayları
işleyiş araştırması oyununda deplasman tempo rotasyon kalibrasyon yarı devre
""".split()
)
GRAMMAR = re.compile(r"[a-zçğıöşü ?!.,]{1,220}")
TOPICS = frozenset(
    "maç maçlar futbol korner gol veri araştırma araştırması istatistik fikstür fikstürü "
    "sistem ajan model modellerimiz kota rapor performans takvim hata hatalar".split()
)
PRIVATE_TOPICS = frozenset("anahtar parola şifre token adres telefon hesap kimlik eposta".split())


def public_project_question(text: str) -> str | None:
    """Reconstruct a question from closed tokens, without forwarding raw text."""
    normalized = text.translate(str.maketrans("Iİ", "ıi")).lower().strip()
    if not GRAMMAR.fullmatch(normalized):
        return None
    words = re.findall(r"[a-zçğıöşü]+", normalized)
    if PRIVATE_TOPICS.intersection(words) or not TOPICS.intersection(words):
        return None
    projected = [word for word in words if word in PROJECT_TERMS]
    if len(projected) < 2 or len(projected) * 2 < len(words):
        return None
    return " ".join(projected)
