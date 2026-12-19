"""Fetch exact-brand/model product photos and store them locally.

Usage (from repo root):
    python scripts/fetch_product_photos.py --mode all
    python scripts/fetch_product_photos.py --mode curated --only 1500227,1500075

Images are sourced through public image search, filtered against the catalog
brand / model, normalised to a 560x560 white-padded JPEG and saved under
frontend/public/products/photos. Source pages are recorded in manifest.json.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "frontend" / "public" / "products" / "photos"
MANIFEST_PATH = OUT_DIR / "manifest.json"
CATALOG_PATH = ROOT / "recommendation" / "data" / "product_catalog.csv"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

FEATURED_CATEGORIES = {
    "computers.peripherals.printer": "printer",
    "electronics.smartphone": "smartphone",
    "electronics.audio.headphone": "headphones",
    "appliances.environment.water_heater": "water-heater",
    "kids.toys": "toys",
}

CATEGORY_QUERY = {
    "computers.peripherals.printer": ["принтер", "МФУ", "printer"],
    "electronics.smartphone": ["смартфон", "smartphone"],
    "electronics.audio.headphone": ["наушники", "headphones"],
    "appliances.environment.water_heater": ["водонагреватель", "бойлер", "water heater"],
    "kids.toys": ["игрушка", "toy"],
}

CATEGORY_TERMS = {
    "computers.peripherals.printer": [
        "принтер", "принт", "мфу", "printer", "laserjet", "ecotank", "pixma",
        "струйн", "лазерн", "печат",
    ],
    "electronics.smartphone": [
        "смартфон", "телефон", "smartphone", "phone", "galaxy", "iphone",
        "redmi", "pixel", "мобильн",
    ],
    "electronics.audio.headphone": [
        "наушник", "наушн", "гарнитур", "headphone", "headset", "earbud",
        "earphone", "tws", "вкладыш", "мониторн",
    ],
    "appliances.environment.water_heater": [
        "водонагрев", "водонагреватель", "бойлер", "heater", "water heater",
        "накопительн",
    ],
    "kids.toys": [
        "игрушк", "toy", "кукл", "конструктор", "пазл", "мягк", "развивающ",
        "машинк", "самолет", "самолёт", "коляск", "фигурк", "кубик", "пирамидк",
        "детск", "play", "doll", "plush", "puzzle", "blocks", "набор", "сортер",
        "каталка", "трек", "поезд", "робот", "вертолет", "вертолёт", "лодк",
    ],
}

BLOCK_WORDS = [
    "logo", "логотип", "значок", "icon", "иконка", "вектор", "vector",
    "clipart", "клипарт", "wallpaper", "обои", "карта", "флаг", "flag",
    "эмблема", "emblema", "схема", "чертеж", "чертёж", "ремонт", "инструкция",
    "видео", "youtube", "отзыв", "обзор", "тест", "сравнение",
]

ACCESSORY_WORDS = [
    "чехол", "стекло", "пленка", "плёнка", "наклейк", "защитная пленка",
    "защитное стекло", "сумка", "кошелек", "кошелёк", "ремешок", "браслет",
    "запасн", "аккумулятор", "батарея", "кабель", "переходник",
    "зарядное устройство", "power bank", "пауэрбанк", "стилус", "держатель",
    "подставка", "коврик", "насадк", "фильтр для", "картридж", "чернила",
    "тн", "тонер", "фотобарабан", "термоэлемент", "анод", "тэн",
]

BLOCK_DOMAINS = [
    "youtube.com", "youtu.be", "ytimg.com", "pinterest.", "seeklogo",
    "worldvectorlogo", "brandsoftheworld", "dreamstime", "shutterstock",
    "istockphoto", "123rf", "depositphotos", "adobe.com", "gettyimages",
    "aliexpress", "alibaba.com", "ebay.", "avito.ru", "vk.com", "ozon.by",
    "avito.st", "freepik", "cleanpng", "pngwing", "vecteezy", "pngtree",
    "amazon.", "cdek.shopping", "irecommend.ru", "otzovik.com",
]

PREFERRED_DOMAINS = [
    "market.yandex.ru", "avatars.mds.yandex.net", "wildberries.ru",
    "wbbasket.ru", "ozon.ru", "ir.ozone.ru", "megamarket.ru",
    "sbermegamarket.ru", "detmir.ru", "detmir.st", "vseinstrumenti.ru",
    "mvideo.ru", "dns-shop.ru", "citilink.ru", "onlinetrade.ru", "pult.ru",
    "doctorhead.ru", "lamoda.ru", "regard.ru", "nix.ru", "officemag.ru",
    "samsung.com", "apple.com", "mi.com", "xiaomi.com", "sony.com",
    "jbl.com", "hp.com", "canon.com", "epson.com", "philips.com",
    "bosch.com", "lg.com", "huawei.com", "oppo.com", "honor.com",
    "nokia.com", "oneplus.com", "asus.com", "bose.com", "marshall.com",
    "razer.com", "logitech.com", "electrolux.com", "haier.com",
    "thermex.ru", "ariston.com", "chicco.com", "fisher-price.com",
    "thimbletoys.com", "eichhorn-toys.de", "simba-dickie.com",
    "mi-shop.com", "shop.mts.ru", "mtscdn.ru", "re-store.ru", "rbt.ru",
    "idevice.ru", "2cent.ru", "teplogid.ru", "teplosale.ru", "rusklimat.ru",
    "rkcdn.ru", "santekhnika.shop", "mummylove.ru", "votonia.ru",
    "iq-mi.ru", "quke.ru", "tehnomaks.ru", "izdelie", "5element.by",
    "bestoffice.ru", "nevateka.ru", "print.market", "kotofoto.ru",
    "freecom.ru", "hp-rus.com", "art-active24.ru", "extremecomp.ru",
    "xerox.com", "cubicfun.com", "juniorshop.ru", "rc-today.ru",
]


def fetch(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.7,en;q=0.6",
        },
    )
    return urllib.request.urlopen(req, timeout=timeout).read()


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-zа-яё]+", " ", (s or "").lower()).strip()


def compact(s: str) -> str:
    return re.sub(r"[^0-9a-zа-яё]+", "", (s or "").lower())


def yandex_search(query: str, limit: int = 40):
    url = "https://yandex.com/images/search?" + urllib.parse.urlencode({"text": query})
    raw = fetch(url, timeout=30).decode("utf-8", "replace")
    text = html.unescape(raw)
    out = []
    seen = set()
    for m in re.finditer(r'"origUrl":"([^"]+)"', text):
        start = max(0, m.start() - 2600)
        end = min(len(text), m.end() + 1300)
        chunk = text[start:end]
        after = text[m.end(): m.end() + 900]
        snip = re.search(r'"snippet":\{"title":"([^"]*)","domain":"([^"]*)","url":"([^"]*)"', after)
        alt_m = re.search(r'"alt":"([^"]*)"', chunk)
        img_m = re.search(r'"image":"(//avatars\.mds\.yandex\.net/[^"]+)"', chunk)
        width_m = re.search(r'"origWidth":(\d+)', chunk)
        height_m = re.search(r'"origHeight":(\d+)', chunk)
        orig = html.unescape(m.group(1))
        if orig in seen:
            continue
        seen.add(orig)
        out.append({
            "title": html.unescape(snip.group(1) if snip else (alt_m.group(1) if alt_m else "")),
            "domain": snip.group(2) if snip else "",
            "page": html.unescape(snip.group(3) if snip else ""),
            "origUrl": orig,
            "thumb": "https:" + html.unescape(img_m.group(1)) if img_m else "",
            "w": int(width_m.group(1)) if width_m else 0,
            "h": int(height_m.group(1)) if height_m else 0,
        })
        if len(out) >= limit:
            break
    return out


def fields(r: dict):
    title = r.get("title") or ""
    page = r.get("page") or ""
    url = r.get("origUrl") or ""
    return norm(title), norm(page), norm(url), compact(title), compact(page), compact(url), title.lower()


def blocked(r: dict) -> bool:
    tn, pn, un, _, _, _, tl = fields(r)
    hay = f"{tn} {pn} {un}"
    dom = (r.get("domain") or "").lower()
    url = (r.get("origUrl") or "").lower()
    if any(b in dom or b in url for b in BLOCK_DOMAINS):
        return True
    if any(w in tl for w in BLOCK_WORDS):
        return True
    if any(w in tl for w in ACCESSORY_WORDS):
        return True
    if r.get("w", 0) < 260 or r.get("h", 0) < 260:
        return True
    ratio = r["w"] / max(1, r["h"])
    if not (0.42 <= ratio <= 2.35):
        return True
    return False


def brand_present(r: dict, brand: str) -> bool:
    tn, pn, un, tc, pc, uc, _ = fields(r)
    b_norm = norm(brand)
    b_compact = compact(brand)
    if not b_norm:
        return False
    hay_norm = f"{tn} {pn}"
    if len(b_compact) <= 2:
        pat = rf"(?<![0-9a-zа-яё]){re.escape(b_norm)}(?![0-9a-zа-яё])"
        return re.search(pat, hay_norm) is not None
    if b_compact in tc or b_compact in pc:
        return True
    if " " in b_norm and b_norm in hay_norm:
        return True
    return re.search(rf"(?<![0-9a-zа-яё]){re.escape(b_norm)}(?![0-9a-zа-яё])", hay_norm) is not None


def common_score(r: dict, brand: str) -> float:
    tn, pn, un, tc, pc, uc, tl = fields(r)
    dom = (r.get("domain") or "").lower()
    url = (r.get("origUrl") or "").lower()
    score = 0.0
    score += 45 if brand_present(r, brand) else -200
    if norm(brand) in tn:
        score += 30
    if any(d in dom or d in url for d in PREFERRED_DOMAINS):
        score += 55
    if "avatars.mds.yandex.net" in url:
        score += 25
    if "market.yandex" in dom or "yandex" in dom:
        score += 15
    ratio = r["w"] / max(1, r["h"])
    if 0.75 <= ratio <= 1.35:
        score += 25
    elif 0.6 <= ratio <= 1.7:
        score += 10
    if min(r["w"], r["h"]) >= 800:
        score += 12
    elif min(r["w"], r["h"]) >= 500:
        score += 8
    if r["w"] > r["h"] * 1.9 or r["h"] > r["w"] * 1.9:
        score -= 15
    if any(w in tl for w in ("купить", "цена", "интернет магазин", "доставк", "характеристик", "каталог")):
        score += 5
    if tl.startswith("отзывы") or " отзывы" in tl:
        score -= 20
    return score


def category_score(r: dict, cat: str) -> float:
    tn, pn, un, tc, pc, uc, tl = fields(r)
    terms = CATEGORY_TERMS[cat]
    title_hit = any(t in tn for t in terms)
    page_hit = any(t in pn for t in terms)
    score = 0.0
    if title_hit:
        score += 75
    elif page_hit:
        score += 30
    else:
        return -200.0
    # reject obvious wrong item types in toys
    if cat == "kids.toys":
        bad = ["взросл", "18+", "эроген", "алкогол", "косметик", "духи", "парфюм", "книга"]
        if any(b in tn for b in bad):
            return -200.0
    return score


def score_brand_category(r: dict, brand: str, cat: str) -> float:
    if blocked(r):
        return -200.0
    s = common_score(r, brand)
    if s < 0:
        return -200.0
    s += category_score(r, cat)
    return s


# ---------------------------------------------------------------------------
# Curated exact-model matchers
# ---------------------------------------------------------------------------
def _has(hay_norm, hay_compact, phrase):
    return phrase in hay_norm or compact(phrase) in hay_compact


def make_model_score(product_id: int, brand: str, cat: str, required, aliases=(), skip_brand=False):
    def score(r: dict) -> float:
        if blocked(r):
            return -200.0
        tn, pn, un, tc, pc, uc, tl = fields(r)
        hay_norm = f"{tn} {pn} {un}"
        hay_compact = f"{tc} {pc} {uc}"
        if not skip_brand and not any(brand_present(r, b) for b in (brand, *aliases)):
            return -200.0
        if not required(tn, pn, un, tc, pc, uc, tl, hay_norm, hay_compact):
            return -200.0
        s = common_score(r, brand) + category_score(r, cat)
        if skip_brand:
            s += 45  # neutralise the missing brand penalty in common_score
        # prefer listings that explicitly state the model in the title
        return s
    return score


def req_epson(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return "l3150" in hc


def req_xerox(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return "b210" in hc


def req_canon(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return "g3010" in hc


def req_hp(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return "m404n" in hc and "m404dn" not in hc and "m404dw" not in hc


def req_samsung_a50(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return bool(re.search(r"\ba50\b", tn)) and "galaxy" in hn or ("galaxya50" in tc)


def req_redmi_note8(tn, pn, un, tc, pc, uc, tl, hn, hc):
    ok = bool(re.search(r"\bnote 8\b", tn)) and "redmi" in hn
    if "note 8 pro" in hn or "2021" in hn or "note 8t" in hn:
        ok = False
    return ok


def req_iphone11(tn, pn, un, tc, pc, uc, tl, hn, hc):
    if "iphone 11 pro" in hn or "iphone 11 max" in hn or "iphone 12" in hn:
        return False
    return bool(re.search(r"\biphone 11\b", tn)) or bool(re.search(r"\biphone 11\b", pn))


def req_xiaomi_earphones(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return (
        _has(hn, hc, "mi true wireless")
        and _has(hn, hc, "earphones 2 pro")
        and "basic" not in hn and "lite" not in hn
    )


def req_sony_xm4(tn, pn, un, tc, pc, uc, tl, hn, hc):
    return ("wh1000xm4" in hc or "wh 1000xm4" in hn) and "wf1000xm4" not in hc


def req_electrolux_royal(tn, pn, un, tc, pc, uc, tl, hn, hc):
    if "flash" in hn or "inverter" in hn:
        return False
    return "ewh50" in hc and "royal" in hn


def req_simba_eichhorn(tn, pn, un, tc, pc, uc, tl, hn, hc):
    if "eichhorn" not in hn:
        return False
    return any(t in hn for t in (
        "activities cube", "activity cube", "activity center", "aktivitätenwürfel",
        "spielcenter", "spiele center", "игровой центр", "развивающий центр",
    ))


def req_cubicfun(tn, pn, un, tc, pc, uc, tl, hn, hc):
    brand_ok = "cubicfun" in hc or "cubic fun" in hn
    puzzle_ok = "пазл" in hn or "puzzle" in hn or "3d" in hn
    return brand_ok and puzzle_ok


def req_plush_bunny(tn, pn, un, tc, pc, uc, tl, hn, hc):
    bunny = any(t in hn for t in ("зайч", "заяц", "зайка", "кролик", "bunny", "rabbit"))
    plush = any(t in hn for t in ("мягк", "плюш", "plush", "soft"))
    return bunny and plush


CURATED_TARGETS = [
    {
        "product_id": 1500227,
        "brand": "epson",
        "cat": "computers.peripherals.printer",
        "name": "Epson EcoTank L3150",
        "queries": ["Epson EcoTank L3150 принтер", "Epson L3150 МФУ"],
        "required": req_epson,
        "preferred": [{
            "url": "https://avatars.mds.yandex.net/get-mpic/4557391/img_id80159013821351652.jpeg/orig",
            "title": "МФУ струйное Epson L3150, цветн., A4, черный",
            "domain": "Yandex Market",
            "page": "https://market.yandex.ru/product--mfu-struinoe-epson-l3150-tsvetn-a4-chernyi/256252585",
            "query": "Epson L3150 МФУ",
        }],
    },
    {
        "product_id": 1500208,
        "brand": "xerox",
        "cat": "computers.peripherals.printer",
        "name": "Xerox B210",
        "queries": ["Xerox B210 принтер", "Xerox B210 laser printer"],
        "required": req_xerox,
    },
    {
        "product_id": 1500075,
        "brand": "canon",
        "cat": "computers.peripherals.printer",
        "name": "Canon Pixma G3010",
        "queries": ["Canon Pixma G3010 МФУ", "Canon PIXMA G3010 принтер"],
        "required": req_canon,
    },
    {
        "product_id": 1500447,
        "brand": "hp",
        "cat": "computers.peripherals.printer",
        "name": "HP LaserJet Pro M404n",
        "queries": ["HP LaserJet Pro M404n принтер", "HP LaserJet Pro M404n"],
        "required": req_hp,
    },
    {
        "product_id": 1004856,
        "brand": "samsung",
        "cat": "electronics.smartphone",
        "name": "Samsung Galaxy A50",
        "queries": ["Samsung Galaxy A50 смартфон", "Galaxy A50"],
        "required": req_samsung_a50,
    },
    {
        "product_id": 1004794,
        "brand": "xiaomi",
        "cat": "electronics.smartphone",
        "name": "Xiaomi Redmi Note 8 64GB",
        "queries": ["Xiaomi Redmi Note 8 смартфон", "Xiaomi Redmi Note 8 4/64Gb EU", "Redmi Note 8 64GB"],
        "required": req_redmi_note8,
    },
    {
        "product_id": 1005161,
        "brand": "apple",
        "cat": "electronics.smartphone",
        "name": "Apple iPhone 11 64GB",
        "queries": ["iPhone 11 64GB смартфон", "Apple iPhone 11 Black"],
        "required": req_iphone11,
        "preferred": [{
            "url": "https://avatars.mds.yandex.net/get-mpic/11378054/2a00000190e6c99fcce09e82a225237aaed0/orig",
            "title": "Смартфон Apple iPhone 11 64 ГБ, Dual: nano SIM + eSIM, белый",
            "domain": "Yandex Market",
            "page": "https://market.yandex.ru/card/smartfon-apple-iphone-11-64-gb-dual-nano-sim--esim-belyy/103253680709",
            "query": "iPhone 11 64GB смартфон",
        }],
    },
    {
        "product_id": 4804295,
        "brand": "xiaomi",
        "cat": "electronics.audio.headphone",
        "name": "Xiaomi Mi True Wireless Earphones 2 Pro",
        "queries": ["Xiaomi Mi True Wireless Earphones 2 Pro", "Xiaomi Mi True Wireless Earphones ANC"],
        "required": req_xiaomi_earphones,
    },
    {
        "product_id": 4804058,
        "brand": "sony",
        "cat": "electronics.audio.headphone",
        "name": "Sony WH-1000XM4",
        "queries": ["Sony WH-1000XM4 наушники", "Sony WH-1000XM4 black"],
        "required": req_sony_xm4,
    },
    {
        "product_id": 3900535,
        "brand": "electrolux",
        "cat": "appliances.environment.water_heater",
        "name": "Electrolux EWH 50 Royal",
        "queries": ["Electrolux EWH 50 Royal водонагреватель", "Electrolux EWH 50 Royal"],
        "required": req_electrolux_royal,
        "preferred": [{
            "url": "https://www.teplogid.ru/uploads/prod/ac8b6416bc37e33182ac854c6c8b012a.jpg",
            "title": "Электрический водонагреватель Electrolux EWH 50 Royal, 50 л",
            "domain": "teplogid.ru",
            "page": "https://www.teplogid.ru/prod/electrolux-ewh-50-royal-50-l/",
            "query": "Electrolux EWH 50 Royal водонагреватель",
        }],
    },
    {
        "product_id": 10201407,
        "brand": "simba",
        "cat": "kids.toys",
        "name": "Simba Toys Eichhorn Wooden Activity Cube",
        "queries": ["Eichhorn Activities Cube Thimble Toys", "Eichhorn wooden activity cube", "Eichhorn Holz Spielcenter"],
        "required": req_simba_eichhorn,
        "aliases": ["eichhorn"],
        "preferred": [{
            "url": "https://images.thimbletoys.com/images/items/5632328b.jpg",
            "title": "Eichhorn Activities Cube Thimble Toys",
            "domain": "thimbletoys.com",
            "page": "https://www.thimbletoys.com/en/speelgoed/babyspeelgoed-en-peuterspeelgoed/motoriek--en-leerspeelgoed/puzzelen-en-sorteren/detail/5632328-eichhorn-activiteiten-kubus",
            "query": "Eichhorn Activities Cube Thimble Toys",
        }],
    },
    {
        "product_id": 8900818,
        "brand": "cubicfun",
        "cat": "kids.toys",
        "name": "CubicFun 3D Architectural Puzzle Landmark Edition",
        "queries": ["CubicFun 3D пазл достопримечательности", "CubicFun 3D puzzle landmark"],
        "required": req_cubicfun,
    },
    {
        "product_id": 10201542,
        "brand": "unknown",
        "cat": "kids.toys",
        "name": "Generic Plush Bunny",
        "queries": ["мягкая игрушка зайчик белый", "плюшевый зайчик мягкая игрушка"],
        "required": req_plush_bunny,
        "skip_brand": True,
        "preferred": [{
            "url": "https://catalog-cdn.detmir.st/media/ayW8c_y6IfDIdzDBuJj-ElLofKD7bnXDXGG6vDn3Ksw=.jpeg",
            "title": "Мягкая игрушка Abtoys Зайка белый M4970",
            "domain": "detmir.ru",
            "page": "https://www.detmir.ru/product/index/id/6248483/",
            "query": "мягкая игрушка зайчик белый",
        }],
    },
]


# Manual quality overrides for brand-category queries that return tiny,
# context-heavy or atypical product shots on the first pass. Keys are
# "brand|category_code" and values are preferred manifest-ready candidates.
BRAND_PHOTO_OVERRIDES = {
    "thermex|appliances.environment.water_heater": [{
        "url": "https://avatars.mds.yandex.net/get-mpic/16141378/2a000001987c0cf0a7846fc060f761819b31/orig",
        "title": "Водонагреватель Thermex IF 30 V (pro), накопительный, 2кВт, 30л, белый",
        "domain": "Yandex Market",
        "page": "https://market.yandex.ru/card/vodonagrevatel-thermex-if-30-v-pro-nakopitelnyy-2kvt-30l-belyy/4570647909",
        "query": "Thermex водонагреватель накопительный электрический",
    }],
    "gorenje|appliances.environment.water_heater": [{
        "url": "https://avatars.mds.yandex.net/get-mpic/6439030/img_id9106695863828176727.jpeg/orig",
        "title": "Накопительный электрический водонагреватель Gorenje GT 15 O",
        "domain": "Yandex Market",
        "page": "https://market.yandex.ru/product--nakopitelnyi-elektricheskii-vodonagrevatel-gorenje-gt-15-o/1772867826",
        "query": "Gorenje водонагреватель накопительный электрический",
    }],
    "klima|appliances.environment.water_heater": [{
        "url": "https://avatars.mds.yandex.net/get-mpic/4399094/img_id5151955456316004485.jpeg/orig",
        "title": "Накопительный электрический водонагреватель Klima Hitze ECO Dry EVD 50 44 24 2h MR",
        "domain": "Yandex Market",
        "page": "https://market.yandex.ru/product--nakopitelnyi-elektricheskii-vodonagrevatel-klima-hitze-eco-dry-evd-50-44-24-2h-mr/12358198",
        "query": "Klima водонагреватель накопительный",
    }],
    "jbl|electronics.audio.headphone": [{
        "url": "https://doctorhead.ru/upload/iblock/dc6/qsj4e3z0vcu161u5svt2xkpj31aa3a6u/jbl_live_670nc_black_0.jpg",
        "title": "Полноразмерные наушники JBL Live 670NC Black",
        "domain": "doctorhead.ru",
        "page": "https://doctorhead.ru/product/jbl_live_670nc_black/",
        "query": "JBL Live 670NC headphones",
    }],
}


def catalog_brand_category_targets():
    import pandas as pd

    df = pd.read_csv(CATALOG_PATH)
    df = df[df["category_code"].isin(FEATURED_CATEGORIES.keys()) & (df["brand"] != "unknown")]
    pairs = (
        df.groupby(["category_code", "brand"]).size().reset_index(name="n")
        .sort_values(["category_code", "n"], ascending=[True, False])
    )
    targets = []
    for row in pairs.itertuples(index=False):
        cat = row.category_code
        brand = str(row.brand).strip().lower()
        slug = f"{re.sub(r'[^a-z0-9]+', '-', brand)}--{FEATURED_CATEGORIES[cat]}"
        queries = [f"{brand} {term}" for term in CATEGORY_QUERY[cat][:2]]
        targets.append({
            "key": f"{brand}|{cat}",
            "slug": slug,
            "brand": brand,
            "cat": cat,
            "brand_title": brand.title(),
            "queries": queries,
        })
    return targets


def download_and_prepare(url: str, size: int = 560) -> Image.Image:
    data = fetch(url, timeout=25)
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.width < 180 or im.height < 180:
        raise ValueError(f"small image {im.width}x{im.height}")
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    orig_w, orig_h = im.size
    im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas, orig_w, orig_h


def search_candidates(queries, limit=40):
    results = []
    seen = set()
    for q in queries:
        try:
            items = yandex_search(q, limit)
        except Exception as e:
            print(f"    search error [{q}]: {e}")
            items = []
        for r in items:
            key = r["origUrl"]
            if key in seen:
                continue
            seen.add(key)
            r["query"] = q
            results.append(r)
        if len(results) >= 35:
            break
        time.sleep(0.5)
    return results


def choose_and_download(target: dict, score_fn, manifest: dict) -> bool:
    slug = target["slug"]
    errors = []

    def save_entry(src, r, sc):
        canvas, ow, oh = download_and_prepare(src)
        dest = OUT_DIR / f"{slug}.jpg"
        canvas.save(dest, "JPEG", quality=86, optimize=True)
        entry = {
            "slug": slug,
            "file": f"/products/photos/{slug}.jpg",
            "name": target.get("name") or f"{target['brand_title']} {target['cat']}",
            "query": r.get("query", target.get("queries", [""])[0]),
            "source_title": r.get("title", ""),
            "source_domain": r.get("domain", ""),
            "source_page": r.get("page", ""),
            "source_image": src,
            "original_size": [ow, oh],
            "score": round(sc, 1),
            "retrieved": date.today().isoformat(),
            "note": "Public product listing photo retrieved for educational FYP demonstration; see source page for rights.",
        }
        if "product_id" in target:
            entry["product_id"] = target["product_id"]
            entry["kind"] = "curated_product"
        else:
            entry["brand"] = target["brand"]
            entry["category_code"] = target["cat"]
            entry["kind"] = "brand_category"
        manifest[slug] = entry
        print(f"  OK score={sc:.0f} | {r.get('title','')[:70]} | {r.get('domain','')}")
        return True

    for pref in target.get("preferred") or []:
        try:
            return save_entry(pref["url"], pref, 999)
        except Exception as e:
            errors.append(f"{pref['url'][:70]}: {e}")

    print(f"[{slug}] querying {target['queries']}")
    results = search_candidates(target["queries"])
    ranked = []
    for i, r in enumerate(results):
        try:
            sc = score_fn(r)
        except Exception:
            sc = -200
        if sc > 0:
            ranked.append((sc, i, r))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    print(f"[{slug}] {len(results)} results, {len(ranked)} accepted")
    for sc, i, r in ranked[:8]:
        for src in [r["origUrl"], r["thumb"]]:
            if not src:
                continue
            try:
                return save_entry(src, r, sc)
            except Exception as e:
                errors.append(f"{src[:70]}: {e}")
    print(f"  FAILED {slug} | errors={errors[:3]}")
    if ranked:
        for sc, i, r in ranked[:3]:
            print(f"    cand {sc:.0f} | {r.get('title','')[:70]} | {r.get('domain','')} | {r.get('origUrl','')[:70]}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "curated", "brands"], default="all")
    ap.add_argument("--only", default="", help="comma separated product_ids or slugs")
    ap.add_argument("--force", action="store_true", help="re-download entries that already exist")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if MANIFEST_PATH.exists():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    ok = skip = fail = 0

    def done(slug: str) -> bool:
        return (not args.force) and slug in manifest and (OUT_DIR / f"{slug}.jpg").exists()

    if args.mode in ("all", "curated"):
        for t in CURATED_TARGETS:
            slug = f"product-{t['product_id']}"
            if only and slug not in only and str(t["product_id"]) not in only:
                continue
            if done(slug):
                skip += 1
                continue
            t = dict(t)
            t["slug"] = slug
            score_fn = make_model_score(
                t["product_id"], t["brand"], t["cat"], t["required"],
                aliases=t.get("aliases", ()), skip_brand=t.get("skip_brand", False),
            )
            if choose_and_download(t, score_fn, manifest):
                ok += 1
            else:
                fail += 1
            MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(0.6)

    if args.mode in ("all", "brands"):
        for t in catalog_brand_category_targets():
            if only and t["slug"] not in only:
                continue
            if done(t["slug"]):
                skip += 1
                continue
            t = dict(t)
            if BRAND_PHOTO_OVERRIDES.get(t["key"]):
                t["preferred"] = BRAND_PHOTO_OVERRIDES[t["key"]]
            score_fn = lambda r, b=t["brand"], c=t["cat"]: score_brand_category(r, b, c)
            if choose_and_download(t, score_fn, manifest):
                ok += 1
            else:
                fail += 1
            MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(0.5)

    print(f"\nDONE ok={ok} skipped={skip} failed={fail} manifest={len(manifest)} entries")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
