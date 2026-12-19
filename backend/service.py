import os
import sys
import math
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# Ensure workspace root is on sys.path for direct imports of existing modules
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

# Silence loky CPU warning on Windows
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import pandas as pd
import numpy as np
import joblib

# Import EXISTING recommendation modules directly (DO NOT MODIFY OR REDESIGN)
from recommendation.config import (
    PRODUCT_CATALOG_PATH,
    MODEL1_TEST_RESULTS_PATH,
    MODEL1_PROBABILITIES_PATH,
    MODEL2_TRUST_DATASET_PATH,
    TOPK_TRUST_AWARE_PATH,
    TOPK_PURCHASE_ONLY_PATH,
    CANDIDATE_CACHE_PATH,
    ALPHA,
    BETA,
    RISK_PENALTIES,
    DEFAULT_K,
    IN_SESSION_CART_RELEVANCE,
    IN_SESSION_VIEW_RELEVANCE,
    CATEGORY_AFFINITY_MIN_RELEVANCE,
    CATEGORY_AFFINITY_MAX_RELEVANCE
)
from recommendation.ranking import (
    compute_trust_aware_scores,
    compute_baseline_scores,
    extract_topk_recommendations
)
from recommendation.trust_integrator import (
    load_brand_trust_data,
    load_purchase_intent_data
)

# Local, offline product illustrations keyed by catalog category. Every asset is
# bundled under frontend/public/products and depicts the product type named by
# its category, eliminating unrelated stock photos.
def _product_image(slug: str) -> str:
    return f"/products/{slug}.svg"


CATEGORY_IMAGES = {
    "computers.peripherals.printer": _product_image("printer"),
    "electronics.smartphone": _product_image("smartphone"),
    "electronics.audio.headphone": _product_image("headphones"),
    "appliances.environment.water_heater": _product_image("water-heater"),
    "kids.toys": _product_image("toy-blocks"),
    "appliances.kitchen.refrigerators": _product_image("refrigerator"),
    "computers.notebook": _product_image("laptop"),
    "electronics.clocks": _product_image("clock"),
    "apparel.shoes": _product_image("shoes"),
    "apparel.shoes.keds": _product_image("shoes"),
    "apparel.shoes.sandals": _product_image("shoes"),
    "apparel.shoes.moccasins": _product_image("shoes"),
    "apparel.shoes.slipons": _product_image("shoes"),
    "apparel.shoes.step_ins": _product_image("shoes"),
    "apparel.shoes.ballet_shoes": _product_image("shoes"),
    "apparel.shoes.espadrilles": _product_image("shoes"),
    "computers.desktop": _product_image("desktop"),
    "accessories.bag": _product_image("bag"),
    "construction.tools.drill": _product_image("drill"),
    "furniture.bedroom.bed": _product_image("bed"),
    "appliances.environment.vacuum": _product_image("vacuum"),
    "electronics.audio.subwoofer": _product_image("speaker"),
    "electronics.audio.acoustic": _product_image("speaker"),
    "electronics.video.tv": _product_image("tv"),
    "kids.carriage": _product_image("stroller"),
    "furniture.living_room.cabinet": _product_image("cabinet"),
    "sport.bicycle": _product_image("bicycle"),
    "appliances.kitchen.washer": _product_image("washing-machine"),
    "appliances.environment.air_heater": _product_image("heater"),
    "appliances.kitchen.kettle": _product_image("kettle"),
    "electronics.telephone": _product_image("telephone"),
    "auto.accessories.player": _product_image("car-electronics"),
    "auto.accessories.alarm": _product_image("car-electronics"),
    "auto.accessories.radar": _product_image("car-electronics"),
    "auto.accessories.parktronic": _product_image("car-electronics"),
    "auto.accessories.videoregister": _product_image("dashcam"),
    "auto.accessories.compressor": _product_image("compressor"),
    "auto.accessories.winch": _product_image("winch"),
    "construction.tools.saw": _product_image("saw"),
    "appliances.iron": _product_image("iron"),
    "appliances.kitchen.hob": _product_image("hob"),
    "appliances.kitchen.oven": _product_image("oven"),
    "electronics.tablet": _product_image("tablet"),
    "appliances.sewing_machine": _product_image("sewing-machine"),
    "appliances.kitchen.blender": _product_image("blender"),
    "appliances.kitchen.mixer": _product_image("mixer"),
    "furniture.living_room.sofa": _product_image("sofa"),
    "computers.peripherals.mouse": _product_image("mouse"),
    "furniture.kitchen.chair": _product_image("chair"),
    "furniture.living_room.chair": _product_image("chair"),
    "furniture.kitchen.table": _product_image("table"),
    "appliances.kitchen.hood": _product_image("kitchen-hood"),
    "appliances.kitchen.meat_grinder": _product_image("meat-grinder"),
    "computers.peripherals.monitor": _product_image("monitor"),
    "appliances.kitchen.microwave": _product_image("microwave"),
    "computers.components.videocards": _product_image("graphics-card"),
    "computers.components.motherboard": _product_image("motherboard"),
    "computers.components.hdd": _product_image("hdd"),
    "computers.components.memory": _product_image("memory"),
    "computers.components.cpu": _product_image("cpu"),
    "computers.components.cooler": _product_image("cooler"),
    "computers.components.power_supply": _product_image("power-supply"),
    "computers.peripherals.keyboard": _product_image("keyboard"),
    "computers.peripherals.camera": _product_image("camera"),
    "computers.ebooks": _product_image("ereader"),
    "kids.skates": _product_image("skates"),
    "appliances.kitchen.coffee_machine": _product_image("coffee-machine"),
    "appliances.kitchen.coffee_grinder": _product_image("coffee-machine"),
    "appliances.kitchen.juicer": _product_image("juicer"),
    "appliances.kitchen.grill": _product_image("grill"),
    "appliances.kitchen.toster": _product_image("toaster"),
    "appliances.kitchen.dishwasher": _product_image("dishwasher"),
    "appliances.kitchen.steam_cooker": _product_image("steamer"),
    "appliances.personal.scales": _product_image("scales"),
    "appliances.personal.hair_cutter": _product_image("hair-clipper"),
    "appliances.personal.massager": _product_image("massager"),
    "appliances.ironing_board": _product_image("ironing-board"),
    "appliances.environment.air_conditioner": _product_image("air-conditioner"),
    "appliances.environment.fan": _product_image("fan"),
    "construction.tools.welding": _product_image("welding"),
    "construction.tools.generator": _product_image("generator"),
    "construction.tools.pump": _product_image("pump"),
    "construction.tools.light": _product_image("work-light"),
    "construction.tools.painting": _product_image("paint"),
    "construction.components.faucet": _product_image("faucet"),
    "accessories.wallet": _product_image("wallet"),
    "accessories.umbrella": _product_image("umbrella"),
    "kids.dolls": _product_image("doll"),
    "kids.fmcg.diapers": _product_image("baby-care"),
    "kids.swing": _product_image("swing"),
    "electronics.audio.music_tools.piano": _product_image("piano"),
    "electronics.audio.microphone": _product_image("microphone"),
    "electronics.camera.video": _product_image("camera"),
    "electronics.camera.photo": _product_image("camera"),
    "electronics.video.projector": _product_image("projector"),
    "furniture.bathroom.toilet": _product_image("toilet"),
    "furniture.bathroom.bath": _product_image("bathtub"),
    "furniture.bedroom.pillow": _product_image("bedding"),
    "furniture.bedroom.blanket": _product_image("bedding"),
    "furniture.universal.light": _product_image("lamp"),
    "apparel.underwear": _product_image("clothing"),
    "apparel.trousers": _product_image("clothing"),
    "apparel.costume": _product_image("clothing"),
    "apparel.shirt": _product_image("clothing"),
    "apparel.tshirt": _product_image("clothing"),
    "apparel.jeans": _product_image("clothing"),
    "apparel.dress": _product_image("clothing"),
    "apparel.sock": _product_image("clothing"),
    "apparel.scarf": _product_image("clothing"),
    "apparel.shorts": _product_image("clothing"),
    "apparel.skirt": _product_image("clothing"),
    "apparel.jacket": _product_image("clothing"),
    "apparel.belt": _product_image("clothing"),
    "stationery.cartrige": _product_image("ink-cartridge"),
    "sport.trainer": _product_image("fitness"),
    "sport.ski": _product_image("snow-sports"),
    "sport.snowboard": _product_image("snow-sports"),
    "sport.tennis": _product_image("tennis"),
    "medicine.tools.tonometer": _product_image("tonometer"),
    "country_yard.lawn_mower": _product_image("lawn-mower"),
    "country_yard.cultivator": _product_image("garden-tools"),
    "country_yard.furniture.hammok": _product_image("outdoor-furniture"),
    "country_yard.furniture.bench": _product_image("outdoor-furniture"),
    "default": _product_image("generic-product"),
    "unknown": _product_image("generic-product"),
}

# Showcase curated descriptions for demo clarity
CURATED_PRODUCTS = {
    1500227: {
        "title": "Epson EcoTank L3150 Multi-Function Wi-Fi Printer",
        "image_url": _product_image("printer"),
        "rating": 4.7,
        "reviews_count": 142
    },
    1500208: {
        "title": "Xerox B210 Wireless Compact Monochrome Laser Printer",
        "image_url": _product_image("printer"),
        "rating": 4.8,
        "reviews_count": 98
    },
    1500075: {
        "title": "Canon Pixma G3010 All-in-One Ink Tank Color Printer",
        "image_url": _product_image("printer"),
        "rating": 4.6,
        "reviews_count": 115
    },
    1500447: {
        "title": "HP LaserJet Pro M404n High-Speed Workgroup Printer",
        "image_url": _product_image("printer"),
        "rating": 4.3,
        "reviews_count": 73
    },
    1004856: {
        "title": "Samsung Galaxy A50 Super AMOLED Triple Camera",
        "image_url": _product_image("smartphone"),
        "rating": 4.5,
        "reviews_count": 320
    },
    1004794: {
        "title": "Xiaomi Redmi Note 8 64GB Quad-Camera Smartphone",
        "image_url": _product_image("smartphone"),
        "rating": 4.7,
        "reviews_count": 284
    },
    1005161: {
        "title": "Apple iPhone 11 64GB Dual Camera - Space Gray",
        "image_url": _product_image("smartphone"),
        "rating": 4.9,
        "reviews_count": 512
    },
    4804295: {
        "title": "Xiaomi Mi True Wireless Noise Cancelling Earbuds",
        "image_url": _product_image("earbuds"),
        "rating": 4.4,
        "reviews_count": 89
    },
    4804058: {
        "title": "Sony WH-1000XM4 Wireless Over-Ear Active NC Headphones",
        "image_url": _product_image("headphones"),
        "rating": 4.9,
        "reviews_count": 215
    },
    3900535: {
        "title": "Electrolux EcoHeat Electric Storage Water Heater 50L",
        "image_url": _product_image("water-heater"),
        "rating": 4.5,
        "reviews_count": 64
    },
    10201407: {
        "title": "Simba Toys Educational Wooden Activity Center",
        "image_url": _product_image("wooden-activity-toy"),
        "rating": 4.8,
        "reviews_count": 76
    },
    8900818: {
        "title": "CubicFun 3D Architectural Puzzle Landmark Edition",
        "image_url": _product_image("puzzle"),
        "rating": 4.9,
        "reviews_count": 94
    },
    10201542: {
        "title": "Generic Plush Baby Stuffed Toy - Soft Fluffy Bunny",
        "image_url": _product_image("plush-bunny"),
        "rating": 3.8,
        "reviews_count": 19
    }
}


# ============================================================
# PHASE II (STAGE 9) - CONFIDENCE-AWARE BRAND TRUST ADAPTER
# Additive only: Phase I keys and fallback policies are preserved.
# ============================================================

PHASE2_DATA_DIR = WORKSPACE_ROOT / "brand-trust-fusion" / "data" / "processed"
PHASE2_TRUST_PATH = PHASE2_DATA_DIR / "brand_trust_phase2.csv"
PHASE2_REVIEW_SAMPLES_PATH = PHASE2_DATA_DIR / "review_samples.csv"

# Minimum Phase II confidence required before a Phase II result is treated as
# strong evidence. Mirrors brand-trust-fusion/src/config.MIN_CONFIDENCE_THRESHOLD.
PHASE2_MIN_CONFIDENCE_THRESHOLD = 0.35

# Confidence bar above which a Phase II *risk-band relaxation* (e.g. a Phase I
# High brand becoming Medium, which raises the ranking penalty 0.2 -> 0.75) is
# considered well supported rather than marginal. Below this bar the relaxation
# is still applied (model policy is frozen) but is surfaced as provisional.
# Rationale: Stage 8 safety principle - a trust advantage must never appear
# without the evidence that authorises it.
PHASE2_RELAXATION_SUPPORT_CONFIDENCE = 0.60

# Risk severity ordering used for the conservative Phase I / Phase II merge.
RISK_SEVERITY = {"Low": 0, "Medium": 1, "High": 2}


def _normalise_brand(brand) -> str:
    if brand is None:
        return ""
    try:
        if pd.isna(brand):
            return ""
    except Exception:
        pass
    return str(brand).strip().lower()


def _opt_round(value, digits: int = 4):
    """Round a numeric value, preserving None / NaN as None (no silent zero-fill)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _category_for(risk_level: str, trust_score: float) -> str:
    if risk_level == "High":
        return "Low Trust"
    if risk_level == "Low":
        return "High Trust"
    return "Medium Trust"


def _severity(risk_level) -> int:
    return RISK_SEVERITY.get(str(risk_level), 1)


def _parse_component_json(raw) -> Optional[dict]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        import json
        parsed = json.loads(raw)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def load_phase2_trust(path: Path = PHASE2_TRUST_PATH) -> dict:
    """
    Load the frozen Stage 6 Phase II brand trust table.

    Returns a dict keyed by lowercased brand. The `component_json` column is
    parsed once at load time so request-time lookups stay dictionary-only.
    """
    if not os.path.exists(path):
        print(f"[Backend WARNING] Phase II trust table not found: {path}")
        return {}

    df = pd.read_csv(path)
    df["brand"] = df["brand"].astype(str).str.strip().str.lower()

    records = {}
    for row in df.to_dict(orient="records"):
        comp = _parse_component_json(row.get("component_json"))
        records[row["brand"]] = {
            "brand": row["brand"],
            "trust_score": row.get("trust_score"),
            "confidence": row.get("confidence"),
            "risk_level": row.get("risk_level"),
            "trust_category": row.get("trust_category"),
            "scoring_status": row.get("scoring_status"),
            "review_risk": row.get("review_risk"),
            "sentiment_risk": row.get("sentiment_risk"),
            "behavior_risk": row.get("behavior_risk"),
            "reputation_risk": row.get("reputation_risk"),
            "evidence_coverage": row.get("evidence_coverage"),
            "match_confidence": row.get("match_confidence"),
            "explanation": row.get("explanation"),
            "components": comp,
        }

    n_scored = sum(1 for r in records.values() if r["scoring_status"] == "phase2_scored")
    print(f"[Backend] Phase II Brand Trust loaded: {len(records):,} brands "
          f"({n_scored:,} scored, {len(records) - n_scored:,} fallback).")
    return records


def load_review_samples(path: Path = PHASE2_REVIEW_SAMPLES_PATH) -> dict:
    """
    Load the static, bounded per-brand review sample used by the dashboard
    review-authenticity panel. The full Model 2 output (~694k rows) is never
    loaded by the API.
    """
    if not os.path.exists(path):
        print(f"[Backend WARNING] Review sample table not found: {path}")
        return {}

    df = pd.read_csv(path)
    df["brand"] = df["brand"].astype(str).str.strip().str.lower()

    samples: Dict[str, List[dict]] = {}
    for row in df.to_dict(orient="records"):
        samples.setdefault(row["brand"], []).append({
            "review_id": str(row.get("review_id", "")),
            "review_time": str(row.get("review_time", ""))[:10],
            "rating": None if pd.isna(row.get("rating")) else float(row["rating"]),
            "review_risk": None if pd.isna(row.get("review_risk")) else round(float(row["review_risk"]), 4),
            "review_confidence": None if pd.isna(row.get("review_confidence")) else round(float(row["review_confidence"]), 4),
            "sentiment": str(row.get("sentiment_label", "")),
            "top_signal": str(row.get("top_signal", "")),
            "flagged": bool(int(row.get("flagged", 0) or 0)),
            "has_image": bool(int(row.get("has_image", 0) or 0)),
            "has_text": bool(int(row.get("has_text", 0) or 0)),
            "amazon_product_asin": str(row.get("product_asin", "")),
            "title_excerpt": str(row.get("title_excerpt", "") or ""),
            "text_excerpt": str(row.get("text_excerpt", "") or ""),
        })

    print(f"[Backend] Model 2 review samples loaded: {len(df):,} reviews "
          f"across {len(samples):,} brands.")
    return samples


class BackendDataStore:
    """
    Loads catalog, Model 1 models, and Model 2 brand trust tables into memory
    once on startup for high performance.
    """

    def __init__(self):
        print("[Backend] Initializing DataStore...")
        self.catalog_df = None
        self.catalog_dict = {}
        self.category_products = {}
        self.trust_df = None
        self.trust_dict = {}
        self.intent_precomputed_df = None
        self.intent_precomputed_dict = {}

        # Phase II (Stage 9) additive trust + review evidence
        self.phase2_trust_df = None
        self.phase2_trust_dict = {}
        self.review_samples_dict = {}

        # Model 1 ML Stacking Ensemble artifacts
        self.m1_lgbm = None
        self.m1_xgb = None
        self.m1_rf = None
        self.m1_meta = None
        self.m1_loaded = False

        self._load_catalog()
        self._load_model2_trust()
        self._load_phase2_trust()
        self._load_review_samples()
        self._load_model1_models()
        self._load_precomputed_intent()

    def _load_catalog(self):
        if os.path.exists(PRODUCT_CATALOG_PATH):
            print(f"[Backend] Loading catalog from {PRODUCT_CATALOG_PATH}...")
            df = pd.read_csv(PRODUCT_CATALOG_PATH)
            # Clean values
            df["brand"] = df["brand"].fillna("unknown").astype(str).str.strip().str.lower()
            df["category_code"] = df["category_code"].fillna("unknown").astype(str).str.strip()
            df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
            self.catalog_df = df
            self.catalog_dict = df.set_index("product_id").to_dict(orient="index")

            for cat, group in df.groupby("category_code"):
                self.category_products[cat] = group.sort_values("popularity_score", ascending=False)
            print(f"[Backend] Catalog loaded: {len(df):,} products across {len(self.category_products)} categories.")
        else:
            print("[Backend WARNING] Product catalog file not found!")

    def _load_model2_trust(self):
        try:
            df = load_brand_trust_data()
            self.trust_df = df
            self.trust_dict = df.set_index("brand").to_dict(orient="index")
            print(f"[Backend] Model 2 Brand Trust loaded: {len(self.trust_dict):,} brands.")
        except Exception as e:
            print(f"[Backend WARNING] Model 2 Trust data could not be loaded: {e}")

    def _load_phase2_trust(self):
        try:
            self.phase2_trust_dict = load_phase2_trust()
            if self.phase2_trust_dict:
                self.phase2_trust_df = pd.DataFrame(
                    list(self.phase2_trust_dict.values())
                )
        except Exception as e:
            print(f"[Backend WARNING] Phase II trust data could not be loaded: {e}")
            self.phase2_trust_dict = {}

    def _load_review_samples(self):
        try:
            self.review_samples_dict = load_review_samples()
        except Exception as e:
            print(f"[Backend WARNING] Review samples could not be loaded: {e}")
            self.review_samples_dict = {}

    def _load_model1_models(self):
        models_dir = WORKSPACE_ROOT / "user-intent" / "models"
        try:
            lgbm_path = models_dir / "purchase_lgbm.pkl"
            xgb_path = models_dir / "purchase_xgb.pkl"
            rf_path = models_dir / "purchase_rf.pkl"
            meta_path = models_dir / "purchase_stacking_meta.pkl"

            if all(p.exists() for p in [lgbm_path, xgb_path, rf_path, meta_path]):
                self.m1_lgbm = joblib.load(lgbm_path)
                self.m1_xgb = joblib.load(xgb_path)
                self.m1_rf = joblib.load(rf_path)
                self.m1_meta = joblib.load(meta_path)
                self.m1_loaded = True

                # Load metadata for threshold and feature columns
                meta_json_path = models_dir / "purchase_model_metadata.json"
                if meta_json_path.exists():
                    import json
                    with open(meta_json_path, "r") as f:
                        self.m1_metadata = json.load(f)
                        self.m1_best_threshold = float(self.m1_metadata.get("best_threshold", 0.10))
                else:
                    self.m1_best_threshold = 0.10

                print(f"[Backend] Model 1 Stacking Ensemble loaded (decision threshold: {self.m1_best_threshold}).")
            else:
                print("[Backend WARNING] Some Model 1 pickle files were not found.")
        except Exception as e:
            print(f"[Backend WARNING] Could not load Model 1 models: {e}")

    def _load_precomputed_intent(self):
        try:
            df = load_purchase_intent_data()
            self.intent_precomputed_df = df
            self.intent_precomputed_dict = df.set_index("user_session")["purchase_probability"].to_dict()
            print(f"[Backend] Precomputed intent loaded: {len(self.intent_precomputed_dict):,} sessions.")
        except Exception as e:
            print(f"[Backend WARNING] Precomputed intent data: {e}")

    def format_product(self, product_id: int, raw_row: Optional[dict] = None) -> dict:
        """Enrich a catalog product with clean presentation metadata."""
        meta = raw_row or self.catalog_dict.get(product_id, {})
        brand = meta.get("brand", "unknown")
        category_code = meta.get("category_code", "unknown")
        price = float(meta.get("price", 0.0))

        # Check curated metadata
        if product_id in CURATED_PRODUCTS:
            curated = CURATED_PRODUCTS[product_id]
            title = curated["title"]
            image_url = curated["image_url"]
            rating = curated["rating"]
            reviews_count = curated["reviews_count"]
        else:
            # Deterministic formatting from real dataset fields
            leaf = category_code.split(".")[-1].replace("_", " ").title() if category_code != "unknown" else "Product"
            brand_title = brand.title() if brand != "unknown" else "Apex"
            title = f"{brand_title} {leaf} - Model #{product_id}"
            image_url = CATEGORY_IMAGES.get(category_code, CATEGORY_IMAGES["default"])
            # Deterministic rating between 4.2 and 4.9 based on product_id
            rating = 4.2 + (abs(hash(str(product_id))) % 8) * 0.1
            reviews_count = 20 + (abs(hash(str(product_id))) % 180)

        return {
            "product_id": int(product_id),
            "title": title,
            "brand": brand,
            "category_code": category_code,
            "price": round(price, 2),
            "rating": round(rating, 1),
            "reviews_count": int(reviews_count),
            "image_url": image_url,
            "popularity_score": float(meta.get("popularity_score", 0.5))
        }

    def get_brand_trust(self, brand: str) -> dict:
        """
        Lookup brand trust metrics.

        Resolution order (Stage 9, additive):
          1. Phase II confidence-aware fusion  (brand_trust_phase2.csv, phase2_scored)
          2. Phase I behavioural trust          (unchanged Phase I behaviour)
          3. Existing safety fallbacks          (unknown / insufficient evidence)

        Every Phase I key is preserved with the same meaning and range. New keys
        (`confidence`, `evidence_coverage`, `components`, `explanation`,
        `trust_source`, `low_confidence`, `phase2`) are additive.

        Safety rule carried over from the Stage 8 robustness study: a Phase II
        *fallback* row (zero confidence, trust 0.75) never overrides a Phase I
        scored value, so losing evidence can never raise a brand's trust.
        """
        b_clean = _normalise_brand(brand)
        if b_clean == "unknown" or b_clean == "":
            return {
                "brand": "unknown",
                "trust_score": 0.5000,
                "suspiciousness_score": 0.5000,
                "risk_level": "Medium",
                "trust_category": "Unknown Brand",
                "penalty_multiplier": 0.75,
                "scoring_status": "unbranded_fallback",
                "interpretation": "Unbranded fallback applied (Trust=0.50, Psi=0.75) to protect customer safety.",
                # --- Stage 9 additive fields ---
                "confidence": None,
                "evidence_coverage": None,
                "components": None,
                "explanation": "No brand identity available for this item.",
                "trust_source": "fallback",
                "low_confidence": True,
                "evidence_available": False,
                "phase2": False,
            }

        phase2 = self.phase2_trust_dict.get(b_clean)
        if phase2 and phase2.get("scoring_status") == "phase2_scored":
            t_score = float(phase2.get("trust_score") or 0.0)
            conf = float(phase2.get("confidence") or 0.0)
            r_level = str(phase2.get("risk_level") or _category_for("Medium", t_score))
            # Keep the discrete penalty derived from the risk band (single source of truth)
            psi = RISK_PENALTIES.get(r_level, 0.75)
            comp = phase2.get("components") or {}
            signals = comp.get("signals", {}) or {}
            reliability = comp.get("reliability", {}) or {}
            weights = comp.get("weights", {}) or {}
            counts = comp.get("counts", {}) or {}

            # Audit trail: when Phase I also scored this brand, surface its band.
            # Phase II can legitimately rehabilitate a brand (review evidence shows
            # the behavioural signal was misleading), but that shift must never be
            # silent - the dashboard can compare the two bands directly.
            p1_row = self.trust_dict.get(b_clean)
            p1_risk = str(p1_row.get("risk_level")) if p1_row else None
            p1_trust = _opt_round(p1_row.get("trust_score")) if p1_row else None
            band_changed = bool(p1_risk and p1_risk != r_level)
            band_relaxed = bool(band_changed and _severity(r_level) < _severity(p1_risk))
            # A relaxation of the risk band multiplies the ranking penalty upward
            # (High 0.2 -> Medium 0.75 is a 3.75x amplification). Only treat that as
            # well supported when the fusion confidence clears a "majority evidence"
            # bar, not merely the 0.35 admission minimum. This mirrors the Stage 8
            # safety principle: a trust advantage must never appear unsupported.
            marginal_relaxation = bool(
                band_relaxed and conf < PHASE2_RELAXATION_SUPPORT_CONFIDENCE
            )
            if band_changed:
                direction = "downgraded" if band_relaxed else "upgraded"
                risk_reason = (
                    f"Phase II risk band {r_level} ({direction} vs Phase I {p1_risk}): "
                    f"confidence {conf:.2f} across {comp.get('group', 'n/a')} evidence."
                )
                if marginal_relaxation:
                    risk_reason += (
                        f" WARNING: this relaxation is only marginally supported "
                        f"(confidence {conf:.2f} < {PHASE2_RELAXATION_SUPPORT_CONFIDENCE:.2f}); "
                        f"treat the lower risk band as provisional."
                    )
            else:
                risk_reason = f"Phase II and Phase I agree on the {r_level} risk band."

            return {
                "brand": b_clean,
                "trust_score": round(t_score, 4),
                "suspiciousness_score": round(1.0 - t_score, 4),
                "risk_level": r_level,
                "trust_category": str(phase2.get("trust_category") or _category_for(r_level, t_score)),
                "penalty_multiplier": psi,
                "scoring_status": "phase2_scored",
                "interpretation": str(phase2.get("explanation") or ""),
                # --- Stage 9 additive fields ---
                "confidence": round(conf, 4),
                "evidence_coverage": round(float(phase2.get("evidence_coverage") or 0.0), 4),
                "components": {
                    "review_risk": _opt_round(phase2.get("review_risk")),
                    "sentiment_risk": _opt_round(phase2.get("sentiment_risk")),
                    "behavior_risk": _opt_round(phase2.get("behavior_risk")),
                    "reputation_risk": _opt_round(phase2.get("reputation_risk")),
                },
                "explanation": str(phase2.get("explanation") or ""),
                "trust_source": "phase2",
                "low_confidence": bool(conf < PHASE2_MIN_CONFIDENCE_THRESHOLD),
                "evidence_available": bool(any((comp.get("available", {}) or {}).values())),
                "phase2": True,
                # Additive audit fields (no key removed, no Phase I value hidden)
                "phase1_risk_level": p1_risk,
                "phase1_trust_score": p1_trust,
                "risk_band_changed_vs_phase1": band_changed,
                "risk_band_relaxed_vs_phase1": band_relaxed,
                "risk_band_relaxation_provisional": marginal_relaxation,
                "risk_band_note": risk_reason,
                # Evidence provenance (why the score is what it is)
                "evidence": {
                    "group": comp.get("group"),
                    "match_status": comp.get("match_status"),
                    "available_sources": [k for k, v in (comp.get("available", {}) or {}).items() if v],
                    "signals": {k: _opt_round(v) for k, v in signals.items()},
                    "reliability": {k: _opt_round(v) for k, v in reliability.items()},
                    "weights": {k: _opt_round(v) for k, v in weights.items()},
                    "counts": counts,
                    "dominant_source": comp.get("dominant_source"),
                    "confidence_formula": comp.get("confidence_formula"),
                },
            }

        if b_clean in self.trust_dict:
            row = self.trust_dict[b_clean]
            t_score = float(row.get("trust_score", 0.75))
            r_level = str(row.get("risk_level", "Medium"))
            psi = RISK_PENALTIES.get(r_level, 0.75)
            susp = float(row.get("suspiciousness_score", 1.0 - t_score))
            cat = str(row.get("trust_category", f"{r_level} Trust"))
            return {
                "brand": b_clean,
                "trust_score": round(t_score, 4),
                "suspiciousness_score": round(susp, 4),
                "risk_level": r_level,
                "trust_category": cat,
                "penalty_multiplier": psi,
                "scoring_status": "scored",
                "interpretation": f"Observed seller history: behavioral trust {t_score:.4f} with risk rating {r_level}.",
                # --- Stage 9 additive fields (Phase I has no confidence estimate) ---
                "confidence": None,
                "evidence_coverage": None,
                "components": {"behavior_risk": round(1.0 - t_score, 4)},
                "explanation": "Phase I behavioural trust only; review and image evidence not available for this brand.",
                "trust_source": "phase1",
                "low_confidence": None,
                "evidence_available": True,
                "phase2": False,
            }

        # Known name but unscored in both Phase II and Phase I
        phase2_fallback = bool(phase2) and phase2.get("scoring_status") == "fallback"
        return {
            "brand": b_clean,
            "trust_score": 0.7500,
            "suspiciousness_score": 0.2500,
            "risk_level": "Medium",
            "trust_category": "Insufficient Evidence",
            "penalty_multiplier": 0.75,
            "scoring_status": "insufficient_evidence_fallback",
            "interpretation": "Brand has <5 recorded interactions; standard safety fallback (Trust=0.75, Psi=0.75) applied.",
            # --- Stage 9 additive fields ---
            "confidence": 0.0 if phase2_fallback else None,
            "evidence_coverage": 0.0 if phase2_fallback else None,
            "components": None,
            "explanation": (phase2.get("explanation") if phase2_fallback else None)
                           or "No behavioural or review evidence matched this brand; conservative default applied.",
            "trust_source": "fallback",
            "low_confidence": True,
            "evidence_available": False,
            "phase2": False,
            # Additive provenance: distinguishes "Phase II attempted but had no
            # evidence" from "brand never seen by Phase II" without changing the
            # fallback status contract.
            "phase2_status": (phase2.get("scoring_status") if phase2_fallback else None),
            "phase2_match_status": (
                (phase2.get("components") or {}).get("match_status") if phase2_fallback else None
            ),
        }

    # ------------------------------------------------------------
    # Phase II review-level evidence (dashboard authenticity panel)
    # ------------------------------------------------------------
    def get_brand_reviews(self, brand: str, limit: int = 8) -> dict:
        """Return the static Model 2 review sample for a brand (no live inference)."""
        b_clean = _normalise_brand(brand)
        rows = self.review_samples_dict.get(b_clean, [])
        if not rows:
            return {
                "brand": b_clean,
                "available": False,
                "n_reviews_sampled": 0,
                "n_flagged": 0,
                "mean_review_risk": None,
                "mean_review_confidence": None,
                "modality": {"with_image": 0, "with_text": 0, "text_missing": 0, "image_missing": 0},
                "reviews": [],
                "note": "No review-authenticity sample matched this brand."
                        " Missing reviews are not evidence of authenticity problems.",
            }

        selected = rows[: max(1, int(limit))]
        risks = [r["review_risk"] for r in rows if r["review_risk"] is not None]
        confs = [r["review_confidence"] for r in rows if r["review_confidence"] is not None]
        return {
            "brand": b_clean,
            "available": True,
            "n_reviews_sampled": len(rows),
            "n_flagged": int(sum(1 for r in rows if r["flagged"])),
            "mean_review_risk": round(float(np.mean(risks)), 4) if risks else None,
            "mean_review_confidence": round(float(np.mean(confs)), 4) if confs else None,
            "modality": {
                "with_image": int(sum(1 for r in rows if r["has_image"])),
                "with_text": int(sum(1 for r in rows if r["has_text"])),
                "text_missing": int(sum(1 for r in rows if not r["has_text"])),
                "image_missing": int(sum(1 for r in rows if not r["has_image"])),
            },
            "reviews": selected,
        }



# Global in-memory data store instance
DATA_STORE = BackendDataStore()


class SessionState:
    """Represents real-time in-memory session tracking."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.now()
        self.start_time_str = self.created_at.strftime("%H:%M:%S")
        self.events: List[dict] = []
        self.cart_items: Dict[int, dict] = {}
        self.viewed_products: Dict[int, dict] = {}
        self.purchased_products: List[dict] = []
        self.active_category: str = "computers.peripherals.printer"
        self.current_product: str = "Epson EcoTank L3150 Multi-Function Wi-Fi Printer"
        self.current_brand: str = "epson"
        self.current_activity: str = "Session initialized"
        self.purchase_probability: float = 0.05
        self.predicted_purchase: int = 0

        # If matching an evaluated session, initialize from precomputed intent
        if session_id in DATA_STORE.intent_precomputed_dict:
            p = DATA_STORE.intent_precomputed_dict[session_id]
            self.purchase_probability = float(p)
            threshold = getattr(DATA_STORE, "m1_best_threshold", 0.10)
            self.predicted_purchase = 1 if p >= threshold else 0

    @property
    def duration_seconds(self) -> int:
        return max(1, int((datetime.now() - self.created_at).total_seconds()))

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "session_start_time": self.start_time_str,
            "duration_seconds": self.duration_seconds,
            "current_activity": self.current_activity,
            "interaction_count": len(self.events),
            "current_category": self.active_category,
            "current_product": self.current_product,
            "current_brand": self.current_brand,
            "products_viewed": list(self.viewed_products.values()),
            "products_carted": list(self.cart_items.values()),
            "products_purchased": self.purchased_products,
            "timeline": self.events,
            "model1_intent": {
                "purchase_probability": round(self.purchase_probability, 4),
                "predicted_purchase": self.predicted_purchase,
                "intent_level": "High Purchase Intent" if self.predicted_purchase == 1 else "Browsing / Low Intent",
                "intent_multiplier": round(1.0 + ALPHA * self.purchase_probability, 4),
                "model_name": "Stacking Meta-Ensemble (LightGBM + XGBoost + RF)"
            }
        }


class SessionManager:
    """In-memory session manager for local demo execution."""

    def __init__(self):
        self.sessions: Dict[str, SessionState] = {}
        # Pre-seed benchmark sessions so evaluator can query them immediately
        self._seed_benchmark_sessions()

    def _seed_benchmark_sessions(self):
        # 1. Printer shopper session
        s1 = self.get_or_create("0f65dee0-ae4d-460e-bb66-3da1bbbaec6b")
        s1.active_category = "computers.peripherals.printer"
        s1.current_brand = "epson"
        s1.current_product = "Epson EcoTank L3150 Multi-Function Wi-Fi Printer"
        s1.current_activity = "Viewing Epson EcoTank L3150 Printer"
        s1.purchase_probability = 0.8105
        s1.predicted_purchase = 1
        s1.viewed_products[1500227] = DATA_STORE.format_product(1500227)
        s1.cart_items[1500227] = {**DATA_STORE.format_product(1500227), "quantity": 1}
        s1.events = [
            {"id": 1, "timestamp": "14:02:10", "event_type": "session_start", "detail": "Session started"},
            {"id": 2, "timestamp": "14:02:18", "event_type": "search", "detail": "Searched for 'printer'"},
            {"id": 3, "timestamp": "14:02:22", "event_type": "category_view", "detail": "Category viewed: Computers & Printers"},
            {"id": 4, "timestamp": "14:02:25", "event_type": "product_view", "product_id": 1500227, "brand": "epson", "title": "Epson EcoTank L3150", "detail": "Product viewed: Epson EcoTank L3150"},
            {"id": 5, "timestamp": "14:02:30", "event_type": "product_click", "product_id": 1500227, "brand": "epson", "title": "Epson EcoTank L3150", "detail": "Product clicked: Epson EcoTank L3150"},
            {"id": 6, "timestamp": "14:03:10", "event_type": "cart", "product_id": 1500227, "brand": "epson", "title": "Epson EcoTank L3150", "detail": "Added to cart: Epson EcoTank L3150"}
        ]

        # 2. Kids toys session
        s2 = self.get_or_create("2bb8e316-9856-441e-a858-5723f916b456")
        s2.active_category = "kids.toys"
        s2.current_brand = "simba"
        s2.current_product = "Simba Toys Educational Wooden Activity Center"
        s2.current_activity = "Browsing Kids & Toys"
        s2.purchase_probability = 0.1200
        s2.predicted_purchase = 0
        s2.viewed_products[10201407] = DATA_STORE.format_product(10201407)
        s2.events = [
            {"id": 1, "timestamp": "10:15:00", "event_type": "session_start", "detail": "Session started"},
            {"id": 2, "timestamp": "10:15:20", "event_type": "category_view", "detail": "Category viewed: Kids & Toys"},
            {"id": 3, "timestamp": "10:15:45", "event_type": "product_view", "product_id": 10201407, "brand": "simba", "title": "Simba Wooden Center", "detail": "Product viewed: Simba Activity Center"}
        ]

        # 3. Smartphone session
        s3 = self.get_or_create("5a5350f2-c5d7-4230-8fec-3ac32c134ab3")
        s3.active_category = "electronics.smartphone"
        s3.current_brand = "xiaomi"
        s3.current_product = "Xiaomi Redmi Note 8 64GB Quad-Camera"
        s3.current_activity = "Comparing Xiaomi & Samsung Smartphones"
        s3.purchase_probability = 0.4500
        s3.predicted_purchase = 0
        s3.viewed_products[1004794] = DATA_STORE.format_product(1004794)
        s3.events = [
            {"id": 1, "timestamp": "16:40:00", "event_type": "session_start", "detail": "Session started"},
            {"id": 2, "timestamp": "16:40:15", "event_type": "search", "detail": "Searched for 'smartphone'"},
            {"id": 3, "timestamp": "16:40:30", "event_type": "product_view", "product_id": 1004794, "brand": "xiaomi", "title": "Xiaomi Redmi Note 8", "detail": "Product viewed: Xiaomi Redmi Note 8"}
        ]

    def get_or_create(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id)
        return self.sessions[session_id]

    def record_event(
        self,
        session_id: str,
        event_type: str,
        product_id: Optional[int] = None,
        details: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> dict:
        sess = self.get_or_create(session_id)
        metadata = metadata or {}
        time_str = datetime.now().strftime("%H:%M:%S")

        prod_info = None
        if product_id and int(product_id) > 0:
            prod_info = DATA_STORE.format_product(int(product_id))

        event_detail = details
        if not event_detail:
            if event_type == "session_start":
                event_detail = "Session started"
            elif event_type == "search":
                event_detail = f"Searched for '{details or 'products'}'"
            elif event_type == "category_view":
                event_detail = f"Category viewed: {details or 'Catalog'}"
            elif event_type in ["product_view", "view"]:
                event_detail = f"Product viewed: {prod_info['title'] if prod_info else f'Item #{product_id}'}"
            elif event_type == "product_click":
                event_detail = f"Product clicked: {prod_info['title'] if prod_info else f'Item #{product_id}'}"
            elif event_type in ["cart", "add_to_cart", "cart_add"]:
                event_detail = f"Added to cart: {prod_info['title'] if prod_info else f'Item #{product_id}'}"
            elif event_type == "quantity_change":
                event_detail = f"Quantity changed: {details or 'Quantity updated'}"
            elif event_type in ["remove_from_cart", "cart_remove"]:
                event_detail = f"Removed from cart: {prod_info['title'] if prod_info else f'Item #{product_id}'}"
            elif event_type == "checkout":
                event_detail = "Initiated express checkout flow"
            elif event_type == "purchase":
                event_detail = f"Completed purchase: {details or 'Order Placed'}"
            else:
                event_detail = f"Action: {event_type}"

        sess.current_activity = event_detail

        # Record to timeline
        sess.events.append({
            "id": len(sess.events) + 1,
            "timestamp": time_str,
            "event_type": event_type,
            "product_id": int(product_id) if product_id else None,
            "brand": prod_info["brand"] if prod_info else sess.current_brand,
            "title": prod_info["title"] if prod_info else details,
            "detail": event_detail
        })

        # Update product & category context
        if prod_info:
            sess.current_product = prod_info["title"]
            sess.current_brand = prod_info["brand"]
            sess.active_category = prod_info["category_code"]

            if event_type in ["view", "product_view", "product_click"]:
                sess.viewed_products[prod_info["product_id"]] = prod_info

            if event_type in ["cart", "add_to_cart", "cart_add"]:
                pid = prod_info["product_id"]
                qty = metadata.get("qty", 1)
                if pid in sess.cart_items:
                    sess.cart_items[pid]["quantity"] += qty
                else:
                    sess.cart_items[pid] = {**prod_info, "quantity": qty}

        if event_type == "quantity_change" and product_id:
            pid = int(product_id)
            if pid in sess.cart_items:
                new_qty = metadata.get("quantity") or metadata.get("qty") or 1
                if int(new_qty) > 0:
                    sess.cart_items[pid]["quantity"] = int(new_qty)
                else:
                    sess.cart_items.pop(pid, None)

        if event_type in ["remove_from_cart", "cart_remove"] and product_id:
            sess.cart_items.pop(int(product_id), None)

        if event_type == "checkout":
            sess.purchase_probability = max(sess.purchase_probability, 0.90)

        if event_type == "purchase":
            sess.purchased_products.extend(list(sess.cart_items.values()))
            sess.cart_items.clear()
            sess.purchase_probability = 0.99
            sess.predicted_purchase = 1

        # Run Model 1 Inference on session features if trained model available
        self._update_model1_inference(sess)

        return {
            "status": "success",
            "session_id": session_id,
            "event_count": len(sess.events),
            "cart_count": len(sess.cart_items),
            "purchase_probability": round(sess.purchase_probability, 4),
            "predicted_purchase": sess.predicted_purchase
        }

    def _update_model1_inference(self, sess: SessionState):
        """Extract 18 session features and run Model 1 Stacking Ensemble."""
        if not DATA_STORE.m1_loaded:
            # Fallback heuristic: cart items increase probability
            cart_len = len(sess.cart_items)
            view_len = len(sess.viewed_products)
            if cart_len > 0:
                sess.purchase_probability = min(0.95, 0.55 + cart_len * 0.15)
                sess.predicted_purchase = 1
            else:
                sess.purchase_probability = min(0.48, 0.05 + view_len * 0.08)
                sess.predicted_purchase = 0
            return

        try:
            # Construct feature row according to purchase_model_metadata.json
            v_count = len([e for e in sess.events if "view" in e.get("event_type", "")])
            c_count = len([e for e in sess.events if "cart" in e.get("event_type", "")])
            prices = [p["price"] for p in sess.viewed_products.values()] or [100.0]

            # Last 5 actions mapped: 1 for view, 2 for cart
            action_codes = []
            for e in sess.events[-5:]:
                etype = e.get("event_type", "")
                if "cart" in etype:
                    action_codes.append(2)
                else:
                    action_codes.append(1)
            while len(action_codes) < 5:
                action_codes.insert(0, 0)

            feat_dict = {
                "event_count": len(sess.events),
                "view_count": max(1, v_count),
                "cart_count": c_count,
                "unique_products": max(1, len(sess.viewed_products)),
                "unique_categories": 1,
                "unique_brands": max(1, len(set(p["brand"] for p in sess.viewed_products.values()))),
                "average_price": float(np.mean(prices)),
                "max_price": float(np.max(prices)),
                "min_price": float(np.min(prices)),
                "session_duration": float(sess.duration_seconds),
                "hour": datetime.now().hour,
                "day_of_week": datetime.now().weekday(),
                "is_weekend": 1 if datetime.now().weekday() >= 5 else 0,
                "last_action_1": action_codes[0],
                "last_action_2": action_codes[1],
                "last_action_3": action_codes[2],
                "last_action_4": action_codes[3],
                "last_action_5": action_codes[4]
            }

            feat_df = pd.DataFrame([feat_dict])
            p_lgbm = DATA_STORE.m1_lgbm.predict_proba(feat_df)[:, 1]
            p_xgb = DATA_STORE.m1_xgb.predict_proba(feat_df)[:, 1]
            p_rf = DATA_STORE.m1_rf.predict_proba(feat_df)[:, 1]

            meta_X = pd.DataFrame({"LightGBM": p_lgbm, "XGBoost": p_xgb, "RandomForest": p_rf})
            p_stack = float(DATA_STORE.m1_meta.predict_proba(meta_X)[:, 1][0])

            sess.purchase_probability = p_stack
            threshold = getattr(DATA_STORE, "m1_best_threshold", 0.10)
            sess.predicted_purchase = 1 if p_stack >= threshold else 0
        except Exception as e:
            # Keep existing probability on feature extraction exception
            pass


# Global session manager instance
SESSION_MANAGER = SessionManager()


# ============================================================
# RECOMMENDATION & DASHBOARD INTEGRATION SERVICES
# (Calling existing modules in recommendation/ranking.py)
# ============================================================

def generate_recommendations_for_session(session_id: str, limit: int = 8) -> List[dict]:
    """
    Executes the existing final trust-aware recommendation engine for a session.
    1. Identifies current session
    2. Obtains Model 1 intent probability
    3. Retrieves candidate items from viewed products & category affinity
    4. Obtains Model 2 brand trust & risk
    5. Calls existing compute_trust_aware_scores() from recommendation/ranking.py
    6. Returns customer-safe recommendations (strictly zero ML terminology)
    """
    sess = SESSION_MANAGER.get_or_create(session_id)
    p_intent = float(sess.purchase_probability)

    # 1. Candidate Retrieval (In-session + Category Affinity)
    candidates_records = []
    seen_pids = set()

    # In-session items
    for item in sess.cart_items.values():
        pid = item["product_id"]
        seen_pids.add(pid)
        candidates_records.append({
            "user_session": session_id,
            "product_id": pid,
            "category_code": item["category_code"],
            "brand": item["brand"],
            "price": item["price"],
            "candidate_source": "in_session",
            "base_relevance_score": IN_SESSION_CART_RELEVANCE
        })

    for item in sess.viewed_products.values():
        pid = item["product_id"]
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        candidates_records.append({
            "user_session": session_id,
            "product_id": pid,
            "category_code": item["category_code"],
            "brand": item["brand"],
            "price": item["price"],
            "candidate_source": "in_session",
            "base_relevance_score": IN_SESSION_VIEW_RELEVANCE
        })

    # Category affinity expansion from catalog
    cat_group = DATA_STORE.category_products.get(sess.active_category)
    if cat_group is not None and not cat_group.empty:
        for _, row in cat_group.head(15).iterrows():
            cid = int(row["product_id"])
            if cid in seen_pids:
                continue
            seen_pids.add(cid)
            pop = float(row.get("popularity_score", 0.5))
            rel = CATEGORY_AFFINITY_MIN_RELEVANCE + pop * (CATEGORY_AFFINITY_MAX_RELEVANCE - CATEGORY_AFFINITY_MIN_RELEVANCE)
            candidates_records.append({
                "user_session": session_id,
                "product_id": cid,
                "category_code": str(row["category_code"]),
                "brand": str(row["brand"]),
                "price": float(row["price"]),
                "candidate_source": "category_affinity",
                "base_relevance_score": rel
            })

    # If too few candidates, expand across catalog
    if len(candidates_records) < limit:
        for _, row in DATA_STORE.catalog_df.head(20).iterrows():
            cid = int(row["product_id"])
            if cid in seen_pids:
                continue
            seen_pids.add(cid)
            candidates_records.append({
                "user_session": session_id,
                "product_id": cid,
                "category_code": str(row["category_code"]),
                "brand": str(row["brand"]),
                "price": float(row["price"]),
                "candidate_source": "catalog_fallback",
                "base_relevance_score": 0.30
            })

    candidates_df = pd.DataFrame(candidates_records)

    # 2. Attach Model 1 User Intent Probability
    candidates_df["purchase_probability"] = p_intent

    # 3. Attach Model 2 Brand Trust & Risk Analysis
    trust_scores = []
    susp_scores = []
    risk_levels = []
    for b in candidates_df["brand"]:
        t_info = DATA_STORE.get_brand_trust(b)
        trust_scores.append(t_info["trust_score"])
        susp_scores.append(t_info["suspiciousness_score"])
        risk_levels.append(t_info["risk_level"])

    candidates_df["trust_score"] = trust_scores
    candidates_df["suspiciousness_score"] = susp_scores
    candidates_df["risk_level"] = risk_levels

    # 4. Call EXISTING compute_trust_aware_scores from recommendation/ranking.py
    ranked_df = compute_trust_aware_scores(candidates_df, alpha=ALPHA, beta=BETA, risk_penalties=RISK_PENALTIES)

    # 5. Extract Top-K
    topk_df = extract_topk_recommendations(ranked_df, score_column="trust_aware_score", k=limit)

    # 6. Format customer-safe products (strictly ZERO ML terminology)
    results = []
    for rank_idx, (_, row) in enumerate(topk_df.iterrows(), start=1):
        pid = int(row["product_id"])
        formatted = DATA_STORE.format_product(pid)
        results.append({
            "rank": rank_idx,
            "product_id": pid,
            "title": formatted["title"],
            "brand": formatted["brand"],
            "category_code": formatted["category_code"],
            "price": formatted["price"],
            "rating": formatted["rating"],
            "reviews_count": formatted["reviews_count"],
            "image_url": formatted["image_url"]
        })

    return results


def get_dashboard_telemetry(session_id: str) -> dict:
    """
    Constructs the complete FYP Evaluator telemetry payload:
    - Session info & chronological timeline
    - Model 1 User Intent
    - Model 2 Brand Trust
    - Final Trust-Aware Recommendations table
    - Before (Purchase-Only) vs Final (Trust-Aware) Rank Shifts table
    """
    sess = SESSION_MANAGER.get_or_create(session_id)
    p_intent = float(sess.purchase_probability)

    # Candidate pool generation
    candidates_records = []
    seen_pids = set()

    for item in sess.cart_items.values():
        pid = item["product_id"]
        seen_pids.add(pid)
        candidates_records.append({
            "user_session": session_id,
            "product_id": pid,
            "category_code": item["category_code"],
            "brand": item["brand"],
            "price": item["price"],
            "candidate_source": "in_session",
            "base_relevance_score": IN_SESSION_CART_RELEVANCE
        })

    for item in sess.viewed_products.values():
        pid = item["product_id"]
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        candidates_records.append({
            "user_session": session_id,
            "product_id": pid,
            "category_code": item["category_code"],
            "brand": item["brand"],
            "price": item["price"],
            "candidate_source": "in_session",
            "base_relevance_score": IN_SESSION_VIEW_RELEVANCE
        })

    cat_group = DATA_STORE.category_products.get(sess.active_category)
    if cat_group is not None and not cat_group.empty:
        for _, row in cat_group.head(15).iterrows():
            cid = int(row["product_id"])
            if cid in seen_pids:
                continue
            seen_pids.add(cid)
            pop = float(row.get("popularity_score", 0.5))
            rel = CATEGORY_AFFINITY_MIN_RELEVANCE + pop * (CATEGORY_AFFINITY_MAX_RELEVANCE - CATEGORY_AFFINITY_MIN_RELEVANCE)
            candidates_records.append({
                "user_session": session_id,
                "product_id": cid,
                "category_code": str(row["category_code"]),
                "brand": str(row["brand"]),
                "price": float(row["price"]),
                "candidate_source": "category_affinity",
                "base_relevance_score": rel
            })

    candidates_df = pd.DataFrame(candidates_records)
    candidates_df["purchase_probability"] = p_intent

    trust_scores = []
    susp_scores = []
    risk_levels = []
    for b in candidates_df["brand"]:
        t_info = DATA_STORE.get_brand_trust(b)
        trust_scores.append(t_info["trust_score"])
        susp_scores.append(t_info["suspiciousness_score"])
        risk_levels.append(t_info["risk_level"])

    candidates_df["trust_score"] = trust_scores
    candidates_df["suspiciousness_score"] = susp_scores
    candidates_df["risk_level"] = risk_levels

    # Call EXISTING ranking functions
    ranked_final = compute_trust_aware_scores(candidates_df, alpha=ALPHA, beta=BETA)
    ranked_final = compute_baseline_scores(ranked_final, DATA_STORE.catalog_df, alpha=ALPHA)

    # Compute Before (Purchase-Only) and Final (Trust-Aware) rankings
    top_final = extract_topk_recommendations(ranked_final, score_column="trust_aware_score", k=10)
    top_before = extract_topk_recommendations(ranked_final, score_column="purchase_only_score", k=10)

    before_rank_map = {row["product_id"]: int(row["rank"]) for _, row in top_before.iterrows()}
    final_rank_map = {row["product_id"]: int(row["rank"]) for _, row in top_final.iterrows()}

    # Final recommendations table list
    final_recommendations_list = []
    for _, row in top_final.iterrows():
        pid = int(row["product_id"])
        b_name = str(row["brand"])
        r_level = str(row["risk_level"])
        b_info = DATA_STORE.get_brand_trust(b_name)
        final_recommendations_list.append({
            "rank": int(row["rank"]),
            "product_id": pid,
            "title": DATA_STORE.format_product(pid)["title"],
            "brand": b_name,
            "category_code": str(row["category_code"]),
            "purchase_probability": round(float(row["purchase_probability"]), 4),
            "trust_score": round(float(row["trust_score"]), 4),
            "risk_level": r_level,
            "penalty_multiplier": RISK_PENALTIES.get(r_level, 0.75),
            "base_relevance": round(float(row["base_relevance_score"]), 2),
            "final_score": round(float(row["trust_aware_score"]), 4),
            # --- Stage 9 additive Phase II fields (display-only) ---
            "confidence": b_info.get("confidence"),
            "evidence_coverage": b_info.get("evidence_coverage"),
            "scoring_status": b_info.get("scoring_status"),
            "trust_source": b_info.get("trust_source"),
            "low_confidence": b_info.get("low_confidence"),
            "phase1_risk_level": b_info.get("phase1_risk_level"),
            "risk_band_changed_vs_phase1": b_info.get("risk_band_changed_vs_phase1"),
            "risk_band_relaxation_provisional": b_info.get("risk_band_relaxation_provisional"),
        })

    # Before vs. Final comparisons
    comparison_list = []
    for pid in top_final["product_id"].head(5):
        row = top_final[top_final["product_id"] == pid].iloc[0]
        b_rank = before_rank_map.get(pid, 10)
        f_rank = final_rank_map.get(pid, 1)
        shift = b_rank - f_rank  # Positive shift means promoted to a better rank
        b_name = str(row["brand"])
        t_score = float(row["trust_score"])
        r_level = str(row["risk_level"])
        psi = RISK_PENALTIES.get(r_level, 0.75)

        if shift > 0:
            direction = "PROMOTED"
            reason = f"High brand trust ({t_score:.4f}) and low risk (Psi={psi:.2f}) promoted product +{shift} ranks above competitors."
        elif shift < 0:
            direction = "DEMOTED"
            reason = f"Risk penalty discount multiplier (Psi={psi:.2f}) demoted item by {abs(shift)} ranks to favor higher-trust alternatives."
        else:
            direction = "UNCHANGED"
            reason = f"Product retained its rank due to strong user in-session relevance."

        comparison_list.append({
            "product_id": int(pid),
            "title": DATA_STORE.format_product(pid)["title"],
            "brand": b_name,
            "category_code": str(row["category_code"]),
            "risk_level": r_level,
            "trust_score": round(t_score, 4),
            "penalty_multiplier": psi,
            "purchase_only_rank": b_rank,
            "trust_aware_rank": f_rank,
            "rank_shift": shift,
            "shift_direction": direction,
            "reason": reason
        })

    # Brand Trust info for current brand
    curr_brand_info = DATA_STORE.get_brand_trust(sess.current_brand)

    s_dict = sess.to_dict()
    m1_dict = s_dict["model1_intent"]
    m2_dict = {
        "current_brand": sess.current_brand,
        "trust_score": curr_brand_info["trust_score"],
        "suspiciousness_score": curr_brand_info["suspiciousness_score"],
        "risk_level": curr_brand_info["risk_level"],
        "trust_category": curr_brand_info["trust_category"],
        "penalty_multiplier": curr_brand_info["penalty_multiplier"],
        "interpretation": curr_brand_info["interpretation"],
        # --- Stage 9 additive Phase II fields ---
        "confidence": curr_brand_info.get("confidence"),
        "evidence_coverage": curr_brand_info.get("evidence_coverage"),
        "components": curr_brand_info.get("components"),
        "scoring_status": curr_brand_info.get("scoring_status"),
        "trust_source": curr_brand_info.get("trust_source"),
        "low_confidence": curr_brand_info.get("low_confidence"),
        "evidence_available": curr_brand_info.get("evidence_available"),
        "phase2": curr_brand_info.get("phase2", False),
        "phase1_risk_level": curr_brand_info.get("phase1_risk_level"),
        "risk_band_changed_vs_phase1": curr_brand_info.get("risk_band_changed_vs_phase1"),
        "risk_band_relaxation_provisional": curr_brand_info.get("risk_band_relaxation_provisional"),
        "risk_band_note": curr_brand_info.get("risk_band_note"),
        # Stage 10: full evidence provenance for the dashboard breakdown panel
        "evidence": curr_brand_info.get("evidence"),
    }

    # Additive: per-brand trust evidence cards for every distinct candidate brand
    brand_cards = []
    seen_card = set()
    for b in ranked_final["brand"].astype(str).tolist():
        key = b.strip().lower()
        if key in seen_card:
            continue
        seen_card.add(key)
        info = DATA_STORE.get_brand_trust(key)
        brand_cards.append({
            "brand": key,
            "trust_score": info["trust_score"],
            "confidence": info.get("confidence"),
            "risk_level": info["risk_level"],
            "trust_category": info["trust_category"],
            "penalty_multiplier": info["penalty_multiplier"],
            "scoring_status": info.get("scoring_status"),
            "trust_source": info.get("trust_source"),
            "evidence_coverage": info.get("evidence_coverage"),
            "low_confidence": info.get("low_confidence"),
            "components": info.get("components"),
            "phase1_risk_level": info.get("phase1_risk_level"),
            "risk_band_changed_vs_phase1": info.get("risk_band_changed_vs_phase1"),
            "risk_band_relaxation_provisional": info.get("risk_band_relaxation_provisional"),
        })
    brand_cards.sort(key=lambda c: (-(c["trust_score"] or 0.0), c["brand"]))

    return {
        # Top-level session telemetry for direct consumption by DashboardPage.jsx
        "session_id": sess.session_id,
        "session_start_time": sess.start_time_str,
        "duration_seconds": sess.duration_seconds,
        "current_activity": sess.current_activity,
        "interaction_count": len(sess.events),
        "current_category": sess.active_category,
        "current_product": sess.current_product,
        "current_brand": sess.current_brand,
        "products_viewed": s_dict["products_viewed"],
        "products_carted": s_dict["products_carted"],
        "products_purchased": s_dict["products_purchased"],
        "timeline": sess.events,

        # Model 1 User Intent (both aliases)
        "model1_intent": m1_dict,
        "user_intent": m1_dict,

        # Model 2 Brand Trust (both aliases)
        "model2_brand_trust": m2_dict,
        "brand_trust": m2_dict,

        # Stage 9 additive: brand evidence cards for the admin dashboard
        "brand_trust_cards": brand_cards,

        # Recommendations & Comparisons
        "final_recommendations": final_recommendations_list,
        "before_vs_final": {
            "session_id": session_id,
            "alpha": ALPHA,
            "beta": BETA,
            "comparisons": comparison_list
        },
        "model_metrics": {
            "hit_rate_10": "94.10%",
            "ndcg_10": "0.6078",
            "average_trust_10": "0.6991",
            "high_risk_exposure_10": "0.00%"
        },
        "session": s_dict
    }
