"""Stage 9 backend smoke test: exercises every additive Phase II surface."""
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import uvicorn  # noqa: E402

from backend.main import app  # noqa: E402
from backend.service import DATA_STORE  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} :: {detail}")


sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
for _ in range(240):
    time.sleep(0.25)
    if server.started:
        break
assert server.started, "server did not start"
BASE = f"http://127.0.0.1:{port}"


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


print("\n== health ==")
st, h = get("/api/health")
check("health 200", st == 200)
check("health phase2 flags", h["models"].get("model1_phase2") is True
      and h["models"].get("model2_multimodal") is True, str(h["models"]))
check("health keeps phase1 flags", all(k in h["models"] for k in
      ["model1_user_intent", "model2_brand_trust", "product_catalog", "recommendation_engine"]))
check("health phase2 block", h["phase2"]["trust_table_scored_brands"] == 868,
      json.dumps(h["phase2"]["trust_table_scored_brands"]))

print("\n== brand trust detail ==")
st, canon = get("/api/admin/brand-trust/canon")
check("phase2 brand 200", st == 200)
check("phase2 brand new fields", all(k in canon for k in
      ["confidence", "evidence_coverage", "components", "scoring_status", "explanation"]))
check("phase2 brand penalty from risk band",
      canon["penalty_multiplier"] == {"Low": 1.0, "Medium": 0.75, "High": 0.2}[canon["risk_level"]],
      f"{canon['risk_level']} -> {canon['penalty_multiplier']}")
check("phase2 brand components complete",
      set(canon["components"]) == {"review_risk", "sentiment_risk", "behavior_risk", "reputation_risk"})
check("phase2 trust range", 0.0 <= canon["trust_score"] <= 1.0)
check("phase2 confidence range", 0.0 <= canon["confidence"] <= 1.0)
check("phase2 suspiciousness complements trust",
      abs(canon["suspiciousness_score"] - (1.0 - canon["trust_score"])) < 1e-6)

st, case = get("/api/admin/brand-trust/a-case")
check("phase2 fallback keeps fallback status", st == 200
      and case["scoring_status"] == "insufficient_evidence_fallback", case["scoring_status"])
check("phase2 fallback provenance exposed additively",
      case.get("phase2_status") == "fallback" and case.get("phase2_match_status") == "unmatched",
      f"{case.get('phase2_status')}/{case.get('phase2_match_status')}")
check("phase2 fallback flagged zero-confidence",
      case["trust_score"] == 0.75 and case["confidence"] == 0.0 and bool(case["display_note"]),
      case["display_note"])

st, unk = get("/api/admin/brand-trust/unknown")
check("unknown brand fallback unchanged",
      st == 200 and unk["trust_score"] == 0.5 and unk["penalty_multiplier"] == 0.75
      and unk["scoring_status"] == "unbranded_fallback", unk["interpretation"])

st, ghost = get("/api/admin/brand-trust/zzz-not-a-brand")
check("insufficient-evidence fallback unchanged",
      st == 200 and ghost["trust_score"] == 0.75 and ghost["scoring_status"] == "insufficient_evidence_fallback")

st, hug = get("/api/admin/brand-trust/huggies")
check("Phase II risk-band change is audited, not silent",
      hug["risk_level"] == "Medium" and hug.get("phase1_risk_level") == "High"
      and hug.get("risk_band_changed_vs_phase1") is True
      and "downgraded" in (hug.get("risk_band_note") or ""),
      hug.get("risk_band_note"))
st, lg = get("/api/admin/brand-trust/lg")
check("Phase II improvement audited (lg Medium->Low)",
      lg["risk_level"] == "Low" and lg.get("phase1_risk_level") == "Medium"
      and lg.get("risk_band_changed_vs_phase1") is True,
      lg.get("risk_band_note"))
st, can2 = get("/api/admin/brand-trust/canon")
check("unchanged band reports agreement",
      can2.get("risk_band_changed_vs_phase1") is False and can2.get("phase1_risk_level") == can2["risk_level"])
st, opp = get("/api/admin/brand-trust/oppo")
check("oppo High->Medium relaxation is flagged provisional (conf 0.3574 < 0.60)",
      opp["risk_level"] == "Medium" and opp.get("phase1_risk_level") == "High"
      and opp.get("risk_band_relaxed_vs_phase1") is True
      and opp.get("risk_band_relaxation_provisional") is True
      and "provisional" in (opp.get("risk_band_note") or ""),
      f"conf={opp['confidence']}")
st, hugg = get("/api/admin/brand-trust/huggies")
check("huggies High->Medium relaxation is well supported (conf 0.7741 >= 0.60)",
      hugg["risk_level"] == "Medium" and hugg.get("phase1_risk_level") == "High"
      and hugg.get("risk_band_relaxed_vs_phase1") is True
      and hugg.get("risk_band_relaxation_provisional") is False,
      f"conf={hugg['confidence']}")
st, lg2 = get("/api/admin/brand-trust/lg")
check("lg Medium->Low relaxation flagged provisional (conf 0.4209 < 0.60)",
      lg2["risk_level"] == "Low" and lg2.get("risk_band_relaxation_provisional") is True,
      f"conf={lg2['confidence']}")
st, canon3 = get("/api/admin/brand-trust/canon")
check("unchanged band is not relaxation-flagged",
      canon3.get("risk_band_relaxed_vs_phase1") is False
      and canon3.get("risk_band_relaxation_provisional") is False)

print("\n== phase1-only resolution ==")
p1_only = [b for b, v in DATA_STORE.trust_dict.items()
           if b not in DATA_STORE.phase2_trust_dict][:1]
if p1_only:
    b = p1_only[0]
    st, p1 = get(f"/api/admin/brand-trust/{b}")
    check("phase1 fallback path", st == 200 and p1["trust_source"] == "phase1"
          and p1["confidence"] is None and p1["scoring_status"] == "scored", f"{b}: {p1['trust_source']}")
else:
    check("phase1 fallback path", True, "no Phase I-only brand exists (all 765 Phase I brands are in Phase II)")

print("\n== product reviews ==")
st, rev = get("/api/products/1003102/reviews")
check("reviews 200", st == 200)
check("reviews payload shape", all(k in rev for k in
      ["product_id", "brand", "reviews", "modality", "n_flagged", "mean_review_risk"]))
check("reviews sample non-empty for covered brand", rev["available"] and len(rev["reviews"]) > 0,
      f"{rev['brand']} n={len(rev['reviews'])}")
check("reviews carry risk+confidence+flags", all(
    {"review_risk", "review_confidence", "flagged", "has_image", "has_text"} <= set(r)
    for r in rev["reviews"]))
check("reviews modality explicit", set(rev["modality"]) ==
      {"with_image", "with_text", "text_missing", "image_missing"})

st, norev = get("/api/products/1500227/reviews")
check("uncovered brand returns explicit not-available",
      st == 200 and norev["available"] is False and norev["reviews"] == []
      and "not evidence of authenticity problems" in norev["note"], norev["brand"])

st, missing = get("/api/products/999999999/reviews")
check("missing product 404", missing == 404 or st == 404, f"status={st}")

print("\n== recommendations regression ==")
SID = "0f65dee0-ae4d-460e-bb66-3da1bbbaec6b"
st, rec = get(f"/api/recommendations/{SID}")
check("recommendations 200", st == 200)
recs = rec["recommendations"]
check("recommendations non-empty", len(recs) > 0, f"{len(recs)} items")
legacy = {"rank", "product_id", "title", "brand", "category_code", "price", "rating",
          "reviews_count", "image_url"}
check("recommendation schema unchanged (legacy keys intact)", legacy <= set(recs[0]), str(sorted(recs[0])))

print("\n== dashboard additive fields ==")
st, dash = get(f"/api/admin/session-state?session_id={SID}")
check("dashboard 200", st == 200)
m2 = dash["model2_brand_trust"]
check("dashboard brand_trust legacy keys intact", all(
    k in m2 for k in ["current_brand", "trust_score", "suspiciousness_score", "risk_level",
                      "trust_category", "penalty_multiplier", "interpretation"]))
check("dashboard brand_trust new keys", all(
    k in m2 for k in ["confidence", "components", "scoring_status", "trust_source"]), str(sorted(m2)))
check("dashboard brand_trust_cards", len(dash["brand_trust_cards"]) > 0,
      f"{len(dash['brand_trust_cards'])} brands")
check("dashboard recommendation rows additive",
      "confidence" in dash["final_recommendations"][0] and "scoring_status" in dash["final_recommendations"][0])

print("\n== rank comparison regression ==")
st, cmp_ = get(f"/api/admin/rank-comparison?session_id={SID}")
check("rank-comparison 200", st == 200)
check("rank-comparison keys intact", {"session_id", "alpha", "beta", "comparisons"} <= set(cmp_))
if cmp_["comparisons"]:
    check("rank-comparison row keys intact", all(
        k in cmp_["comparisons"][0] for k in
        ["product_id", "title", "brand", "risk_level", "trust_score", "penalty_multiplier",
         "purchase_only_rank", "trust_aware_rank", "rank_shift", "shift_direction", "reason"]))

print("\n== catalog regression ==")
st, prods = get("/api/products?page=1&limit=5")
check("catalog 200", st == 200 and len(prods["products"]) == 5, f"total={prods.get('total')}")
check("catalog product keys intact", {"product_id", "title", "brand", "price", "rating",
                                     "reviews_count", "image_url"} <= set(prods["products"][0]))

server.should_exit = True
time.sleep(0.4)

passed = sum(1 for _, ok, _ in results if ok)
failed = [(n, d) for n, ok, d in results if not ok]
print("\n" + "=" * 70)
print(f"STAGE 9 SMOKE: {passed}/{len(results)} passed, {len(failed)} failed")
for n, d in failed:
    print(f"  FAILED: {n} :: {d}")
print("=" * 70)
raise SystemExit(0 if not failed else 1)
