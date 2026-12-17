"""Streamlit demo for the hybrid recommender.

    .venv/bin/python src/build_artifacts.py      # fits every model, writes artifacts/models.pkl
    .venv/bin/python src/make_summary.py         # headline numbers for the 'Đánh giá' page
    .venv/bin/streamlit run app.py

Two pages: a shop and the offline evaluation. In the shop the visitor browses like on a real site:
"Xem" opens a quick view and appends the product to the session trail, and every shelf re-ranks from
that trail. The same trail follows the visitor when they sign up (guest -> new member), which is the
cold-start hand-off the hybrid system exists for. A panel shows what the system did for the current
user: their group, the router's decision, the module and where the candidates came from.

The dataset has no product names or images, so each product is shown with a generated title (brand +
category), a category-coloured tile and its price. Every recommendation carries the evidence that is
actually true for it instead of a raw model score, which is not comparable across modules.
"""
import html
import json
import math
import pickle
import re
import sys
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))  # classes must be importable to unpickle

st.set_page_config(page_title="Hệ gợi ý lai · TMĐT", page_icon="🛍️", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource
def load():
    with open(ROOT / "artifacts" / "models.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def derived():
    a = load()
    has_rule = {next(iter(x)) for x in a["fbt"]._prod_idx if len(x) == 1}
    pop_pct = a["catalog"]["n_events"].rank(ascending=False, pct=True)  # 0..1, small = very popular
    return has_rule, pop_pct


A = load()
catalog: pd.DataFrame = A["catalog"]
HAS_RULE, POP_PCT = derived()
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text()) if (ROOT / "results" / "summary.json").exists() else None

# curated cases that show the system well
EX_SESSION, EX_CART = [1004739, 1005104], [1004863, 5100566]
EX_USERS = [513019400, 576536641]
UNSEEN_ID = -1
PERSONAS = ["Khách vãng lai", "Thành viên mới", "Thành viên cũ"]
GUEST, NEW, MEMBER = PERSONAS

ICON = {"electronics": "📱", "appliances": "🏠", "computers": "💻", "apparel": "👟", "furniture": "🛋️", "auto": "🚗",
        "construction": "🔧", "kids": "🧸", "accessories": "👜", "sport": "🏅", "medicine": "💊",
        "country_yard": "🌿", "stationery": "✏️"}
EVENT = {"view": ("👁️ xem", "gray"), "cart": ("🛒 thêm giỏ", "orange"), "purchase": ("✅ đã mua", "green")}
RANK = {"view": 1, "cart": 2, "purchase": 3}
ENGINE_NAME = {"ltr": "LightGBM re-ranker", "hybrid": "Co-visitation → Item2Vec", "covisit": "Co-visitation", "item2vec": "Item2Vec"}
MODULE_NAME = {"PopularRecent": "Thịnh hành 7 ngày", "PopularByCategory": "Phổ biến theo danh mục", "ALS": "ALS",
               "ContentBased": "Content-based"}
SOURCE_NAME = {"ALSRecommender": "ALS", "ContentBased": "Content", "PopularRecent": "Thịnh hành", "RepeatModel": "Nhắc lại",
               "TypedCoVisit": "Co-vis click→mua"}
REASON_BADGE = {"Bạn đã xem trước đó": ("Xem lại", "gray"),
                "Người xem sản phẩm này cũng xem": ("Người xem cùng cũng xem", "green"),
                "Vì bạn đang xem sản phẩm tương tự": ("Tương tự (Item2Vec)", "blue"),
                "Đang thịnh hành": ("Thịnh hành", "orange")}
RULE = "Thường được mua cùng"


FUSION_PART = {"ALS": "ALS", "Content": "content-based", "Trending": "thịnh hành"}


def module_name(key: str) -> str:
    """'Fusion(ALS×1, Content×1, Trending×1)' -> 'ALS + content-based + thịnh hành (hợp nhất thứ hạng)'."""
    if key.startswith("Fusion"):
        parts = re.findall(r"(ALS|Content|Trending)×\d+", key)
        return " + ".join(FUSION_PART[x] for x in parts) + " (hợp nhất thứ hạng)"
    return MODULE_NAME.get(key, key)


def live_module_name(group: str) -> str:
    """Module the demo runs for a group: the routing's choice, plus the repeat module (event type + time) and the
    click->buy co-visitation (new products) if built in."""
    name = module_name(A["routing"][group])
    if group in A.get("repeat_weights", {}):
        name += " + nhắc lại theo loại sự kiện và thời gian"
    if group in A.get("typed_weights", {}):
        name += " + co-visitation click→mua (sản phẩm mới)"
    return name


def leaves(m) -> list:
    """Base recommenders under a (possibly nested) RankFusion."""
    return [x for c in m.models for x in leaves(c)] if hasattr(m, "models") else [m]


# ---------------------------------------------------------------- product presentation
@st.cache_resource
def _meta_cache() -> dict:
    return {}


def meta(pid: int) -> dict:
    """Display fields for a product. Cached across reruns: app.py re-executes on every click, so a
    functools cache on a function defined here would start empty each time."""
    cache = _meta_cache()
    if pid not in cache:
        cache[pid] = _meta(pid)
    return cache[pid]


def _meta(pid: int) -> dict:
    if pid not in catalog.index:
        return {"pid": pid, "title": f"Sản phẩm #{pid}", "price": 0.0, "icon": "🛍️", "hue": None, "cat": None,
                "brand": None, "leaf": None, "known": False, "cat_id": None}
    r = catalog.loc[pid]
    brand = None if r.brand in ("unknown", None) or pd.isna(r.brand) else str(r.brand).title()
    code = None if r.category_code in ("unknown", None) or pd.isna(r.category_code) else str(r.category_code)
    leaf = code.split(".")[-1].replace("_", " ").title() if code else None
    title = " · ".join(x for x in (brand, leaf) if x) or f"Sản phẩm #{pid}"
    main = code.split(".")[0] if code else None
    return {"pid": pid, "title": title, "price": float(r.price), "icon": ICON.get(main, "🛍️") if main else "🛍️",
            "hue": int(r.category_id) % 360, "cat": main, "brand": brand, "leaf": leaf, "known": code is not None,
            "cat_id": int(r.category_id)}


def esc(x) -> str:
    return html.escape(str(x))


def money(x: float) -> str:
    return f"${x:,.0f}" if x >= 100 else f"${x:,.2f}"


def popularity(pid: int) -> str:
    if pid not in POP_PCT.index:
        return ""
    return f"Top {max(1, math.ceil(POP_PCT[pid] * 100))}% phổ biến"


def tile(m: dict, height: int = 64) -> str:
    bg = f"hsl({m['hue']} 55% 55% / .22)" if m["hue"] is not None else "hsl(0 0% 50% / .14)"
    return (f"<div style='height:{height}px;border-radius:10px;background:{bg};display:flex;align-items:center;"
            f"justify-content:center;font-size:{int(height * .5)}px'>{m['icon']}</div>")


BADGE_HSL = {"green": "142 60% 36%", "blue": "215 80% 48%", "violet": "270 55% 52%", "orange": "26 90% 44%",
             "gray": "0 0% 42%", "red": "0 70% 48%"}


def badge_html(badges) -> str:
    """Inline badges that wrap instead of truncating (st.badge inside narrow columns gets cut off)."""
    out = []
    for t, c in badges:
        h = BADGE_HSL.get(c, BADGE_HSL["gray"])
        out.append(f"<span style='display:inline-block;margin:0 4px 4px 0;padding:1px 7px;border-radius:10px;font-size:11.5px;"
                   f"background:hsl({h} / .14);color:hsl({h});border:1px solid hsl({h} / .35)'>{esc(t)}</span>")
    return "".join(out)


def label(pid: int) -> str:
    m = meta(pid)
    return f"{'★ ' if pid in HAS_RULE else ''}{m['icon']} {m['title']} · {money(m['price'])} · #{pid}"


def match_badges(pid: int, seeds) -> tuple[list, str | None]:
    """Which attributes a recommendation shares with the seed products (category / brand / price band)."""
    m, best, best_n = meta(pid), None, -1
    badges = []
    sm = [meta(s) for s in seeds if s in catalog.index]
    if m["cat_id"] is not None and any(s["cat_id"] == m["cat_id"] for s in sm):
        badges.append(("Cùng danh mục", "green"))
    if m["brand"] and any(s["brand"] == m["brand"] for s in sm):
        badges.append(("Cùng thương hiệu", "blue"))
    if m["price"] and any(s["price"] and 0.7 <= m["price"] / s["price"] <= 1.4 for s in sm):
        badges.append(("Tầm giá gần", "violet"))
    for s in sm:
        n = (s["cat_id"] == m["cat_id"]) + (s["brand"] == m["brand"] and bool(m["brand"]))
        if n > best_n:
            best, best_n = s, n
    return badges, (f"Giống {best['title']}" if best is not None and badges else None)


@st.cache_resource
def build_picker(show_unknown: bool) -> list[int]:
    """Products offered in the search box: those with a bought-together rule first, then by popularity."""
    n_events = catalog["n_events"]
    pk = [p for p in A["demo_products"] if show_unknown or meta(p)["known"]]
    return sorted(pk, key=lambda p: (p not in HAS_RULE, -int(n_events[p])))


# ---------------------------------------------------------------- look & feel
# Colours use translucent fills so the same rules read well in light and dark themes.
CSS = """<style>
[data-testid="stMainBlockContainer"]{padding-top:4.4rem;max-width:1560px}
/* product grid: fills the row evenly instead of fixed-width cards leaving a gap on the right */
[class*="st-key-shelf_"]{display:grid !important;grid-template-columns:repeat(auto-fill,minmax(178px,1fr));gap:.7rem}
[class*="st-key-shelf_"] > div{width:auto !important;min-width:0}
[class*="st-key-shelf_"] > div{height:100%}
/* equal-height cards: the text block grows, so the buttons line up at the bottom of every card in a row */
[class*="st-key-card_"] > [data-testid="stElementContainer"]:first-child{flex:1 1 auto}
[class*="st-key-rowgrid_"]{display:grid !important;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:.5rem}
[class*="st-key-card_"]{transition:transform .15s ease,box-shadow .15s ease,border-color .15s ease;height:100%;
  justify-content:space-between}
[class*="st-key-card_"]:hover{transform:translateY(-2px);border-color:rgba(99,102,241,.55) !important;
  box-shadow:0 6px 18px rgba(0,0,0,.12)}
/* sticky cart column */
[data-testid="stColumn"]:has([class*="st-key-cartpanel"]){align-self:stretch}
[class*="st-key-cartpanel"]{position:sticky;top:4.2rem}
.rs-brand{display:flex;align-items:center;gap:12px}
.rs-logo{width:42px;height:42px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:22px;
  background:linear-gradient(135deg,rgba(99,102,241,.9),rgba(236,72,153,.85))}
.rs-name{font-size:21px;font-weight:700;letter-spacing:-.01em;line-height:1.15}
.rs-sub{font-size:12.5px;opacity:.65}
.rs-sec{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;margin-top:.6rem}
.rs-sec-t{white-space:nowrap;font-size:19px;font-weight:700;letter-spacing:-.01em}
.rs-pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:rgba(127,127,127,.14);opacity:.85}
.rs-sec-c{font-size:13px;opacity:.68;margin-top:2px}
.rs-tile{position:relative;height:58px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:27px}
.rs-rank{position:absolute;top:6px;left:7px;font-size:11px;font-weight:700;min-width:20px;height:20px;padding:0 5px;
  border-radius:999px;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.35);color:#fff}
.rs-leaf{font-size:12px;opacity:.7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rs-title{font-weight:600;font-size:14px;margin-top:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rs-price{font-size:21px;font-weight:700;letter-spacing:-.01em;line-height:1.2}
.rs-meta{font-size:11.5px;opacity:.68;margin:1px 0 5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rs-note{font-size:11.5px;opacity:.75}
.rs-pipe{border:1px solid rgba(127,127,127,.25);border-radius:12px;padding:10px 12px;
  background:linear-gradient(90deg,rgba(99,102,241,.07),rgba(236,72,153,.04))}
.rs-pipe-h{display:flex;justify-content:space-between;font-size:11.5px;font-weight:600;text-transform:uppercase;
  letter-spacing:.06em;opacity:.7;margin-bottom:8px}
.rs-ms{text-transform:none;letter-spacing:0;font-weight:500}
.rs-steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px}
.rs-step{padding:8px 10px;border-radius:9px;background:rgba(127,127,127,.08)}
.rs-step-h{display:flex;align-items:center;gap:6px;font-size:11.5px;opacity:.72;margin-bottom:3px}
.rs-num{width:17px;height:17px;border-radius:999px;display:inline-flex;align-items:center;justify-content:center;
  font-size:10.5px;font-weight:700;color:#fff;background:rgba(99,102,241,.95)}
.rs-step-b{font-size:13.5px;font-weight:600;line-height:1.35}
</style>"""


# ---------------------------------------------------------------- state + actions
ss = st.session_state
ss.setdefault("persona", GUEST)
ss.setdefault("trail", list(EX_SESSION))   # products viewed in this visit, in order
ss.setdefault("cart", [])
ss.setdefault("qv", None)                  # product open in the quick view
ss.setdefault("search_open", False)
ss.setdefault("from_guest", 0)             # >0: signed up from a guest session of this many views
ss.setdefault("present", None)             # step of the scripted presenter mode, None = off
ss.setdefault("explain", True)


def view(pid: int):
    """Open the quick view; a view is also what the session models read."""
    if not ss.trail or ss.trail[-1] != pid:
        ss.trail.append(pid)
    ss.qv = pid


def close_qv():
    ss.qv = None


def add_to_cart(pid: int):
    if pid not in ss.cart:
        ss.cart.append(pid)
        # no st.toast here: a callback that renders during a fragment/dialog rerun corrupts the page tree
        ss.flash = f"Đã thêm {meta(pid)['title']} vào giỏ"


def show_flash():
    msg = ss.pop("flash", None)
    if msg:
        st.toast(msg, icon="🛒")


def remove_from_cart(pid: int):
    ss.cart = [p for p in ss.cart if p != pid]


def drop_view(i: int):
    ss.trail = ss.trail[:i] + ss.trail[i + 1:]


def set_state(key, value):
    ss[key] = value


def pick_from_search():
    pid = ss.get("search_pick")
    if pid is not None:
        view(pid)
    ss.search_open = False
    ss.search_pick = None


def sign_up():
    """Guest -> new member: favourite categories and profile come from what they browsed."""
    cats = [meta(p)["cat"] for p in ss.trail if meta(p)["cat"]]
    ss.fav = list(dict.fromkeys(cats))[:3]
    ss.from_guest = len(ss.trail)
    ss.persona = NEW


def sign_out():
    ss.persona = GUEST
    ss.from_guest = 0


def reset_visit():
    """Empty the session and the cart: a clean start when switching between personas in the demo."""
    ss.trail, ss.cart, ss.qv, ss.last_order = [], [], None, None
    ss.flash = "Đã xoá phiên xem và giỏ hàng"


def checkout():
    """Simulated purchase: the cart becomes an order and is emptied."""
    if ss.cart:
        ss.last_order = (len(ss.cart), sum(meta(p)["price"] for p in ss.cart))
        ss.flash = f"Đã đặt mua {len(ss.cart)} sản phẩm · {money(ss.last_order[1])}"
        ss.cart = []


# ---------------------------------------------------------------- presenter mode
def _num(path, fmt="{:.3f}", default="–"):
    """A figure from results/summary.json for the talking points ('–' when it is missing)."""
    try:
        v = SUMMARY
        for k_ in path:
            v = v[k_]
        return fmt.format(parse_ci(v)[0] if isinstance(v, str) else v[0] if isinstance(v, list) else v)
    except (KeyError, TypeError, IndexError, ValueError):
        return default


def _go_guest(trail, cart):
    ss.persona, ss.from_guest, ss.trail, ss.cart, ss.qv = GUEST, 0, list(trail), list(cart), None


def _go_member(uid):
    ss.persona, ss.uid, ss.qv, ss.cart = MEMBER, uid, None, []


def _talk():
    """(title, where to look, talking points, state preset) for each step of the scripted demo."""
    u = SUMMARY.get("unseen", {}) if SUMMARY else {}
    rn = (SUMMARY or {}).get("router_new", {})
    tc = (SUMMARY or {}).get("typed_covis", {})
    light = light_users_by_info()
    return [
        ("Khách mới vào, chưa xem gì", "Khung “Cách hệ thống quyết định” và hàng Đang thịnh hành",
         ["Không có tín hiệu nào, nên chỉ gợi ý được sản phẩm thịnh hành 7 ngày (view 1 · giỏ 3 · mua 5).",
          f"Đây cũng là thứ bộ định tuyến đưa cho {_num(('router', 'groups', 'Router', 'unseen', 'n_users'), '{:,}')} "
          "người dùng test chưa có lịch sử."],
         lambda: _go_guest([], [])),
        ("Khách xem vài sản phẩm → gợi ý theo phiên", "Hàng Gợi ý cho phiên hiện tại và hàng Xem lại",
         ["Mỗi lần bấm Xem là một tín hiệu; mô hình theo phiên đoán sản phẩm tiếp theo.",
          f"LightGBM re-ranker: HitRate@10 {_num(('session', 'hit@10', 'LTR re-ranker'))} so với co-visitation "
          f"{_num(('session', 'hit@10', 'covisit (chosen)'))}.",
          "Người chưa có lịch sử: chỉ tính sản phẩm mới, theo phiên đạt "
          + (f"{u['test']['new'][u['chosen']]['hit@10'][0]:.3f} so với {u['test']['new']['Thịnh hành (router hiện tại)']['hit@10'][0]:.3f} của thịnh hành."
             if u else "gấp đôi thịnh hành."),
          "Thử bấm Xem trên một thẻ bất kỳ: hàng gợi ý đổi ngay."],
         lambda: _go_guest(EX_SESSION, [])),
        ("Thêm vào giỏ → thường được mua cùng", "Khung Giỏ hàng bên phải, phần Mua kèm",
         ["Luật FP-Growth khai phá từ giỏ hàng thật; phần bổ sung theo danh mục được tách riêng.",
          f"Leave-one-out trên giỏ test: {_num(('fbt', 'fbt (same-cat first)'))} so với phổ biến cùng danh mục "
          f"{_num(('fbt', 'popular_same_cat'))}."],
         lambda: _go_guest(EX_SESSION, EX_CART)),
        ("Đăng ký ngay từ phiên → thành viên mới", "Lời chào và hàng Gợi ý cho bạn",
         ["Chưa có lịch sử mua nên ALS chưa dùng được → content-based (danh mục · thương hiệu · giá) + điểm phổ biến.",
          "Hồ sơ dựng từ các sản phẩm vừa xem lúc còn là khách, không bắt người dùng khai báo lại.",
          "Bấm “Xoá phiên” để thấy hồ sơ dựng từ danh mục yêu thích thay vì phiên."],
         lambda: (_go_guest(EX_SESSION, []), sign_up())),
        ("Thành viên cũ, nhiều lịch sử → bộ định tuyến", "Khung định tuyến và nhãn ALS / Content / Thịnh hành trên thẻ",
         ["≥ 5 tương tác → nhóm nhiều lịch sử → hợp nhất thứ hạng: "
          + (module_name(rn["routing"]["heavy"]) if rn else "ALS + content-based") + ".",
          (f"Router HitRate@10 {rn['test']['all']['Router (mới)']['hit@10'][0]:.3f}" if rn else
           f"Router HitRate@10 {_num(('router', 'ci', 'Router', 'hit@10'))}")
          + f" so với phổ biến theo danh mục {_num(('router', 'ci', 'PopularByCategory', 'hit@10'))}.",
          "Nhãn trên thẻ cho biết sản phẩm đứng thứ mấy trong từng mô hình thành phần."]
         + ([f"Cả tháng 11: thêm nhắc lại và co-vis click→mua đạt {tc['test']['all']['Router (time+type) + typed co-vis']['hit@10'][0]:.3f}; "
             f"nhãn “Co-vis click→mua” chỉ gắn cho sản phẩm người dùng chưa từng tương tác (sản phẩm mới: "
             f"{tc['test']['new']['Router (time+type)']['hit@10'][0]:.3f} → {tc['test']['new']['Router (time+type) + typed co-vis']['hit@10'][0]:.3f})."]
            if tc else []),
         lambda: _go_member(EX_USERS[0])),
        ("Thành viên ít lịch sử", "Khung định tuyến: nhóm ít lịch sử",
         ["1–4 tương tác: hồ sơ mỏng; chọn lại trên validation theo giao thức chỉ sản phẩm mới.",
          (f"Nhóm này, chỉ tính sản phẩm mới: {rn['test']['new']['Router (mới)']['groups_hit@10']['light']:.3f} so với "
           f"{rn['test']['new']['Router (cũ)']['groups_hit@10']['light']:.3f} của bộ cũ; giao thức tiêu chuẩn cũng tăng "
           f"({rn['test']['all']['Router (mới)']['groups_hit@10']['light']:.3f} so với "
           f"{rn['test']['all']['Router (cũ)']['groups_hit@10']['light']:.3f}).") if rn else
          "Thịnh hành được hợp nhất vào để không chỉ gợi ý lại sản phẩm đã xem."],
         lambda: _go_member(light[0] if light else EX_USERS[-1])),
        ("Kết quả offline", "Trang Đánh giá",
         ["Tuần test 24–30/11/2019, tham số chọn trên tuần validation, test chạy đúng một lần, CI bootstrap 95%.",
          "Kiểm tra độ bền: chỉ tính sản phẩm mới, và nhóm chưa có lịch sử.",
          "Giới hạn: không phải A/B test; gợi ý thiên về sản phẩm phổ biến."],
         lambda: None),
    ]


def present_go(i: int | None):
    ss.present = i
    if i is not None:
        ss.explain = True
        _talk()[i][3]()


def presenter_card():
    steps = _talk()
    i = min(ss.present, len(steps) - 1)
    title, where, points, _ = steps[i]
    with st.container(border=True, key="presenter"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f":violet-badge[🎤 Thuyết trình · {i + 1}/{len(steps)}] **{title}**", width="stretch")
            st.button("Trước", icon=":material/arrow_back:", type="tertiary", on_click=present_go, args=(i - 1,),
                      disabled=i == 0, key="pr_prev")
            if i < len(steps) - 1:
                st.button("Tiếp", icon=":material/arrow_forward:", type="primary", on_click=present_go, args=(i + 1,),
                          key="pr_next")
            else:
                st.page_link(EVAL_PAGE, label="Mở trang Đánh giá", icon=":material/monitoring:")
            st.button("Thoát", icon=":material/close:", type="tertiary", on_click=present_go, args=(None,), key="pr_exit")
        st.progress((i + 1) / len(steps))
        st.markdown(f"👀 *Nhìn vào:* {where}\n\n" + "\n".join(f"- {p_}" for p_ in points))


# ---------------------------------------------------------------- building blocks
def section(title: str, source: str, caption: str | None = None):
    st.html(f"<div class='rs-sec'><span class='rs-sec-t'>{esc(title)}</span><span class='rs-pill'>{esc(source)}</span></div>"
            + (f"<div class='rs-sec-c'>{esc(caption)}</div>" if caption else ""))


def card(pid: int, badges, note: str | None, key: str, rank: int):
    m = meta(pid)
    bg = f"hsl({m['hue']} 60% 55% / .20)" if m["hue"] is not None else "hsl(0 0% 50% / .14)"
    with st.container(border=True, key=f"card_{key}_{pid}"):
        st.html(f"<div class='rs-tile' style='background:{bg}'><span class='rs-rank'>{rank}</span>{m['icon']}</div>"
                f"<div class='rs-title'>{esc(m['brand'] or m['title'])}</div>"
                f"<div class='rs-leaf'>{esc(m['leaf'] or 'Chưa rõ danh mục')}</div>"
                f"<div class='rs-price'>{money(m['price'])}</div>"
                f"<div class='rs-meta' title='{esc(popularity(pid))}'>#{pid} · {popularity(pid).replace(' phổ biến', '')}</div>"
                f"<div class='rs-badges'>{badge_html(badges)}</div>"
                + (f"<div class='rs-note'>{esc(note)}</div>" if note else ""))
        with st.container(horizontal=True, gap="small"):
            st.button("Xem", icon=":material/visibility:", key=f"v_{key}_{pid}", on_click=view, args=(pid,),
                      width="stretch")
            st.button("", icon=":material/add_shopping_cart:", key=f"c_{key}_{pid}", on_click=add_to_cart,
                      args=(pid,), help="Thêm vào giỏ")


def shelf(items, key: str):
    """items: [{'pid', 'badges', 'note'}] -> a responsive grid of cards (CSS grid on the keyed container)."""
    with st.container(key=f"shelf_{key}"):
        for i, it in enumerate(items, 1):
            card(it["pid"], it.get("badges", []), it.get("note"), key, i)


def mini_row(pid: int, badges, key: str, action: str = "view"):
    """Compact row for side panels and the quick view."""
    m = meta(pid)
    with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False):
        st.html(f"<div style='display:flex;gap:10px;align-items:center'><div style='width:42px;flex:none'>{tile(m, 42)}</div>"
                f"<div><div style='font-weight:600;font-size:13.5px'>{esc(m['title'])} · {money(m['price'])}</div>"
                f"<div>{badge_html(badges)}</div></div></div>", width="stretch")
        if action == "view":
            st.button("", icon=":material/visibility:", key=f"mv_{key}_{pid}", on_click=view, args=(pid,), help="Xem")
        elif action == "cart":
            st.button("", icon=":material/add_shopping_cart:", key=f"mc_{key}_{pid}", on_click=add_to_cart, args=(pid,),
                      help="Thêm vào giỏ")
        elif action == "remove":
            st.button("", icon=":material/close:", key=f"mr_{key}_{pid}", on_click=remove_from_cart, args=(pid,),
                      help="Bỏ khỏi giỏ")


def explain(steps, ms: float | None):
    """'What did the system do' panel: user -> router -> module -> candidates, drawn as a pipeline."""
    if not ss.get("explain", True):
        return
    cells = "".join(f"<div class='rs-step'><div class='rs-step-h'><span class='rs-num'>{i}</span>{esc(head)}</div>"
                    f"<div class='rs-step-b'>{esc(body)}</div></div>" for i, (head, body) in enumerate(steps, 1))
    timing = f"<div class='rs-ms'>⏱ {ms:.0f} ms</div>" if ms is not None else ""
    st.html(f"<div class='rs-pipe'><div class='rs-pipe-h'>Hệ thống đã làm gì{timing}</div>"
            f"<div class='rs-steps'>{cells}</div></div>")


def fbt_split(query, k_=10):
    """FP-Growth output: mined rules (true 'bought together') vs category/popularity filler."""
    res = A["fbt"].recommend_items(query, k_)
    return ([(p, s - 2.0) for p, s, r in res if r == RULE], [(p, r) for p, s, r in res if r != RULE])


# ---------------------------------------------------------------- cached model calls (time measured on the miss)
@st.cache_data(max_entries=256, show_spinner=False)
def session_recs(engine: str, trail: tuple, k: int):
    t = time.perf_counter()
    recs = A[engine].recommend_session(list(trail), k)
    return recs, (time.perf_counter() - t) * 1000


@st.cache_data(max_entries=256, show_spinner=False)
def member_recs(uid: int, n: int):
    """Router output plus, for a fusion module, each member model's rank of every item."""
    t = time.perf_counter()
    router = A["router"]
    group = router.group_of([uid])[uid]
    recs = router.recommend([uid], n)[uid]
    ms = (time.perf_counter() - t) * 1000
    module = router.modules[group]
    ranks = {}
    for m in leaves(module) if hasattr(module, "models") else []:
        lst = m.recommend([uid], getattr(module, "depth", 50)).get(uid, [])
        ranks[SOURCE_NAME.get(type(m).__name__, type(m).__name__)] = {p: r for r, p in enumerate(lst, 1)}
    return recs, ranks, ms


@st.cache_data(max_entries=256, show_spinner=False)
def new_member_recs(seed_groups: tuple, cats: tuple, k: int):
    """Content-based for a profile with no history. A single averaged profile lets the biggest category take
    every slot and its popularity prior pulls electronics into small categories (stationery alone got 0/10
    stationery), so each chosen category is ranked on its own, keeps its own products first, and the lists
    take turns. The model only scores a 5,000-product candidate pool (0-14 items of the small categories),
    so a category it cannot fill is topped up with that category's best sellers."""
    t = time.perf_counter()
    seeds = [p for g in seed_groups for p in g]
    pool = A["content"].cand_ids

    def ranked(group, cat_):
        r = [p for p, _ in A["content"].recommend_from_items(list(group), len(pool), exclude=seeds)]
        if cat_ is None:
            return r[:k]
        own = [p for p in r if meta(p)["cat"] == cat_]
        if len(own) < k:
            best = catalog[catalog["main_category"] == cat_]["n_events"].nlargest(k + len(seeds)).index
            own += [p for p in best if p not in seeds and p not in own][:k - len(own)]
        return (own + [p for p in r if meta(p)["cat"] != cat_])[:k]

    lists = [ranked(g, c) for g, c in zip(seed_groups, cats) if g]
    merged = list(dict.fromkeys(p for tier in zip_longest(*lists) for p in tier if p is not None))[:k]
    return merged, (time.perf_counter() - t) * 1000


@st.cache_data
def light_users_by_info() -> list[int]:
    """Few-interaction users, those whose history has known categories first (more telling in a demo)."""
    h = A["history"][A["history"]["user_id"].isin(A.get("demo_users_light", []))]
    known = h.assign(k=h["product_id"].map(lambda p: meta(p)["known"])).groupby("user_id")["k"].sum()
    return known.sort_values(ascending=False, kind="stable").index.tolist()


# ---------------------------------------------------------------- shop sections
def trail_bar(picker):
    n = len(ss.trail)
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f"**🧭 Phiên đang xem** · {n} lượt xem", width="stretch")
            st.button("Tìm sản phẩm", icon=":material/search:", type="tertiary",
                      on_click=set_state, args=("search_open", not ss.search_open))
            st.button("Phiên mẫu", icon=":material/auto_awesome:", type="tertiary", on_click=set_state,
                      args=("trail", list(EX_SESSION)))
            st.button("Xoá phiên", icon=":material/delete:", type="tertiary", on_click=set_state, args=("trail", []),
                      disabled=not n)
        if ss.search_open:  # 12k options: only sent to the browser while the search box is open
            st.selectbox("Tìm sản phẩm", picker, index=None, key="search_pick", format_func=label,
                         on_change=pick_from_search, placeholder="Gõ thương hiệu, danh mục hoặc mã sản phẩm… (★ = có luật mua cùng)",
                         label_visibility="collapsed")
        if not n:
            st.caption("Bấm **Xem** trên một sản phẩm bất kỳ để bắt đầu phiên; mỗi lượt xem làm gợi ý thay đổi ngay.")
            return
        start = max(0, n - 8)
        with st.container(horizontal=True, wrap=True, gap="small", vertical_alignment="center"):
            if start:
                st.caption(f"+{start} lượt trước")
            for i in range(start, n):
                m = meta(ss.trail[i])
                if i > start:
                    st.markdown("<span style='opacity:.4'>→</span>", unsafe_allow_html=True, width="content")
                st.button(f"{m['icon']} {m['title']} · {money(m['price'])}", key=f"chip_{i}_{ss.trail[i]}",
                          icon=":material/close:", icon_position="right", on_click=drop_view, args=(i,),
                          help="Bỏ lượt xem này khỏi phiên", type="primary" if i == n - 1 else "secondary")


def session_shelf(k: int, engine: str, title: str | None = None):
    """Next-item recommendations from the trail. Returns (steps, ms) for the explain panel."""
    # ask for extra so that K *new* products remain after the revisits are split off (no half-empty grid row)
    recs, ms = session_recs(engine, tuple(ss.trail), k + min(len(set(ss.trail)), 10))
    new = [(p, r) for p, _, r in recs if r != "Bạn đã xem trước đó"][:k]
    back = [(p, r) for p, _, r in recs if r == "Bạn đã xem trước đó"]
    last = meta(ss.trail[-1])
    badges = [REASON_BADGE.get(r, (r, "gray")) for _, r in new]
    shared = len(new) > 1 and len(set(badges)) == 1  # same evidence on every card: say it once
    caption = f"Sau {last['title']} · xếp theo mức phù hợp giảm dần" + (f" · tất cả: {badges[0][0].lower()}." if shared else ".")
    section(title or "Gợi ý cho phiên hiện tại", ENGINE_NAME[engine], caption)
    shelf([{"pid": p, "badges": [] if shared else [b]} for (p, _), b in zip(new, badges)], "s")
    if back:
        section("Xem lại", ENGINE_NAME[engine],
                "Khoảng 14% sản phẩm khách xem tiếp theo là sản phẩm đã xem trước đó nên mô hình xếp chúng lại.")
        with st.container(key="rowgrid_back"):
            for p, _ in back:
                with st.container(border=True):
                    mini_row(p, [("Xem lại", "gray")], "b")
    src = Counter(REASON_BADGE.get(r, (r,))[0] for _, r in new + back)
    return src, ms


def trending_shelf(k: int, why: str):
    section("Đang thịnh hành", "Trending 7 ngày", why)
    shelf([{"pid": p, "badges": [("Thịnh hành", "orange")]} for p in A["trending"].top[:k]], "t")


def guest_home(k: int, engine: str):
    if not ss.trail:
        explain([("Người dùng", "Khách · phiên rỗng"), ("Định tuyến", "Không có tín hiệu nào"),
                  ("Mô-đun", "Thịnh hành 7 ngày"), ("Ứng viên", f"{k} sản phẩm phổ biến nhất")], None)
        trending_shelf(k, "Chưa xem sản phẩm nào nên chỉ có thể gợi ý theo độ phổ biến.")
        return
    holder = st.empty()  # the panel sits above the shelves but needs their numbers
    src, ms = session_shelf(k, engine)
    with holder.container():
        explain([("Người dùng", f"Khách · {len(ss.trail)} lượt xem"), ("Định tuyến", "Chưa đăng nhập → gợi ý theo phiên"),
                 ("Mô-đun", ENGINE_NAME[engine]),
                 ("Ứng viên", " · ".join(f"{n} {s.lower()}" for s, n in src.most_common()))], ms)


def new_member_home(k: int, engine: str):
    cats = [c for c in catalog["main_category"].value_counts().index if c != "unknown"]
    if ss.from_guest:
        st.success(f"Chào thành viên mới! Hồ sơ được dựng từ {ss.from_guest} sản phẩm bạn đã xem lúc còn là khách.",
                   icon="🎉")
    ss.setdefault("fav", cats[:2])
    fav = st.pills("Danh mục yêu thích (khai báo lúc đăng ký)", cats, selection_mode="multi", key="fav",
                   format_func=lambda c: f"{ICON.get(c, '🛍️')} {c}", disabled=bool(ss.trail),
                   help="Đang có phiên xem nên hồ sơ dựng từ phiên; bấm “Xoá phiên” để dùng danh mục." if ss.trail else None)
    if ss.trail:
        groups, gcats, via = (tuple(ss.trail),), (None,), f"{len(ss.trail)} sản phẩm đã xem"
    else:
        groups = tuple(tuple(catalog[catalog["main_category"] == c]["n_events"].nlargest(3).index.tolist()) for c in fav)
        gcats, via = tuple(fav), f"bán chạy của {len(fav)} danh mục, xen kẽ"
    holder = st.empty()
    if not any(groups):
        with holder.container():
            explain([("Người dùng", "Thành viên mới · 0 lịch sử"), ("Định tuyến", "Chưa có hồ sơ"),
                     ("Mô-đun", "Thịnh hành 7 ngày"), ("Ứng viên", "Chọn danh mục hoặc xem sản phẩm để cá nhân hoá")], None)
        trending_shelf(k, "Chọn danh mục hoặc xem vài sản phẩm để cá nhân hoá.")
        return
    recs, ms = new_member_recs(groups, gcats, k)
    seeds = [p for g in groups for p in g]
    section("Gợi ý cho bạn", "Content-based", f"Hồ sơ dựng từ {via}; điểm cộng cho sản phẩm đang phổ biến.")
    items = []
    for p in recs:
        badges, note = match_badges(p, seeds)
        items.append({"pid": p, "badges": badges or [("Phổ biến", "orange")], "note": note})
    shelf(items, "n")
    with holder.container():
        explain([("Người dùng", "Thành viên mới · 0 lịch sử mua"),
                 ("Định tuyến", "Không đủ lịch sử cho ALS → content-based"),
                 ("Mô-đun", "Cosine(danh mục · thương hiệu · giá) + β·phổ biến"),
                 ("Ứng viên", f"Hồ sơ: {via} · {Counter(meta(p)['cat'] or 'chưa rõ' for p in recs).most_common(1)[0][0]} nhiều nhất")], ms)
    if ss.trail:
        session_shelf(k, engine, f"Vì bạn vừa xem {meta(ss.trail[-1])['title']}")


def member_home(k: int, engine: str):
    router = A["router"]
    heavy = list(dict.fromkeys(u for u in EX_USERS + A["demo_users"] if u in A["demo_users"]))[:40]
    light = light_users_by_info()[:20]
    kind = {**{u: "Nhiều lịch sử" for u in heavy}, **{u: "Ít lịch sử" for u in light}, UNSEEN_ID: "Chưa có lịch sử"}
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        uid = st.selectbox("Đăng nhập với tài khoản", list(kind), key="uid", width=360,
                           format_func=lambda u: f"{kind[u]} · {'tài khoản mới' if u == UNSEEN_ID else f'#{u}'}")
        hide_bought = st.toggle("Ẩn sản phẩm đã mua", value=True, key="hide_bought")
    group = router.group_of([uid])[uid]
    n_hist = int(router.counts.get(uid, 0))
    hist = A["history"][A["history"]["user_id"] == uid].sort_values("event_time")
    status: dict[int, int] = {}
    for p, e in zip(hist["product_id"], hist["event_type"]):
        status[p] = max(status.get(p, 0), RANK[e])
    if len(hist):
        tops = Counter(meta(p)["leaf"] or meta(p)["brand"] or "chưa rõ" for p in hist["product_id"].unique())
        with st.expander(f"Lịch sử · {len(hist)} sự kiện · hay quan tâm: " + ", ".join(n for n, _ in tops.most_common(3))):
            st.markdown(" ".join(f":{EVENT[e][1]}-badge[{EVENT[e][0]} · {meta(p)['title']}]"
                                 for p, e in list(zip(hist["product_id"], hist["event_type"]))[-12:]))
    rule = {"unseen": "0 tương tác", "light": f"1–{router.heavy_min - 1} tương tác",
            "heavy": f"≥ {router.heavy_min} tương tác"}[group]
    holder = st.empty()
    module = live_module_name(group)
    if group == "unseen" and ss.trail:
        # no history, but this visit has views: the session models beat trending ~2x for these users
        # (results/unseen.txt, new products only), so the visit replaces the trending fallback
        src, ms = session_shelf(k, engine, "Dành riêng cho bạn · từ phiên đang xem")
        rule, module = f"0 tương tác, phiên có {len(ss.trail)} lượt xem", f"Theo phiên · {ENGINE_NAME[engine]}"
        steps = [("Ứng viên", " · ".join(f"{n} {s_.lower()}" for s_, n in src.most_common()))]
    elif group == "unseen":
        trending_shelf(k, "Tài khoản chưa có lịch sử và chưa xem gì trong phiên này nên chỉ có thể dùng độ phổ biến; "
                          "xem vài sản phẩm để chuyển sang gợi ý theo phiên.")
        steps, ms = [("Ứng viên", f"{k} sản phẩm phổ biến nhất")], None
    else:
        recs, ranks, ms = member_recs(uid, k + 15)
        if hide_bought:
            recs = [p for p in recs if status.get(p, 0) < 3]
        recs = recs[:k]
        items, n_new = [], 0
        for p in recs:
            s = status.get(p, 0)
            badges = [(("Đã mua", "green") if s == 3 else ("Đã thêm giỏ", "orange") if s == 2
                       else ("Đã xem", "gray") if s == 1 else ("Mới", "blue"))]
            badges += [(f"{name} #{r[p]}", "violet") for name, r in ranks.items() if p in r]
            n_new += s == 0
            items.append({"pid": p, "badges": badges})
        section("Dành riêng cho bạn", live_module_name(group),
                f"{n_new}/{len(recs)} là sản phẩm mới với người dùng này; phần còn lại họ đã tương tác "
                "(mô hình được thưởng khi gợi ý lại, xem mục Giới hạn). Nhãn tím = thứ hạng trong từng mô hình thành phần.")
        shelf(items, "m")
        both = sum(all(p in r for r in ranks.values()) for p in recs) if ranks else 0
        parts = [f"{name}: {sum(p in r for p in recs)}" for name, r in ranks.items()]
        every = {2: "cả hai", 3: "cả ba", 4: "cả bốn", 5: "cả năm"}.get(len(ranks), "tất cả")
        steps = [("Ứng viên", " · ".join(parts + [f"{every}: {both}"]) if ranks else f"{len(recs)} sản phẩm")]
    with holder.container():
        explain([("Người dùng", f"#{uid} · {n_hist} tương tác" if uid != UNSEEN_ID else "Tài khoản mới · 0 tương tác"),
                 ("Định tuyến", f"{rule} → nhóm {group}" + (" → theo phiên" if group == "unseen" and ss.trail else "")),
                 ("Mô-đun", module)] + steps, ms)
    if ss.trail and group != "unseen":  # (unseen + session: the session shelf is already the main one)
        session_shelf(k, engine, f"Tiếp tục phiên · vì bạn vừa xem {meta(ss.trail[-1])['title']}")


@st.fragment
def cart_panel(k: int):
    """Own fragment: removing an item or adding a suggestion only re-runs this panel."""
    show_flash()
    cart = ss.cart
    with st.container(border=True, key="cartpanel"):
        total = sum(meta(p)["price"] for p in cart)
        st.markdown(f"**🛒 Giỏ hàng** · {len(cart)} sản phẩm" + (f" · **{money(total)}**" if cart else ""))
        for p in cart:
            mini_row(p, [], "cart", action="remove")
        if cart:
            st.button("Mua ngay", icon=":material/shopping_bag:", type="primary", on_click=checkout, key="checkout",
                      width="stretch", help="Mô phỏng thanh toán: giỏ hàng được đặt mua rồi làm trống.")
        with st.container(horizontal=True, gap="small"):
            st.button("Giỏ mẫu", icon=":material/auto_awesome:", type="tertiary", on_click=set_state,
                      args=("cart", list(EX_CART)))
            st.button("Xoá giỏ", icon=":material/delete:", type="tertiary", on_click=set_state, args=("cart", []),
                      disabled=not cart)
        if not cart:
            if ss.get("last_order"):
                n, total = ss.last_order
                st.success(f"Đã đặt mua {n} sản phẩm · {money(total)}", icon=":material/check_circle:")
            st.caption("Giỏ trống. Thêm sản phẩm bằng nút 🛒 trên thẻ, hoặc bấm **Giỏ mẫu**.")
            return
        st.markdown("**Mua kèm** :gray-badge[FP-Growth]")
        rules, filler = fbt_split(cart, k)
        if rules:
            for p, conf in rules[:5]:
                mini_row(p, [(f"{conf:.0%} khách mua giỏ này cũng mua", "green")], "cr", action="cart")
        else:
            st.caption("Chưa có luật mua kèm đủ mạnh cho giỏ này; sản phẩm có ★ trong ô tìm kiếm có luật.")
        if filler:
            with st.expander(f"Bổ sung (không phải luật) · {len(filler)}"):
                for p, r in filler[:5]:
                    mini_row(p, [(r, "gray")], "cf", action="cart")


@st.dialog("Chi tiết sản phẩm", width="large", on_dismiss=close_qv)
def quick_view(k: int):
    pid = ss.qv  # read from state: buttons inside re-run only the dialog, which may switch product
    show_flash()
    m = meta(pid)
    c0, c1, c2 = st.columns([1, 4, 2], vertical_alignment="center")
    c0.html(tile(m, 88))
    c1.markdown(f"### {m['title']}")
    c1.html(badge_html([(m["leaf"] or "Chưa rõ danh mục", "gray")] + ([("★ Có luật mua cùng", "green")] if pid in HAS_RULE else []))
            + f"<div style='font-size:12px;opacity:.65'>#{pid} · {popularity(pid)}</div>")
    c2.markdown(f"## {money(m['price'])}")
    in_cart = pid in ss.cart
    c2.button("Đã có trong giỏ" if in_cart else "Thêm vào giỏ", icon=":material/add_shopping_cart:", type="primary",
              disabled=in_cart, on_click=add_to_cart, args=(pid,), key=f"qv_add_{pid}")
    st.caption(f"Đã ghi vào phiên (lượt xem thứ {len(ss.trail)}). Đóng hộp thoại để xem gợi ý cập nhật.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Sản phẩm tương tự** :gray-badge[Item2Vec]")
        st.caption("Cùng ngữ cảnh xem trong phiên: thường là sản phẩm thay thế.")
        for p, s, _ in A["item2vec"].recommend_session([pid], 6):
            mini_row(p, [(f"Tương đồng {s:.2f}", "blue")], f"qi{pid}", action="view")
    with right:
        st.markdown("**Thường được mua cùng** :gray-badge[FP-Growth]")
        rules, _ = fbt_split([pid], k)
        if rules:
            st.caption("Chỉ gồm luật khai phá từ các giỏ hàng thật.")
            for p, conf in rules[:6]:
                mini_row(p, [(f"{conf:.0%} khách mua sản phẩm này cũng mua", "green")], f"qf{pid}", action="view")
        else:
            st.caption("Sản phẩm này chưa có luật mua cùng đủ mạnh.")


# ---------------------------------------------------------------- pages
PERSONA_LABEL = {GUEST: "👤 Khách vãng lai", NEW: "✨ Thành viên mới", MEMBER: "⭐ Thành viên cũ"}


def shop():
    st.html(CSS)
    if st.query_params.get("present") and not ss.get("present_started"):  # ?present=1 opens on the first step
        ss.present_started = True
        present_go(0)
    if st.query_params.get("scene") and not ss.get("scene_started"):  # ?scene=N opens the state of step N, no card
        ss.scene_started = True
        _talk()[int(st.query_params["scene"]) - 1][3]()
    show_flash()
    with st.sidebar:
        st.header("Cài đặt")
        k = st.slider("Số gợi ý (K)", 5, 20, 10)
        engines = {"Bộ xếp hạng LightGBM (tốt nhất)": "ltr", "Lai: co-visitation → Item2Vec": "hybrid",
                   "Co-visitation": "covisit", "Item2Vec": "item2vec"}
        engines = {n: e for n, e in engines.items() if e in A}
        engine = engines[st.selectbox("Mô hình theo phiên", list(engines), help="Dùng cho gợi ý từ phiên đang xem.")]
        st.toggle("Hiện cách hệ thống quyết định", key="explain")
        show_unknown = st.checkbox("Tìm cả sản phẩm chưa phân loại", value=False,
                                   help="Khoảng 44% sản phẩm không có danh mục; ẩn khỏi ô tìm kiếm cho dễ đánh giá.")
        with st.expander("Giới hạn của demo"):
            st.markdown(
                "- Kết quả offline trên tuần 24–30/11/2019, mẫu 5% người dùng; không phải A/B test.\n"
                "- Nhãn đánh giá gồm cả tương tác lặp lại, nên mô hình có xu hướng gợi ý lại sản phẩm đã xem.\n"
                "- Dữ liệu không có tên/ảnh sản phẩm; tên hiển thị được sinh từ thương hiệu + danh mục.\n"
                "- 34% người dùng test chưa có lịch sử: bộ định tuyến chỉ có thịnh hành; demo chuyển sang gợi ý theo phiên ngay khi có lượt xem.\n"
                "- Gợi ý thiên về sản phẩm phổ biến (≈90% nằm trong top 1%, độ phủ catalog ≈2,6%).\n"
                "- “Mua kèm” gồm luật khai phá thật và phần bổ sung theo danh mục; hai phần được tách rõ.")

    with st.container(horizontal=True, vertical_alignment="center", gap="large"):
        st.html("<div class='rs-brand'><div class='rs-logo'>🛍️</div><div><div class='rs-name'>RecShop</div>"
                "<div class='rs-sub'>Demo hệ gợi ý lai · dữ liệu REES46 tháng 11/2019</div></div></div>", width="content")
        st.segmented_control("Bạn là ai?", PERSONAS, key="persona", label_visibility="collapsed", required=True,
                             format_func=PERSONA_LABEL.get)
        persona = ss.persona or GUEST
        st.space("stretch")
        st.button("Xoá phiên + giỏ", icon=":material/restart_alt:", on_click=reset_visit, key="reset_visit",
                  disabled=not (ss.trail or ss.cart), help="Xoá các sản phẩm đã xem và giỏ hàng; giữ nguyên vai người dùng.")
        if persona == GUEST:
            st.button("Đăng ký thành viên với phiên này", icon=":material/person_add:", type="primary", on_click=sign_up,
                      disabled=not ss.trail, help="Trở thành thành viên mới; hồ sơ được dựng từ các sản phẩm vừa xem.")
        else:
            st.button("Đăng xuất", icon=":material/logout:", on_click=sign_out, help="Quay về khách vãng lai, giữ nguyên phiên.")
        if ss.get("present") is None:
            st.button("Thuyết trình", icon=":material/co_present:", on_click=present_go, args=(0,), key="pr_start",
                      help="Kịch bản demo 7 bước: mỗi bước tự đặt trạng thái và hiện ý chính kèm số liệu.")

    if ss.get("present") is not None:
        presenter_card()

    main, side = st.columns([3.3, 1], gap="medium")
    with main:
        trail_bar(build_picker(show_unknown))
        {GUEST: guest_home, NEW: new_member_home, MEMBER: member_home}[persona](k, engine)
    with side:
        cart_panel(k)

    if ss.qv is not None:
        quick_view(k)


ACCENT, MUTED = "#6366F1", "#A1A1AA"
NICE = {"covisit (chosen)": "Co-visitation", "hybrid share=2": "Co-visitation → Item2Vec",
        "hybrid + 1 revisit first": "Lai + ưu tiên 1 sản phẩm xem lại", "hybrid + 3 revisits first": "Lai + ưu tiên 3 sản phẩm xem lại",
        "LTR re-ranker": "LightGBM re-ranker", "fbt (same-cat first)": "FP-Growth (ưu tiên cùng danh mục)",
        "fbt (cat-rules first)": "FP-Growth (luật danh mục trước)", "popular_same_cat": "Phổ biến cùng danh mục",
        "popular_global": "Phổ biến toàn sàn", "PopularByCategory": "Phổ biến theo danh mục", "ContentBased": "Content-based",
        "ALS": "ALS", "Router": "Router (hệ lai)"}
# the demo runs the router re-chosen by src/run_router_new.py when it exists: the original one is then "the old router"
LIVE_NEW = bool(SUMMARY and "router_new" in SUMMARY and A.get("routing") == SUMMARY["router_new"]["routing"])
if LIVE_NEW:
    NICE["Router"] = "Router (bộ cũ)"


def parse_ci(text: str) -> tuple[float, float, float]:
    """'0.2615 [0.2570, 0.2662]' -> (0.2615, 0.2570, 0.2662)"""
    v, rest = str(text).split("[")
    lo, hi = rest.strip("] ").split(",")
    return float(v), float(lo), float(hi)


def ci_bars(rows, best: str, height: int = 230):
    """Horizontal bars with 95% CI whiskers; the winning system in the accent colour, the rest muted."""
    df = pd.DataFrame(rows, columns=["key", "v", "lo", "hi"])
    df["name"] = df["key"].map(lambda x: NICE.get(x, x))
    df["best"] = df["key"] == best
    order = df.sort_values("v", ascending=False)["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    base = alt.Chart(df).encode(y=y)
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("v:Q", title="HitRate@10", scale=alt.Scale(domain=[0, float(df["hi"].max()) * 1.18])),
        color=alt.Color("best:N", scale=alt.Scale(domain=[True, False], range=[ACCENT, MUTED]), legend=None),
        tooltip=[alt.Tooltip("name:N", title="Hệ thống"), alt.Tooltip("v:Q", format=".3f", title="HitRate@10"),
                 alt.Tooltip("lo:Q", format=".3f", title="CI thấp"), alt.Tooltip("hi:Q", format=".3f", title="CI cao")])
    whisk = base.mark_rule(strokeWidth=1.5, opacity=.55).encode(x="lo:Q", x2="hi:Q")
    # label colour follows the bar (Vega's default black text disappears on the dark theme)
    text = base.mark_text(align="left", dx=6, fontSize=12, fontWeight=700).encode(
        x="hi:Q", text=alt.Text("v:Q", format=".3f"),
        color=alt.Color("best:N", scale=alt.Scale(domain=[True, False], range=[ACCENT, MUTED]), legend=None))
    st.altair_chart((bars + whisk + text).properties(height=height), width="stretch")


def new_items_section(ni: dict, rn: dict | None = None):
    """'New products only' protocol (src/run_new_items.py): does the gain survive once re-recommending
    products the user already interacted with no longer counts?"""
    std, new = ni["protocols"]["all"], ni["protocols"]["new"]
    section("Chỉ tính sản phẩm mới", "kiểm tra độ bền của kết quả",
            "Bỏ khỏi nhãn test và khỏi danh sách gợi ý mọi sản phẩm người dùng đã tương tác trước tuần test "
            "(danh sách được bù từ phía dưới). Người dùng chỉ mua lại sản phẩm cũ bị loại; người chưa có lịch sử giữ nguyên.")
    d_pr, d_pc = new["Router-PopularRecent"], new["Router-PopularByCategory"]
    cols = st.columns(4 if rn else 3)
    cols[0].metric("Nhãn test là sản phẩm đã biết", f"{ni['positives_seen_share']:.0%}",
                   f"{ni['users_only_seen_share']:.0%} người dùng chỉ mua lại sản phẩm cũ", delta_color="off",
                   delta_arrow="off", border=True)
    cols[1].metric("Gợi ý đúng của Router là sản phẩm đã biết", f"{ni['router_hits_seen_share']:.0%}",
                   "phần lớn lợi thế đến từ gợi ý lại", delta_color="off", delta_arrow="off", border=True)
    sig = d_pr[3] < 0.05
    cols[2].metric("Router vs thịnh hành (chỉ sản phẩm mới)", f"{d_pr[0]:+.3f}",
                   f"CI {d_pr[1]:+.3f} … {d_pr[2]:+.3f} · p={d_pr[3]:.2f}" + ("" if sig else " · không có ý nghĩa"),
                   delta_color="normal" if sig else "off", delta_arrow="auto" if sig else "off", border=True,
                   help=f"So với phổ biến theo danh mục: {d_pc[0]:+.3f} (p={d_pc[3]:.3f}).")
    if rn:
        dn = rn["test"]["new"]["mới-PopularRecent:hit@10"]
        cols[3].metric("Router chọn lại vs thịnh hành (chỉ sản phẩm mới)", f"{dn[0]:+.3f}",
                       f"CI {dn[1]:+.3f} … {dn[2]:+.3f} · p={dn[3]:.3f}", border=True,
                       help="Mô-đun cho mỗi nhóm được chọn lại trên tuần validation theo giao thức chỉ sản phẩm mới "
                            "(src/run_router_new.py), test chạy một lần.")
    names = ["Router", "ALS", "ContentBased", "PopularByCategory", "PopularRecent"]
    label = {"all": "Tiêu chuẩn", "new": "Chỉ sản phẩm mới"}
    rows = [{"Mô hình": NICE.get(n, MODULE_NAME.get(n, n)), "Giao thức": label[p],
             "HitRate@10": blk[n]["hit@10"][0], "lo": blk[n]["hit@10"][1], "hi": blk[n]["hit@10"][2]}
            for p, blk in (("all", std), ("new", new)) for n in names]
    if rn:
        rows += [{"Mô hình": "Router chọn lại ★", "Giao thức": label[p], "HitRate@10": rn["test"][p]["Router (mới)"]["hit@10"][0],
                  "lo": rn["test"][p]["Router (mới)"]["hit@10"][1], "hi": rn["test"][p]["Router (mới)"]["hit@10"][2]}
                 for p in ("all", "new")]
    df = pd.DataFrame(rows)
    order = (["Router chọn lại ★"] if rn else []) + [NICE.get(n, MODULE_NAME.get(n, n)) for n in names]
    base = alt.Chart(df).encode(y=alt.Y("Mô hình:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
                                yOffset=alt.YOffset("Giao thức:N", sort=list(label.values())))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("HitRate@10:Q", title="HitRate@10"),
        color=alt.Color("Giao thức:N", sort=list(label.values()), scale=alt.Scale(range=["#C7D2FE", ACCENT]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Mô hình", "Giao thức", alt.Tooltip("HitRate@10:Q", format=".3f"),
                 alt.Tooltip("lo:Q", format=".3f", title="CI thấp"), alt.Tooltip("hi:Q", format=".3f", title="CI cao")])
    whisk = base.mark_rule(strokeWidth=1.3, opacity=.5).encode(x="lo:Q", x2="hi:Q")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.altair_chart((bars + whisk).properties(height=300), width="stretch")
    with c2:
        st.markdown(
            f"- Với giao thức tiêu chuẩn Router hơn thịnh hành **{std['Router-PopularRecent'][0]:+.3f}**; "
            f"chỉ tính sản phẩm mới còn **{d_pr[0]:+.3f}** ({'có' if sig else 'không có'} ý nghĩa thống kê).\n"
            f"- Router vẫn hơn phổ biến theo danh mục **{d_pc[0]:+.3f}** (p={d_pc[3]:.3f}).\n"
            + ("- Nhóm *ít lịch sử*: thịnh hành tốt hơn mô-đun đang được chọn. Bộ định tuyến được chọn trên validation "
               "theo giao thức tiêu chuẩn; chọn lại theo giao thức này là bước cải thiện tiếp theo." if not rn else
               f"- **Chọn lại trên validation** theo giao thức này: ít/nhiều lịch sử → "
               f"{module_name(rn['routing']['heavy'])}. "
               f"Test (chỉ sản phẩm mới): **{rn['test']['new']['Router (mới)']['hit@10'][0]:.3f}** so với "
               f"{rn['test']['new']['Router (cũ)']['hit@10'][0]:.3f} (cũ), hơn thịnh hành "
               f"**{rn['test']['new']['mới-PopularRecent:hit@10'][0]:+.3f}** (p={rn['test']['new']['mới-PopularRecent:hit@10'][3]:.3f}); "
               f"giao thức tiêu chuẩn gần như không đổi ({rn['test']['all']['mới-Router (cũ):hit@10'][0]:+.3f}, "
               f"p={rn['test']['all']['mới-Router (cũ):hit@10'][3]:.2f})."))


def unseen_section(u: dict):
    """Users with no history (src/run_unseen.py): the router can only give them the trending list; with the
    products viewed before the first add-to-cart, the session models (as in the guest demo) do much better."""
    a, n = u["test"]["all"], u["test"]["new"]
    ref, pick = "Thịnh hành (router hiện tại)", u["chosen"]
    section("Người dùng chưa có lịch sử", "thịnh hành → theo phiên",
            "Truy vấn = các sản phẩm đã xem trong tuần test trước lần thêm giỏ đầu tiên; nhãn = sản phẩm thêm giỏ/mua từ "
            "lúc đó. Mô hình theo phiên chọn trên validation, test chạy một lần.")
    d = n[f"{pick} - trending:hit@10"]
    dl = n["LightGBM re-ranker - trending:hit@10"]
    cols = st.columns(3)
    cols[0].metric("Đã xem sản phẩm trước khi thêm giỏ", f"{u['query_share']:.1%}",
                   f"{u['n_users']:,} người dùng chưa có lịch sử", delta_color="off", delta_arrow="off", border=True)
    cols[1].metric("Thêm giỏ đúng sản phẩm vừa xem", f"{u['cart_viewed_share']:.1%}",
                   "hàng “Xem lại” là gợi ý chắc chắn nhất", delta_color="off", delta_arrow="off", border=True,
                   help=f"Đưa 3 sản phẩm vừa xem lên đầu: HitRate@10 = {a['Co-vis → Item2Vec + 3 đã xem trước']['hit@10'][0]:.3f} "
                        f"(thịnh hành {a[ref]['hit@10'][0]:.3f}).")
    cols[2].metric(f"{NICE.get(pick, pick)} vs thịnh hành (sp mới)", f"{d[0]:+.3f}",
                   f"CI {d[1]:+.3f} … {d[2]:+.3f} · p={d[3]:.3f}", border=True,
                   help=f"LightGBM re-ranker: {dl[0]:+.3f} (p={dl[3]:.3f}); ranker học trên phiên tuần validation nên "
                        "không tham gia bước chọn.")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        keys = [ref, "Co-visitation", "Co-visitation → Item2Vec", "LightGBM re-ranker"]
        rows = [({ref: "Thịnh hành (router hiện tại)"}.get(k_, k_), *n[k_]["hit@10"]) for k_ in keys if k_ in n]
        ci_bars(rows, pick, height=170)
    with c2:
        st.markdown(
            f"- Chỉ **{n[ref]['n_users']:,}/{u['n_users']:,}** người thêm giỏ một sản phẩm *chưa* xem trước đó; "
            f"với họ, gợi ý theo phiên đạt **{n[pick]['hit@10'][0]:.3f}** so với **{n[ref]['hit@10'][0]:.3f}** của thịnh hành "
            f"(gấp {n[pick]['hit@10'][0] / n[ref]['hit@10'][0]:.1f} lần).\n"
            f"- Với mọi nhãn, đưa sản phẩm vừa xem lên đầu đạt {a['Co-vis → Item2Vec + 3 đã xem trước']['hit@10'][0]:.2f}: "
            "đúng nhưng hiển nhiên, nên demo tách riêng hàng **Xem lại** và gợi ý mới.\n"
            "- Kết luận: nhóm **chưa có lịch sử** nên đi theo nhánh gợi ý theo phiên (như trang khách) thay vì thịnh hành, "
            "ngay khi có một lượt xem.")


def timetype_section(t: dict):
    """Repeat module (src/timetype.py, run on the full month): event type + recency -> P(come back)."""
    a, n = t["test"]["all"], t["test"]["new"]
    base, new_ = a["Router (baseline)"], a["Router (time+type)"]
    d = a["time+type - baseline:hit@10"]
    section("Dùng loại sự kiện và thời điểm", "mô-đun nhắc lại, cả tháng 11",
            "Xếp các sản phẩm người dùng đã chạm theo xác suất quay lại cart/purchase trong 7 ngày, học từ chính dữ liệu huấn luyện "
            "theo (loại sự kiện mạnh nhất, độ mới của sự kiện cuối). Trọng số chọn trên validation, test chạy một lần.")
    cols = st.columns(3)
    cols[0].metric("Router + nhắc lại (HitRate@10)", f"{new_['hit@10'][0]:.3f}",
                   f"{base['n_users']:,} người dùng test", delta_color="off", delta_arrow="off", border=True)
    cols[1].metric("So với router không có nhắc lại", f"{d[0]:+.3f}", f"CI {d[1]:+.3f} … {d[2]:+.3f} · p={d[3]:.3f}", border=True)
    cols[2].metric("Chỉ sản phẩm mới", f"{n['Router (time+type)']['hit@10'][0]:.3f}",
                   f"không đổi so với {n['Router (baseline)']['hit@10'][0]:.3f}", delta_color="off", delta_arrow="off", border=True,
                   help="Mô-đun chỉ xếp lại sản phẩm đã tương tác, nên không thay đổi khi sản phẩm đã tương tác bị loại.")
    st.markdown(
        f"- Nhiều lịch sử: {base['groups_hit@10']['heavy']:.3f} → **{new_['groups_hit@10']['heavy']:.3f}**; "
        f"ít lịch sử: {base['groups_hit@10']['light']:.3f} → **{new_['groups_hit@10']['light']:.3f}**; "
        "chưa có lịch sử không đổi.\n"
        "- Mức tăng là do dự đoán đúng sản phẩm người dùng sẽ quay lại; nó **không** giúp khám phá sản phẩm mới.")


def typed_covis_section(t: dict):
    """Event-type co-visitation (src/typed_covis.py, run on the full month): click -> cart/purchase pairs, new products only."""
    a, n = t["test"]["all"], t["test"]["new"]
    base, new_ = "Router (time+type)", "Router (time+type) + typed co-vis"
    da, dn = a["delta:hit@10"], n["delta:hit@10"]
    section("Co-visitation tách theo loại sự kiện", "khám phá sản phẩm mới, cả tháng 11",
            "Đếm cặp (A, B) khi cùng một người dùng tương tác A rồi thêm giỏ / mua B trong 24 giờ (kiểu lời giải OTTO); "
            "truy vấn từ các sản phẩm 31 ngày gần nhất, trọng số theo loại sự kiện × độ mới; bỏ sản phẩm đã tương tác. "
            f"Thêm vào hợp nhất thứ hạng với trọng số {t['chosen']['light'][1]} (ít lịch sử) và {t['chosen']['heavy'][1]} (nhiều lịch sử), "
            "chọn trên validation.")
    cols = st.columns(3)
    cols[0].metric("Chỉ sản phẩm mới (HitRate@10)", f"{n[new_]['hit@10'][0]:.3f}",
                   f"{dn[0]:+.3f} so với {n[base]['hit@10'][0]:.3f} · p<0,001" if dn[3] < 0.001 else f"{dn[0]:+.3f} · p={dn[3]:.3f}",
                   border=True)
    cols[1].metric("Giao thức tiêu chuẩn", f"{a[new_]['hit@10'][0]:.3f}",
                   f"{da[0]:+.3f} so với {a[base]['hit@10'][0]:.3f} · CI {da[1]:+.3f} … {da[2]:+.3f}", border=True)
    cols[2].metric("Chỉ co-vis tách loại", f"{n['Typed co-vis only']['hit@10'][0]:.3f}",
                   "sản phẩm mới, đứng một mình", delta_color="off", delta_arrow="off", border=True)
    st.markdown(
        f"- Sản phẩm mới, nhiều lịch sử: {n[base]['groups_hit@10']['heavy']:.3f} → **{n[new_]['groups_hit@10']['heavy']:.3f}**; "
        f"ít lịch sử: {n[base]['groups_hit@10']['light']:.3f} → **{n[new_]['groups_hit@10']['light']:.3f}**.\n"
        "- Bổ sung đúng phần mô-đun nhắc lại không làm được: nhắc lại xếp lại sản phẩm cũ, co-vis click→mua chỉ đưa sản phẩm mới.\n"
        "- Ma trận mua→mua (14 ngày) kém hơn trên validation nên không dùng; trong nhánh phiên, đặc trưng tách loại chỉ +0,0008 (không có ý nghĩa).")


def evaluation():
    st.html(CSS)
    st.html("<div class='rs-brand'><div class='rs-logo'>📊</div><div><div class='rs-name'>Đánh giá offline</div>"
            "<div class='rs-sub'>Mỗi phần của hệ lai so với baseline mạnh nhất của nó</div></div></div>")
    if not SUMMARY:
        st.info("Chưa có `results/summary.json`. Chạy `python src/make_summary.py`.")
        return
    g, ci = SUMMARY["router"]["groups"], SUMMARY["router"]["ci"]
    sess = {k_: parse_ci(v) for k_, v in SUMMARY["session"]["hit@10"].items()}
    fbt = {k_: parse_ci(v) for k_, v in SUMMARY["fbt"].items()}
    s_best = max(sess, key=lambda x: sess[x][0])
    f_best = max(fbt, key=lambda x: fbt[x][0])
    s_base = next(iter(sess))  # first row = the chosen single-model baseline
    f_base = "popular_same_cat" if "popular_same_cat" in fbt else min(fbt, key=lambda x: fbt[x][0])
    st.caption(f"Tuần test {SUMMARY['test_window']} · mẫu 5% người dùng (riêng ô Thành viên và các mục nhắc lại, "
               "co-visitation tách loại: cả tháng 11) · tham số chọn trên tuần validation, test chạy "
               "đúng một lần · khoảng tin cậy 95% bootstrap.")

    r, b = ci["Router"]["hit@10"][0], ci["PopularByCategory"]["hit@10"][0]
    k1, k2, k3, k4 = st.columns(4)
    def kpi(col, title, v, base, base_name):
        col.metric(title, f"{v:.3f}", f"+{v - base:.3f} ({v / base - 1:+.0%}) vs baseline", border=True,
                   help=f"Baseline: {base_name} = {base:.3f} (HitRate@10)")
    tc = SUMMARY.get("typed_covis", {})
    if A.get("typed_weights") and "popular_by_category" in tc:  # demo runs router + repeat + typed co-vis: full-month result
        kpi(k1, "Thành viên · cả tháng 11",
            tc["test"]["all"]["Router (time+type) + typed co-vis"]["hit@10"][0], tc["popular_by_category"][0],
            "phổ biến theo danh mục, cả tháng 11. Cấu hình đang chạy: router + nhắc lại + co-vis click→mua")
    elif LIVE_NEW:  # the tile shows the router the demo actually runs (same users and protocol as the table)
        r = SUMMARY["router_new"]["test"]["all"]["Router (mới)"]["hit@10"][0]
        kpi(k1, "Thành viên · Router (đang chạy)", r, b, "phổ biến theo danh mục")
    else:
        kpi(k1, "Thành viên · Router", r, b, "phổ biến theo danh mục")
    kpi(k2, "Khách · LightGBM re-ranker", sess[s_best][0], sess[s_base][0], NICE.get(s_base, s_base))
    kpi(k3, "Mua cùng · FP-Growth", fbt[f_best][0], fbt[f_base][0], NICE.get(f_base, f_base))
    n_all, n_unseen = g["Router"]["all"]["n_users"], g["Router"]["unseen"]["n_users"]
    k4.metric("Người dùng test có thêm giỏ/mua", f"{n_all:,}", f"{n_unseen / n_all:.0%} chưa có lịch sử",
              delta_color="off", delta_arrow="off", border=True)

    section("Người dùng đăng nhập", "Router vs từng mô-đun",
            "Bộ định tuyến gửi mỗi nhóm tới mô-đun tốt nhất của nhóm đó trên tuần validation.")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        names = ["Router", "ALS", "ContentBased", "PopularByCategory"]
        groups = {"unseen": "Chưa có lịch sử", "light": "Ít lịch sử (1–4)", "heavy": "Nhiều lịch sử (≥5)", "all": "Tất cả"}
        df = pd.DataFrame([{"Nhóm": groups[gr], "Mô hình": NICE[n], "HitRate@10": g[n][gr]["hit@10"]}
                           for gr in groups for n in names])
        colors = [ACCENT, "#A5B4FC", "#C7D2FE", MUTED]
        order = [NICE[n] for n in names]
        chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Nhóm:N", sort=list(groups.values()), title=None,
                    axis=alt.Axis(labelFontWeight="bold", labelLimit=200, labelPadding=8)),
            yOffset=alt.YOffset("Mô hình:N", sort=order),
            x=alt.X("HitRate@10:Q", title="HitRate@10"),
            color=alt.Color("Mô hình:N", sort=order, scale=alt.Scale(domain=order, range=colors),
                            legend=alt.Legend(orient="bottom", title=None, labelLimit=240, columns=4)),
            tooltip=["Nhóm", "Mô hình", alt.Tooltip("HitRate@10:Q", format=".3f")],
        ).properties(height=330)
        st.altair_chart(chart, width="stretch")
    with c2:
        st.dataframe(pd.DataFrame({
            "Mô hình": [NICE[n] for n in names],
            "HitRate@10": [ci[n]["hit@10"][0] for n in names],
            "CI 95%": [f"{ci[n]['hit@10'][1]:.3f} – {ci[n]['hit@10'][2]:.3f}" for n in names],
            "NDCG@10": [ci[n]["ndcg@10"][0] for n in names]}), hide_index=True, width="stretch",
            column_config={"HitRate@10": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=0.3),
                           "NDCG@10": st.column_config.NumberColumn(format="%.3f")})
        grp_keys = ("unseen", "light", "heavy")
        short = lambda key: module_name(key).replace(" (hợp nhất thứ hạng)", "")  # noqa: E731
        table = {"Nhóm": ["Chưa có lịch sử", "Ít lịch sử", "Nhiều lịch sử"],
                 "Mô-đun (tiêu chuẩn)": [short(SUMMARY["routing"][x]) for x in grp_keys]}
        if "router_new" in SUMMARY:
            table["Chọn lại (sp mới)"] = [short(SUMMARY["router_new"]["routing"][x]) for x in grp_keys]
        table["Người dùng"] = [g["Router"][x]["n_users"] for x in grp_keys]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        live = A.get("routing", {})
        st.caption("Demo đang dùng: " + ("bộ định tuyến **chọn lại**" if "router_new" in SUMMARY and live == SUMMARY["router_new"]["routing"]
                                         else "bộ định tuyến theo giao thức tiêu chuẩn") + (". Biểu đồ và bảng bên trái là của bộ cũ; "
                                         "ô số liệu đầu trang là bộ đang chạy." if LIVE_NEW else ".")
                   + " Nhóm chưa có lịch sử: khi phiên có lượt xem, demo dùng gợi ý theo phiên thay cho thịnh hành.")

    if "new_items" in SUMMARY:
        new_items_section(SUMMARY["new_items"], SUMMARY.get("router_new"))
    if "unseen" in SUMMARY:
        unseen_section(SUMMARY["unseen"])
    if "timetype" in SUMMARY:
        timetype_section(SUMMARY["timetype"])
    if "typed_covis" in SUMMARY:
        typed_covis_section(SUMMARY["typed_covis"])

    c3, c4 = st.columns(2, gap="large")
    with c3:
        section("Khách vãng lai", "đoán sản phẩm tiếp theo trong phiên",
                f"Trần của mọi bộ xếp hạng lại (candidate recall): {SUMMARY['session']['candidate_recall']:.3f}")
        ci_bars([(k_, *v) for k_, v in sess.items()], s_best)
        vt = SUMMARY.get("visitor_type")
        if vt:  # REES46 has no login flag: 'first visit' (user_id never seen in Oct+Nov) is the guest proxy
            fv, rt = vt["groups"]["first_visit"], vt["groups"]["returning"]
            st.caption(f"Dữ liệu không có cờ đăng nhập; **lần đầu ghé** (user_id chưa từng xuất hiện trong tháng 10–11) "
                       f"được coi là khách vãng lai: {vt['share_sessions_first']:.0%} số phiên tuần test. LightGBM trên "
                       f"phiên lần đầu ghé: **{fv['LightGBM re-ranker'][0]:.3f}**, phiên quay lại: "
                       f"{rt['LightGBM re-ranker'][0]:.3f} (src/run_visitor_type.py).")
    with c4:
        section("Thường được mua cùng", "leave-one-out trên giỏ hàng test",
                "Bỏ một sản phẩm khỏi giỏ, xem hệ thống có gợi ý lại được nó không.")
        ci_bars([(k_, *v) for k_, v in fbt.items()], f_best, height=190)


SHOP_PAGE = st.Page(shop, title="Cửa hàng", icon="🛍️", url_path="shop", default=True)
EVAL_PAGE = st.Page(evaluation, title="Đánh giá", icon="📊", url_path="danh-gia")
st.navigation([SHOP_PAGE, EVAL_PAGE], position="top").run()
