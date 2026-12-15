"""Smoke test of the Streamlit demo: browsing builds the session, sign-up carries it over, every user type,
the cart and the evaluation page render without exceptions.
Skipped when the artifacts have not been built (src/build_artifacts.py) or results/summary.json is missing."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "models.pkl").exists() or not (ROOT / "results" / "summary.json").exists(),
                                reason="demo artifacts not built")


def _btn(at, label):
    return [b for b in at.button if b.label == label]


def test_demo_flows():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception
    n0 = len(at.session_state.trail)

    # browsing: 'Xem' on a card opens the quick view and extends the session
    _btn(at, "Xem")[0].click().run()
    assert not at.exception and len(at.session_state.trail) == n0 + 1 and at.session_state.qv is not None
    at.session_state.qv = None
    at.run()

    # empty session -> trending; sample session back
    _btn(at, "Xoá phiên")[0].click().run()
    assert not at.exception and at.session_state.trail == []
    _btn(at, "Phiên mẫu")[0].click().run()
    assert not at.exception and at.session_state.trail

    # sign up from the guest session: becomes a new member, profile from the trail
    _btn(at, "Đăng ký thành viên với phiên này")[0].click().run()
    assert not at.exception and at.session_state.persona == "Thành viên mới" and at.session_state.from_guest > 0

    # returning members: a heavy user and the 'no history' account
    at.segmented_control(key="persona").set_value("Thành viên cũ").run()
    assert not at.exception
    sb = [s for s in at.selectbox if s.key == "uid"][0]
    for i in (0, len(sb.options) - 1):
        [s for s in at.selectbox if s.key == "uid"][0].select_index(i).run()
        assert not at.exception
    # the last account has no history: with a session it gets session recommendations, without one trending
    assert any("từ phiên đang xem" in m.value for m in at.markdown) or any("từ phiên đang xem" in str(h.proto) for h in at.get("html"))
    _btn(at, "Xoá phiên")[0].click().run()
    assert not at.exception
    assert any("Đang thịnh hành" in str(h.proto) for h in at.get("html")) or any("Đang thịnh hành" in m.value for m in at.markdown)
    _btn(at, "Phiên mẫu")[0].click().run()

    # cart
    at.segmented_control(key="persona").set_value("Khách vãng lai").run()
    _btn(at, "Giỏ mẫu")[0].click().run()
    assert not at.exception and len(at.session_state.cart) == 2


def test_evaluation_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    from streamlit.navigation.page import calc_hash
    # switch_page() only takes page files; pages here are functions, identified by the hash of url_path
    at._page_hash = calc_hash("danh-gia")
    at.run()
    assert not at.exception
    # 4 headline numbers, plus optional sections depending on which results were summarised:
    # new products only (4), users with no history (3), repeat module / event type + time (3),
    # event-type co-visitation (3)
    assert len(at.metric) in {4 + a + b + c + d for a in (0, 4) for b in (0, 3) for c in (0, 3) for d in (0, 3)}


def test_presenter_mode():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    at.button(key="pr_start").click().run()
    assert not at.exception and at.session_state.present == 0 and at.session_state.trail == []
    seen = []
    while True:
        seen.append((at.session_state.persona, len(at.session_state.trail), len(at.session_state.cart)))
        nxt = [b for b in at.button if b.key == "pr_next"]
        if not nxt:
            break
        nxt[0].click().run()
        assert not at.exception, at.exception
    assert at.session_state.present == 6
    assert seen[1][1] > 0 and seen[2][2] > 0                      # session, then cart
    assert seen[3][0] == "Thành viên mới" and seen[4][0] == "Thành viên cũ"
    at.button(key="pr_prev").click().run()
    assert not at.exception and at.session_state.present == 5
    at.button(key="pr_exit").click().run()
    assert not at.exception and at.session_state.present is None
