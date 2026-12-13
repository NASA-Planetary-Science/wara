"""The plotly pages carry the Chromium-83 compatibility shim (wara.gui.webcompat).

PyQt5's QtWebEngine is Chromium 83, where plotly.js 3+ aborts on load; the
shim must run before the bundle. Checked on the page text: loading a 5 MB
page in QtWebEngine takes seconds, far over the test budget.
"""
import plotly.graph_objects as go

from wara.gui.webcompat import COMPAT_JS, plotly_html, with_compat


def test_shim_is_the_first_script_and_precedes_plotly():
    html = plotly_html(go.Figure(go.Scatter(x=[0, 1], y=[0, 1])))
    shim = html.index("__waraCompat")
    assert shim < html.index("<script", html.index("</script>"))  # before bundle
    assert html.index("<head>") < shim < html.index("</head>")
    assert html.count("__waraCompat") == COMPAT_JS.count("__waraCompat")


def test_with_compat_is_idempotent_and_handles_fragments():
    page = "<html><head></head><body></body></html>"
    once = with_compat(page)
    assert with_compat(once) == once
    assert with_compat("<div></div>").startswith("<script>")


def test_shim_covers_what_chromium_83_lacks():
    for name in ("replaceAll", "'at'", "hasOwn", "findLast", "insertRule",
                 ":focus-visible"):
        assert name in COMPAT_JS
