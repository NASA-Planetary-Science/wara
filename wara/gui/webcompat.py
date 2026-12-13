"""Plotly pages that still run in PyQt5's QtWebEngine (Chromium 83).

pip's ``PyQtWebEngine-Qt5`` stops at Qt 5.15.2, whose QtWebEngine is
Chromium 83 (2020). plotly >= 6 inlines plotly.js 3+, written for browsers
newer than that, and two things abort the bundle before ``Plotly`` is
defined:

* it inserts a ``:focus-visible`` CSS rule (Chromium 86), and
  ``CSSStyleSheet.insertRule`` throws on a selector it cannot parse;
* it calls ``String.prototype.replaceAll`` (Chromium 85).

Every script after the bundle then fails too ("Plotly is not defined",
"waraSetGrid is not defined", ...), so the globe, the 2D map and the API 3D
view come up blank. :data:`COMPAT_JS` runs first and fills those gaps:
polyfills for the ES2021-22 built-ins plotly.js uses (``replaceAll``,
``at``, ``Object.hasOwn``, ``findLast``), and an ``insertRule`` that falls
back from ``:focus-visible`` to ``:focus`` and otherwise skips a rule it
cannot parse instead of throwing. Each polyfill defines only what is
missing, so on a current Chromium (PyQt6, a newer Qt build) it does nothing.

Use :func:`plotly_html` wherever a figure goes into a ``QWebEngineView``.
"""

COMPAT_JS = r"""
(function () {
  function def(o, k, f) {
    if (o && !o[k]) Object.defineProperty(o, k, {value: f, writable: true,
                                                configurable: true});
  }
  def(String.prototype, 'replaceAll', function (a, b) {
    if (a instanceof RegExp) return this.replace(a, b);
    return this.split(a).join(typeof b === 'function' ? b(a) : b);
  });
  function at(n) {
    n = Math.trunc(n) || 0;
    if (n < 0) n += this.length;
    return n < 0 || n >= this.length ? undefined : this[n];
  }
  def(Array.prototype, 'at', at);
  def(String.prototype, 'at', at);
  ['Int8Array', 'Uint8Array', 'Uint8ClampedArray', 'Int16Array',
   'Uint16Array', 'Int32Array', 'Uint32Array', 'Float32Array',
   'Float64Array'].forEach(function (t) {
    if (window[t]) def(window[t].prototype, 'at', at);
  });
  def(Object, 'hasOwn', function (o, k) {
    return Object.prototype.hasOwnProperty.call(o, k);
  });
  def(Array.prototype, 'findLast', function (f, t) {
    for (var i = this.length - 1; i >= 0; i--)
      if (f.call(t, this[i], i, this)) return this[i];
  });
  def(Array.prototype, 'findLastIndex', function (f, t) {
    for (var i = this.length - 1; i >= 0; i--)
      if (f.call(t, this[i], i, this)) return i;
    return -1;
  });
  var P = window.CSSStyleSheet && CSSStyleSheet.prototype;
  if (P && !P.__waraCompat) {
    var insert = P.insertRule;
    P.insertRule = function (rule, index) {
      try { return insert.call(this, rule, index); } catch (e) {
        rule = String(rule);
        if (rule.indexOf(':focus-visible') >= 0) {
          try {
            return insert.call(this, rule.split(':focus-visible').join(':focus'),
                               index);
          } catch (e2) { /* fall through: skip the rule */ }
        }
        return 0;
      }
    };
    P.__waraCompat = true;
  }
})();
"""

_TAG = "<script>" + COMPAT_JS + "</script>"


def with_compat(html):
    """*html* with :data:`COMPAT_JS` as the first script in ``<head>``.

    Pages without a ``<head>`` get it at the very start. Idempotent.
    """
    if "__waraCompat" in html:
        return html
    if "<head>" in html:
        return html.replace("<head>", "<head>" + _TAG, 1)
    return _TAG + html


def plotly_html(fig, **kwargs):
    """``fig.to_html(include_plotlyjs="inline", full_html=True, **kwargs)``,
    made to run in PyQt5's Chromium-83 QtWebEngine (see the module doc)."""
    kwargs.setdefault("include_plotlyjs", "inline")
    kwargs.setdefault("full_html", True)
    return with_compat(fig.to_html(**kwargs))
