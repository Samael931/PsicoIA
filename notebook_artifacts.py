"""Artefactos del cuaderno: árbol jerárquico, Markdown y vista HTML autónoma.

El cuaderno guarda Markdown. Para un mapa mental no hace falta una librería
externa: los encabezados y listas ya describen una jerarquía. Este módulo
convierte ese Markdown en un árbol, lo vuelve a emitir como Markdown y genera
una página HTML autocontenida que dibuja el árbol con SVG.
"""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
MAX_NODES = 120


def _clean(value: Any, limit: int = 240) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        text = text[: max(1, limit - 1)].rstrip() + "…"
    return text


def _node(title: Any, level: int = 1) -> dict:
    return {
        "id": "",
        "title": _clean(title, 220) or "Sin título",
        "level": max(1, int(level)),
        "children": [],
    }


def _assign_ids(node: dict, prefix: str = "n") -> None:
    node["id"] = prefix
    for index, child in enumerate(node.get("children", []), start=1):
        _assign_ids(child, f"{prefix}-{index}")


def tree_from_markdown(markdown: str, title: str = "") -> dict:
    """Convierte Markdown en un árbol de nodos con ids estables.

    - Los encabezados definen ramas.
    - Las listas con viñetas o numeradas cuelgan del encabezado actual.
    - Si no hay encabezados, se usa el título o la primera línea como raíz.
    """
    lines = str(markdown or "").splitlines()
    roots: list[dict] = []
    stack: list[dict] = []
    intro: list[str] = []
    count = 0
    in_fence = False

    for raw in lines:
        line = raw.rstrip()
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = line.strip()
        if not stripped:
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            node = _node(heading.group(2), level)
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            if stack:
                stack[-1]["children"].append(node)
            else:
                roots.append(node)
            stack.append(node)
            count += 1
            continue

        item = _ITEM_RE.match(line)
        if item:
            level = (stack[-1]["level"] + 1) if stack else 1
            node = _node(item.group(1), level)
            if stack:
                stack[-1]["children"].append(node)
            else:
                roots.append(node)
            count += 1
            continue

        label = _clean(stripped.lstrip(">").strip(), 180)
        if not label or label.startswith("|"):
            continue
        if label.startswith("_") and label.endswith("_"):
            # Nota metodológica o pie: útil en el documento, ruido en el mapa.
            continue
        if stack:
            if len(stack[-1]["children"]) < 6 and count < MAX_NODES:
                stack[-1]["children"].append(_node(label, stack[-1]["level"] + 1))
                count += 1
        elif count < MAX_NODES:
            intro.append(label)
            count += 1

    if not roots and not intro:
        root = _node(title or "Cuaderno", 1)
    elif not roots:
        root = _node(title or intro[0], 1)
        start = 1 if (not title or title == intro[0]) else 0
        root["children"] = [_node(text, 2) for text in intro[start:8]]
    elif len(roots) == 1:
        root = roots[0]
    else:
        root = _node(title or "Documento", 1)
        root["children"] = roots

    _assign_ids(root)
    return root


def tree_to_markdown(tree: dict) -> str:
    """Vuelve a emitir el árbol como Markdown jerárquico (máximo 6 niveles)."""
    lines: list[str] = []

    def walk(node: dict, depth: int) -> None:
        level = min(depth + 1, 6)
        text = _clean(node.get("title", ""), 220)
        lines.append(f"{'#' * level} {text}".rstrip())
        children = node.get("children") or []
        if children:
            lines.append("")
        for child in children:
            walk(child, depth + 1)

    walk(tree or _node("Cuaderno", 1), 0)
    return "\n".join(lines).strip() + "\n"


def has_hierarchy(markdown: str) -> bool:
    """True si el texto contiene al menos un encabezado Markdown."""
    return any(
        _HEADING_RE.match(line.strip())
        for line in str(markdown or "").splitlines()
    )


def title_from_markdown(markdown: str, fallback: str = "Cuaderno") -> str:
    """Título legible: primer encabezado o primera línea con contenido."""
    for raw in str(markdown or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = _HEADING_RE.match(line)
        candidate = heading.group(2) if heading else line.lstrip("#-* ").strip()
        if candidate:
            return _clean(candidate, 120)
    return _clean(fallback, 120) or "Cuaderno"


def _inline(value: str) -> str:
    text = html.escape(str(value or ""), quote=True)
    text = _LINK_RE.sub(
        r'<a href="\2" rel="noopener noreferrer">\1</a>', text
    )
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+?)`", r"<code>\1</code>", text)
    text = re.sub(r"(^|[^*])\*([^*\n]+)\*", r"\1<em>\2</em>", text)
    return text


def render_markdown_html(markdown: str) -> str:
    """Render Markdown básico y seguro (encabezados, listas, énfasis, código)."""
    out: list[str] = []
    list_type = ""

    def close_list() -> None:
        nonlocal list_type
        if list_type:
            out.append(f"</{list_type}>")
            list_type = ""

    for raw in str(markdown or "").splitlines():
        line = raw.strip()
        if not line:
            close_list()
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            close_list()
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            continue
        if re.match(r"^[-*+]\s+", line):
            if list_type != "ul":
                close_list()
                out.append("<ul>")
                list_type = "ul"
            out.append(f"<li>{_inline(re.sub(r'^[-*+]\s+', '', line))}</li>")
            continue
        ordered = re.match(r"^\d+[.)]\s+", line)
        if ordered:
            if list_type != "ol":
                close_list()
                out.append("<ol>")
                list_type = "ol"
            out.append(f"<li>{_inline(re.sub(r'^\d+[.)]\s+', '', line))}</li>")
            continue
        close_list()
        if line.startswith(">"):
            out.append(f"<blockquote>{_inline(line.lstrip('> ').strip())}</blockquote>")
        else:
            out.append(f"<p>{_inline(line)}</p>")
    close_list()
    return "\n".join(out)


@lru_cache(maxsize=1)
def _mindmap_js() -> str:
    """Carga el renderizador SVG compartido con el frontend."""
    path = Path(__file__).resolve().parent.parent / "frontend" / "mindmap.js"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return (
            "window.PsicoMindmap = { parse: function(){ return { title: '', children: [] }; },"
            " render: function(host){ if (host) { host.textContent = "
            "'No se encontró el renderizador de mapas.'; } return null; },"
            " download: function(){} };"
        )


def _safe_filename(value: str, default: str = "cuaderno") -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", str(value or "")).strip("-")
    return (name or default)[:80]


def render_view_html(entry: dict, tree: dict | None = None) -> str:
    """Página HTML autónoma para abrir una entrada del cuaderno en otra pestaña."""
    text = str(entry.get("text") or "")
    title = _clean(
        entry.get("title") or title_from_markdown(text, "Cuaderno"), 140
    )
    tree = tree or tree_from_markdown(text, title)
    doc_html = render_markdown_html(text) or "<p>Entrada vacía.</p>"
    tree_json = json.dumps(tree, ensure_ascii=False).replace("</", "<\\/")
    entry_id = json.dumps(str(entry.get("id") or ""))
    title_json = json.dumps(title, ensure_ascii=False).replace("</", "<\\/")
    file_stem = _safe_filename(entry.get("id") or title, "cuaderno")
    source = html.escape(str(entry.get("source") or "Cuaderno"))
    created = html.escape(str(entry.get("created_at") or ""))
    kind = html.escape(str(entry.get("format") or "markdown"))
    safe_title = html.escape(title)
    markdown_json = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    mindmap_js = _mindmap_js().replace("</script", "<\\/script")

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>{safe_title} · PsicoIA</title>
<style>
:root {{
  --bg: #f4efe6; --surface: #fbf8f2; --surface-2: #efe9dc; --texto: #1d2b2a;
  --texto-suave: #566460; --borde: #d8d1c2; --acento: #0f3d3e;
  --radio: 4px; --font-ui: "Avenir Next", "Segoe UI", system-ui, sans-serif;
}}
:root[data-theme="dark"] {{
  --bg: #121c1c; --surface: #192624; --surface-2: #21302e; --texto: #e9e3d6;
  --texto-suave: #aebbb6; --borde: #354744; --acento: #7fa99b;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #121c1c; --surface: #192624; --surface-2: #21302e; --texto: #e9e3d6;
    --texto-suave: #aebbb6; --borde: #354744; --acento: #7fa99b;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 22px; background: var(--bg); color: var(--texto);
  font-family: var(--font-ui); font-size: 15px; line-height: 1.55;
}}
header {{
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 18px; flex-wrap: wrap; margin-bottom: 16px;
}}
.kicker {{ margin: 0; color: var(--texto-suave); font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; }}
h1 {{ margin: 4px 0 6px; font-size: 1.55rem; line-height: 1.2; }}
.meta {{ margin: 0; color: var(--texto-suave); font-size: 0.76rem; }}
.actions, .tabs, .map-toolbar {{ display: flex; gap: 8px; flex-wrap: wrap; }}
button, .btn {{
  padding: 7px 11px; border: 1px solid var(--borde); border-radius: var(--radio);
  background: var(--surface); color: var(--texto); font: inherit; font-size: 0.78rem;
  cursor: pointer; text-decoration: none;
}}
button:hover, .btn:hover {{ border-color: var(--acento); }}
button.activa {{ border-color: var(--acento); background: var(--acento); color: var(--bg); }}
main {{ border: 1px solid var(--borde); border-radius: var(--radio); background: var(--surface); padding: 18px; }}
.panel {{ display: none; }}
.panel.activo {{ display: block; }}
.documento {{ max-width: 86ch; }}
.documento h1 {{ font-size: 1.35rem; }}
.documento h2 {{ font-size: 1.14rem; margin-top: 18px; }}
.documento h3 {{ font-size: 1rem; margin-top: 14px; }}
.documento ul, .documento ol {{ margin: 8px 0 8px 20px; padding: 0; }}
.documento li {{ margin: 3px 0; }}
.documento code {{ padding: 1px 4px; border-radius: 2px; background: var(--surface-2); }}
.documento blockquote {{ margin: 8px 0; padding-left: 10px; border-left: 3px solid var(--borde); color: var(--texto-suave); }}
.documento a {{ color: var(--acento); }}
.mapa {{ overflow: auto; min-height: 320px; max-height: 68vh; border: 1px solid var(--borde); border-radius: var(--radio); background: var(--bg); }}
.mindmap-wrap {{ padding: 12px; }}
.mindmap-svg {{ display: block; cursor: grab; font-family: var(--font-ui); }}
.mindmap-svg:active {{ cursor: grabbing; }}
.mm-edge {{ fill: none; stroke: var(--borde); stroke-width: 1.5; }}
.mm-box {{ stroke: var(--borde); stroke-width: 1; }}
.mm-label {{ font-size: 12px; fill: var(--texto); pointer-events: none; }}
.mm-root .mm-box {{ fill: var(--acento); stroke: var(--acento); }}
.mm-root .mm-label {{ fill: var(--bg); font-weight: 600; }}
.mm-depth-1 .mm-box {{ fill: var(--surface-2); }}
.mm-depth-2 .mm-box, .mm-depth-3 .mm-box {{ fill: var(--surface); }}
.mm-node {{ cursor: pointer; }}
.mm-node:hover .mm-box {{ stroke: var(--acento); stroke-width: 2; }}
.vacio {{ color: var(--texto-suave); }}
</style>
</head>
<body>
<header>
  <div>
    <p class="kicker">PsicoIA · Cuaderno</p>
    <h1>{safe_title}</h1>
    <p class="meta">{source} · {created} · {kind}</p>
  </div>
  <div class="actions">
    <button type="button" id="descargar-md">Descargar .md</button>
    <button type="button" id="descargar-svg">Descargar .svg</button>
  </div>
</header>
<nav class="tabs" aria-label="Vista de la entrada">
  <button type="button" class="tab activa" data-panel="documento">Documento</button>
  <button type="button" class="tab" data-panel="mapa">Mapa mental</button>
</nav>
<main>
  <section class="panel activo documento" id="panel-documento">{doc_html}</section>
  <section class="panel" id="panel-mapa">
    <div class="map-toolbar" style="margin-bottom: 8px">
      <button type="button" id="zoom-in" title="Acercar">+</button>
      <button type="button" id="zoom-out" title="Alejar">−</button>
      <button type="button" id="zoom-reset">Restablecer</button>
      <span class="meta" style="align-self: center">Haz clic en un nodo para plegar o desplegar.</span>
    </div>
    <div class="mapa" id="mapa"></div>
  </section>
</main>
<script type="application/json" id="psico-tree">{tree_json}</script>
<script type="application/json" id="psico-markdown">{markdown_json}</script>
<script>{mindmap_js}</script>
<script>
(function () {{
  'use strict';
  var tree = JSON.parse(document.getElementById('psico-tree').textContent || '{{}}');
  var markdown = JSON.parse(document.getElementById('psico-markdown').textContent || '""');
  var entry = {{ id: {entry_id}, title: {title_json} }};
  var view = null;
  var host = document.getElementById('mapa');

  function activar(nombre) {{
    document.querySelectorAll('.tab').forEach(function (tab) {{
      tab.classList.toggle('activa', tab.dataset.panel === nombre);
    }});
    document.querySelectorAll('.panel').forEach(function (panel) {{
      panel.classList.toggle('activo', panel.id === 'panel-' + nombre);
    }});
    if (nombre === 'mapa' && !view) dibujar();
  }}

  function dibujar() {{
    if (!window.PsicoMindmap) {{
      host.innerHTML = '<p class="vacio">Renderizador de mapas no disponible.</p>';
      return;
    }}
    view = window.PsicoMindmap.render(host, tree, {{ title: entry.title }});
  }}

  document.querySelectorAll('.tab').forEach(function (tab) {{
    tab.addEventListener('click', function () {{ activar(tab.dataset.panel); }});
  }});
  document.getElementById('zoom-in').addEventListener('click', function () {{ if (view) view.zoomIn(); }});
  document.getElementById('zoom-out').addEventListener('click', function () {{ if (view) view.zoomOut(); }});
  document.getElementById('zoom-reset').addEventListener('click', function () {{ if (view) view.reset(); }});
  document.getElementById('descargar-md').addEventListener('click', function () {{
    var blob = new Blob([markdown], {{ type: 'text/markdown;charset=utf-8' }});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url; a.download = '{file_stem}.md';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () {{ URL.revokeObjectURL(url); }}, 0);
  }});
  document.getElementById('descargar-svg').addEventListener('click', function () {{
    var svg = host.querySelector('svg');
    if (window.PsicoMindmap && svg) window.PsicoMindmap.download(svg, '{file_stem}.svg');
  }});

  dibujar();
}})();
</script>
</body>
</html>
"""
