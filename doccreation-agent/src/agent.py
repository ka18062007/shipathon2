import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from openai import OpenAI
from PIL import Image, ImageDraw


def get_client():
    """Return (OpenAI-compatible client, deployment/model name) or (None, None)."""
    api_key = os.getenv("AZURE_OPENAI_APIKEY") or os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_MODEL")
    if api_key and endpoint and deployment:
        return (
            OpenAI(
                api_key=api_key,
                base_url=f"{endpoint.rstrip('/')}/openai/deployments/{deployment}",
                default_query={"api-version": "2024-12-01-preview"},
            ),
            deployment,
        )

    if os.getenv("OPENROUTER_API_KEY"):
        return (
            OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
            ),
            os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free"),
        )

    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    return None, None


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text


def llm_call(system: str, user: str, *, json_mode: bool = False) -> str:
    client, model = get_client()
    if client is None:
        return ""
    kwargs: dict = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_completion_tokens=16384,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    raw = raw.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
    return _strip_fences(raw)


ORCHESTRATOR_SYSTEM = """\
You are a document-planning agent. Given a user brief you must:

1. Decide the best output format:
   - "latex"  → formal reports, academic papers, structured documents, comparison tables
   - "html"   → visual one-pagers, infographics, marketing materials, dashboards
   - "ppt"    → presentations, pitch decks, slide-based summaries
   - "excel"  → spreadsheets, data tables, financial models, trackers

2. Plan the full document structure with rich, complete content.
3. Include at least ONE chart section and ONE image section.
4. The FIRST section must ALWAYS be a cover page section with type "cover".

Return ONLY valid JSON (no markdown fences):
{
  "format": "latex" | "html" | "ppt" | "excel",
  "title": "...",
  "subtitle": "...",
  "audience": "...",
  "tone": "...",
  "sections": [
    {"heading":"Cover Page","content":"...","type":"cover"},
    {
      "heading": "...",
      "content": "Full written content for this section...",
      "type": "text" | "table" | "list" | "chart" | "image" | "cover",
      "chart_spec": {"labels": [...], "values": [...], "chart_type": "bar"|"pie"|"line"},
      "image_prompt": "description of image to generate",
      "table_data": {"headers": [...], "rows": [[...], ...]}
    }
  ]
}

Rules:
- chart_spec is ONLY present when type="chart".
- image_prompt is ONLY present when type="image".
- table_data is present when type="table" — include realistic mock data.
- Every section MUST have "heading" and "content" (non-empty strings).
- The FIRST section MUST be type "cover".
- Write ALL content in full — no placeholders, no TODO, no [insert].
"""


LATEX_SYSTEM = r"""You are an expert LaTeX typesetter. Given a JSON content plan, produce a
complete, compilable LaTeX document (article class).

Packages to include: geometry, fontenc, inputenc, hyperref, booktabs, xcolor,
titlesec, enumitem, graphicx, tabularx, tcolorbox, fancyhdr, float.

Rules:
- Complete document from \documentclass to \end{document}.
- FIRST page must be a professional cover/title page using \begin{titlepage}...\end{titlepage}.
- For each section → \section{heading} with full content.
- type "table" → booktabs tabular with full data.
- type "list" → itemize/enumerate.
- Do NOT generate \includegraphics or figure environments — images injected automatically.
- Return ONLY raw LaTeX. No markdown fences. No commentary."""


HTML_SYSTEM = """\
You are an expert web designer. Given a JSON content plan, produce a single self-contained HTML file with embedded CSS.

Rules:
- FIRST section must be a full-width hero cover page (title, subtitle, accent bar).
- Dark theme, professional layout.
- Do NOT generate <img> tags — images injected automatically.
- Return ONLY raw HTML. No markdown fences. No commentary."""


PPT_LATEX_SYSTEM = r"""You are an expert LaTeX typesetter creating PRESENTATION SLIDES.
Given a JSON content plan, produce a complete compilable LaTeX document using
article class in LANDSCAPE orientation that looks like a PowerPoint.

Rules:
- \documentclass[landscape,11pt]{article}
- Each slide ends with \newpage
- FIRST slide is a title slide
- Do NOT generate \includegraphics — images injected automatically.
- Return ONLY raw LaTeX."""


REVIEW_SYSTEM = """\
You are a document quality reviewer. Given a generated document (HTML or LaTeX),
review it for broken tables, missing placeholders, unbalanced braces/tags, and cover page professionalism.

Return ONLY valid JSON:
{"issues_found":true/false,"fixes":[{"location":"...","problem":"...","fix":"..."}],"corrected_code":"FULL_CODE"}"""


def _tmp(prefix: str) -> str:
    return tempfile.NamedTemporaryFile(delete=False, suffix=".png", prefix=prefix).name


def generate_chart(spec: dict) -> str:
    labels = list(spec.get("labels") or [])
    values = list(spec.get("values") or [])
    chart_type = spec.get("chart_type", "bar")
    if not labels and not values:
        labels, values = ["A", "B", "C"], [40, 70, 30]
    n = max(1, min(len(labels) or len(values) or 3, len(values) or len(labels) or 3))
    if not labels:
        labels = [f"Item {i+1}" for i in range(n)]
    if not values:
        values = [10 * (i + 1) for i in range(n)]
    labels, values = labels[:n], values[:n]
    vals = []
    for v in values:
        try:
            vals.append(float(v))
        except Exception:
            vals.append(0.0)
    values = vals
    palette = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if chart_type == "pie":
        ax.pie(values, labels=labels, autopct="%1.1f%%", colors=palette[: len(values)])
    elif chart_type == "line":
        ax.plot(labels, values, marker="o", color=palette[0], linewidth=2.5)
        ax.fill_between(range(len(values)), values, alpha=0.15, color=palette[0])
    else:
        ax.bar(labels, values, color=palette[: len(values)], edgecolor="white", linewidth=0.6)
    ax.set_facecolor("#0f172a")
    fig.set_facecolor("#0f172a")
    ax.tick_params(colors="white")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color("white")
    path = _tmp("chart_")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _generate_image_hf(prompt: str) -> str | None:
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        return None
    models = [
        "stabilityai/stable-diffusion-xl-base-1.0",
        "black-forest-labs/FLUX.1-schnell",
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
    ]
    for model in models:
        try:
            resp = requests.post(
                f"https://router.huggingface.co/hf-inference/models/{model}",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"inputs": prompt[:500]},
                timeout=120,
            )
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                path = _tmp("hf_")
                Path(path).write_bytes(resp.content)
                return path
            if resp.status_code == 503:
                try:
                    wait = min(resp.json().get("estimated_time", 20), 60)
                except Exception:
                    wait = 20
                time.sleep(wait)
                resp = requests.post(
                    f"https://router.huggingface.co/hf-inference/models/{model}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"inputs": prompt[:500]},
                    timeout=120,
                )
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                    path = _tmp("hf_")
                    Path(path).write_bytes(resp.content)
                    return path
        except Exception:
            continue
    return None


def _generate_image_placeholder(prompt: str) -> str:
    img = Image.new("RGB", (1200, 630), color=(15, 23, 42))
    d = ImageDraw.Draw(img)
    for i in range(0, 1200, 3):
        shade = int(15 + (i / 1200) * 25)
        d.line([(i, 0), (i, 630)], fill=(shade, shade + 8, shade + 27))
    y = 260
    for line in [prompt[:90], prompt[90:180] if len(prompt) > 90 else ""]:
        if line:
            d.text((60, y), line, fill=(148, 163, 184))
            y += 30
    path = _tmp("img_")
    img.save(path, quality=95)
    return path


def generate_image(prompt: str) -> str:
    return _generate_image_hf(prompt) or _generate_image_placeholder(prompt)


def _ensure_cover(plan: dict):
    sections = plan.get("sections", [])
    if not sections or sections[0].get("type") != "cover":
        sections.insert(
            0,
            {
                "heading": "Cover Page",
                "content": f"{plan.get('title', 'Document')}\n{plan.get('subtitle', '')}",
                "type": "cover",
            },
        )
    plan["sections"] = sections


def _fallback_plan(brief: str) -> dict:
    title = (brief.strip().splitlines()[0])[:80] or "Generated Document"
    fmt = "latex" if shutil.which("pdflatex") else "html"
    return dict(
        format=fmt,
        title=title,
        subtitle="Auto-generated",
        audience="General",
        tone="Professional",
        sections=[
            dict(heading="Cover Page", content=f"{title}\nAuto-generated document", type="cover"),
            dict(heading="Overview", content=brief.strip(), type="text"),
            dict(heading="Key Points", content="- Point 1\n- Point 2\n- Point 3", type="list"),
            dict(
                heading="Comparison",
                content="Visual comparison",
                type="chart",
                chart_spec=dict(labels=["A", "B", "C"], values=[65, 45, 80], chart_type="bar"),
            ),
            dict(heading="Illustration", content="Visual summary", type="image", image_prompt=f"Visual for: {title}"),
        ],
    )


def orchestrate(brief: str) -> dict:
    client, _ = get_client()
    if client is None:
        plan = _fallback_plan(brief)
        _ensure_cover(plan)
        return plan
    raw = llm_call(ORCHESTRATOR_SYSTEM, brief, json_mode=True)
    if not raw:
        plan = _fallback_plan(brief)
        _ensure_cover(plan)
        return plan
    try:
        plan = json.loads(raw)
        if "sections" not in plan:
            raise ValueError("missing sections")
        _ensure_cover(plan)
        return plan
    except Exception:
        plan = _fallback_plan(brief)
        _ensure_cover(plan)
        return plan


def process_visuals(plan: dict) -> dict:
    has_chart, has_image = False, False
    for sec in plan.get("sections", []):
        try:
            if sec.get("type") == "chart":
                sec["_asset"] = generate_chart(sec.get("chart_spec") or {})
                has_chart = True
            elif sec.get("type") == "image":
                sec["_asset"] = generate_image(sec.get("image_prompt", sec.get("heading", "illustration")))
                has_image = True
        except Exception:
            continue
    if not has_chart:
        plan.setdefault("sections", []).append(
            dict(
                heading="Chart",
                content="Comparison chart",
                type="chart",
                _asset=generate_chart(dict(labels=["A", "B", "C"], values=[60, 40, 80], chart_type="bar")),
            )
        )
    if not has_image:
        plan.setdefault("sections", []).append(
            dict(heading="Illustration", content="Visual", type="image", _asset=generate_image(plan.get("title", "Doc")))
        )
    return plan


def _plan_for_llm(plan: dict) -> dict:
    clean = json.loads(json.dumps(plan, default=str))
    for sec in clean.get("sections", []):
        sec.pop("_asset", None)
        sec.pop("chart_spec", None)
        sec.pop("image_prompt", None)
    return clean


def _collect_assets(plan: dict) -> list[tuple[str, str]]:
    out = []
    for sec in plan.get("sections", []):
        asset = sec.get("_asset")
        if asset and isinstance(asset, str) and os.path.exists(asset):
            out.append((sec.get("heading", "Figure"), asset))
    return out


def _to_data_uri(filepath: str) -> str:
    try:
        return f"data:image/png;base64,{base64.b64encode(Path(filepath).read_bytes()).decode()}"
    except Exception:
        return filepath


def _inject_images_latex(latex: str, plan: dict) -> str:
    assets = _collect_assets(plan)
    if not assets:
        return latex
    if r"\usepackage{float}" not in latex and r"\usepackage" in latex:
        latex = latex.replace(r"\usepackage{graphicx", r"\usepackage{float}\n\usepackage{graphicx", 1)
    for heading, path in assets:
        block = (
            "\n\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=0.85\\linewidth]{{{path}}}\n"
            f"\\caption{{{heading}}}\n\\end{figure}\n"
        )
        esc = re.escape(heading)
        m = re.search(rf"(\\section\{{{esc}[^}}]*\}})", latex)
        if m:
            pos = m.end()
            nxt = re.search(r"\\section\{", latex[pos:])
            end = latex.find(r"\end{document}", pos)
            if nxt:
                ins = pos + nxt.start()
            elif end != -1:
                ins = end
            else:
                ins = len(latex)
            latex = latex[:ins] + block + latex[ins:]
        else:
            end = latex.rfind(r"\end{document}")
            if end != -1:
                latex = latex[:end] + block + latex[end:]
    return latex


def _inject_images_html(html: str, plan: dict) -> str:
    assets = _collect_assets(plan)
    if not assets:
        return html
    for heading, path in assets:
        data_uri = _to_data_uri(path)
        tag = (
            f'<div style="margin:20px 0;text-align:center;">'
            f'<img src="{data_uri}" style="width:100%;max-width:800px;border-radius:12px;" alt="{heading}"/>'
            f'<p style="color:#9ca3af;font-size:14px;margin-top:8px;">{heading}</p></div>'
        )
        esc = re.escape(heading)
        m = re.search(rf"(<h[23][^>]*>.*?{esc}.*?</h[23]>)", html, re.IGNORECASE | re.DOTALL)
        if m:
            start = m.end()
            nxt = re.search(r"<h[23][^>]*>", html[start:])
            if nxt:
                ins = start + nxt.start()
            else:
                close = html.find("</body>", start)
                ins = close if close != -1 else len(html)
            html = html[:ins] + tag + html[ins:]
        else:
            close = html.rfind("</body>")
            if close != -1:
                html = html[:close] + tag + html[close:]
    return html


def render(plan: dict) -> tuple[str, str]:
    fmt = plan.get("format", "html")
    client, _ = get_client()
    if client is None:
        code = _fallback_html(plan) if fmt == "html" else _fallback_latex(plan)
        return code, fmt
    llm_plan = _plan_for_llm(plan)
    if fmt == "ppt":
        system = PPT_LATEX_SYSTEM
    elif fmt == "latex":
        system = LATEX_SYSTEM
    else:
        system = HTML_SYSTEM
    code = llm_call(system, f"Content plan:\n{json.dumps(llm_plan, indent=2)}")
    if not code:
        code = _fallback_html(plan) if fmt == "html" else _fallback_latex(plan)
    if fmt in ("latex", "ppt"):
        code = _inject_images_latex(code, plan)
    else:
        code = _inject_images_html(code, plan)
    return code, fmt


def review_document(code: str, fmt: str) -> str:
    client, _ = get_client()
    if client is None:
        return code
    try:
        raw = llm_call(REVIEW_SYSTEM, f"Review this {fmt.upper()} document:\n\n{code}", json_mode=True)
        if not raw:
            return code
        data = json.loads(raw)
        corrected = data.get("corrected_code") or ""
        if corrected and len(corrected) > len(code) * 0.5:
            return corrected
        return code
    except Exception:
        return code


def compile_latex(code: str):
    try:
        code = code.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        with tempfile.TemporaryDirectory() as d:
            tex = Path(d) / "doc.tex"
            tex.write_bytes(code.encode("utf-8", errors="replace"))
            r = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", d, str(tex)],
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", d, str(tex)],
                capture_output=True,
                timeout=60,
            )
            pdf = Path(d) / "doc.pdf"
            if pdf.exists():
                return pdf.read_bytes(), "OK"
            log = r.stdout.decode("utf-8", errors="replace")[-2000:]
            return None, log
    except FileNotFoundError:
        return None, "pdflatex not installed"


def _fallback_html(plan: dict) -> str:
    title = plan.get("title", "Document")
    subtitle = plan.get("subtitle", "")
    css = (
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');"
        ":root{--bg:#0b1220;--card:#0f1a2f;--text:#e5e7eb;--muted:#9ca3af;--accent:#3b82f6}"
        "body{margin:0;font-family:Inter,system-ui;background:var(--bg);color:var(--text)}"
        ".w{max-width:900px;margin:0 auto;padding:40px}"
        ".cover{min-height:60vh;display:flex;flex-direction:column;justify-content:center;align-items:center;"
        "background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 50%,#0f172a 100%);border-radius:14px;margin-bottom:32px;"
        "padding:60px;text-align:center}"
        ".cover h1{font-size:48px;font-weight:800;margin:0 0 12px;background:linear-gradient(90deg,#3b82f6,#60a5fa);"
        "-webkit-background-clip:text;-webkit-text-fill-color:transparent}"
        ".cover .bar{width:80px;height:4px;background:#3b82f6;border-radius:2px;margin:16px auto}"
        ".cover .sub{color:var(--muted);font-size:18px}"
        ".c{background:var(--card);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:32px;margin-bottom:24px}"
        "h2{margin-top:0;font-size:20px;color:var(--accent)}img{width:100%;border-radius:12px;margin:16px 0}"
    )
    parts = [
        f"<!doctype html><html><head><meta charset='utf-8'/><style>{css}</style></head><body><div class='w'>",
        f"<div class='cover'><h1>{title}</h1><div class='bar'></div><div class='sub'>{subtitle}</div></div>",
    ]
    for sec in plan.get("sections", []):
        if sec.get("type") == "cover":
            continue
        parts.append("<div class='c'>")
        parts.append(f"<h2>{sec.get('heading','')}</h2>")
        parts.append(f"<div>{(sec.get('content') or '').replace(chr(10),'<br/>')}</div>")
        if sec.get("_asset"):
            parts.append(f"<img src='{_to_data_uri(sec['_asset'])}'/>")
        parts.append("</div>")
    parts.append("</div></body></html>")
    return "".join(parts)


def _fallback_latex(plan: dict) -> str:
    title = plan.get("title", "Document")
    subtitle = plan.get("subtitle", "")
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=2.5cm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}",
        r"\usepackage{graphicx,xcolor,booktabs,tcolorbox,hyperref,enumitem,float}",
        r"\definecolor{accentblue}{HTML}{3b82f6}",
        r"\begin{document}",
        r"\begin{titlepage}\centering\vspace*{3cm}",
        r"{\Huge\bfseries\color{accentblue} " + title + r"}\\\vspace{0.5cm}",
        r"{\Large\color{gray} " + subtitle + r"}\\\vspace{1cm}",
        r"{\color{accentblue}\rule{0.4\linewidth}{2pt}}\\\vspace{2cm}",
        r"{\large\today}",
        r"\end{titlepage}",
    ]
    for sec in plan.get("sections", []):
        if sec.get("type") == "cover":
            continue
        lines.append(r"\section{" + (sec.get("heading") or "") + "}")
        lines.append(sec.get("content") or "")
    lines.append(r"\end{document}")
    return "\n".join(lines)


def generate_from_brief(brief: str) -> dict:
    """
    Main Nasiko entrypoint.
    Returns JSON with:
      - format
      - title/subtitle
      - code (html or latex)
      - artifacts: base64 of binary outputs when applicable
    """
    plan = orchestrate(brief)
    plan = process_visuals(plan)
    code, fmt = render(plan)
    code = review_document(code, fmt)
    if fmt in ("latex", "ppt"):
        code = _inject_images_latex(code, plan)
    else:
        code = _inject_images_html(code, plan)

    out: dict = {
        "format": fmt,
        "title": plan.get("title"),
        "subtitle": plan.get("subtitle"),
        "code": code,
        "artifacts": {},
    }

    if fmt in ("latex", "ppt"):
        pdf, _ = compile_latex(code)
        if pdf:
            out["artifacts"]["pdf_base64"] = base64.b64encode(pdf).decode("ascii")
    # excel/pptx generation is handled by the Gradio UI in app.py; in Nasiko mode we return code + PDF for ppt.
    return out

