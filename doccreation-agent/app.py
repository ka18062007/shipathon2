"""
Document Creation Agent (PS-02)
Agentic Multi-Format Document Creation — accepts a natural language brief,
autonomously picks the output format, plans structure, generates visuals,
and produces a polished, ready-to-use file (HTML, LaTeX/PDF, PPT, or Excel).
"""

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
import gradio as gr
import requests
from openai import OpenAI
from PIL import Image, ImageDraw

# ── LLM Client ──────────────────────────────────────────────────────────────────

def get_client():
    """Return (OpenAI-compatible client, deployment/model name) or (None, None)."""
    api_key = os.getenv("AZURE_OPENAI_APIKEY") or os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_MODEL")
    if api_key and endpoint and deployment:
        return OpenAI(
            api_key=api_key,
            base_url=f"{endpoint.rstrip('/')}/openai/deployments/{deployment}",
            default_query={"api-version": "2024-12-01-preview"},
        ), deployment

    if os.getenv("OPENROUTER_API_KEY"):
        return OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        ), os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")

    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    return None, None


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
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
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_completion_tokens=16384,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    raw = raw.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
    return _strip_fences(raw)


# ── System Prompts ───────────────────────────────────────────────────────────────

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
    {
      "heading": "Cover Page",
      "content": "...",
      "type": "cover"
    },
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
- The FIRST section MUST be type "cover" — it serves as the document title page.
- Write ALL content in full — no placeholders, no "TODO", no "[insert here]".
- For excel format, include multiple table sections with realistic numeric data.
- For ppt format, keep content concise and slide-friendly.
"""

LATEX_SYSTEM = r"""You are an expert LaTeX typesetter. Given a JSON content plan, produce a
complete, compilable LaTeX document (article class).

Packages to include: geometry, fontenc, inputenc, hyperref, booktabs, xcolor,
titlesec, enumitem, graphicx, tabularx, tcolorbox, fancyhdr, float.

Rules:
- Complete document from \documentclass to \end{document}.
- The FIRST page must be a professional cover/title page using \begin{titlepage}...\end{titlepage}.
  Include the title in large bold font, subtitle, a colored rule, and date at the bottom.
  Use \thispagestyle{empty} and \newpage after it.
- For each section → \section{heading} with full content.
- type "table" → booktabs tabular with full data.
- type "list" → itemize/enumerate.
- Do NOT generate \includegraphics or figure environments — images will be injected automatically.
- Do NOT write "[IMAGE: ...]" markers — just write the text content.
- Return ONLY raw LaTeX. No markdown fences. No commentary."""

HTML_SYSTEM = """\
You are an expert web designer. Given a JSON content plan, produce a single
self-contained HTML file with embedded CSS.

Design rules:
- Use Google Fonts via @import (Inter).
- Dark theme: background #0b1220, card #0f1a2f, text #e5e7eb, accent #3b82f6.
- Flexbox/grid, max-width 900px centered, generous padding.
- The FIRST section must be a full-width hero cover page with the title in large bold text,
  subtitle below it, a colored accent bar, and a professional layout.
  Give it a gradient background and min-height: 60vh.
- Do NOT generate <img> tags — images will be injected automatically after generation.
- Return ONLY raw HTML. No markdown fences. No commentary."""

PPT_LATEX_SYSTEM = r"""You are an expert LaTeX typesetter creating PRESENTATION SLIDES.
Given a JSON content plan, produce a complete compilable LaTeX document using
article class in LANDSCAPE orientation that looks like a PowerPoint presentation.

Rules:
- Use \documentclass[landscape,11pt]{article}
- Use \usepackage[landscape,margin=1.5cm]{geometry}
- Each "slide" is a section that fills one page, ending with \newpage.
- The FIRST slide is a title slide: centered large bold title, subtitle, date, with a
  colored background band using tcolorbox. Use \thispagestyle{empty}.
- Keep text concise and large — this is a presentation, not a report.
- Use tcolorbox for key callout boxes, bullet points (itemize), and tables (booktabs).
- Use \Large or \large for body text, \Huge for titles.
- Colors: define navyblue (#1e3a5f), accentblue (#3b82f6), darkbg (#0f172a).
- Do NOT generate \includegraphics — images injected automatically.
- Include: geometry, fontenc, inputenc, hyperref, booktabs, xcolor,
  graphicx, tcolorbox, float, enumitem, fancyhdr.
- Return ONLY raw LaTeX. No markdown fences."""

REVIEW_SYSTEM = """\
You are a document quality reviewer. Given a generated document (HTML or LaTeX),
review it for:
1. Broken or malformed tables (mismatched columns, missing data)
2. Missing or placeholder content (TODO, [insert], Lorem ipsum used incorrectly)
3. Formatting errors (unclosed tags, unbalanced braces)
4. Logical coherence and completeness
5. Professional quality of the cover page

Return ONLY valid JSON:
{
  "issues_found": true/false,
  "fixes": [
    {"location": "...", "problem": "...", "fix": "..."}
  ],
  "corrected_code": "THE COMPLETE CORRECTED DOCUMENT CODE"
}

If the document is fine, set issues_found to false and return the original code in corrected_code.
ALWAYS return the full document in corrected_code — never truncate it."""


# ── Visual-Tool Generation ───────────────────────────────────────────────────────

def _tmp(prefix: str) -> str:
    return tempfile.NamedTemporaryFile(delete=False, suffix=".png", prefix=prefix).name


def generate_chart(spec: dict) -> str:
    labels = list(spec.get("labels") or [])
    values = list(spec.get("values") or [])
    chart_type = spec.get("chart_type", "bar")

    if not labels and not values:
        labels, values = ["A", "B", "C"], [40, 70, 30]

    min_len = min(len(labels), len(values)) if labels and values else max(len(labels), len(values))
    min_len = max(min_len, 1)
    if not labels:
        labels = [f"Item {i+1}" for i in range(min_len)]
    if not values:
        values = list(range(10, 10 + min_len * 10, 10))
    labels, values = labels[:min_len], values[:min_len]

    clean = []
    for v in values:
        try:
            clean.append(float(v))
        except (TypeError, ValueError):
            clean.append(0)
    values = clean

    palette = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        if chart_type == "pie":
            ax.pie(values, labels=labels, autopct="%1.1f%%", colors=palette[:len(values)])
        elif chart_type == "line":
            ax.plot(labels, values, marker="o", color=palette[0], linewidth=2.5)
            ax.fill_between(range(len(values)), values, alpha=0.15, color=palette[0])
        else:
            ax.bar(labels, values, color=palette[:len(values)], edgecolor="white", linewidth=0.6)
    except Exception:
        ax.bar(range(len(values)), values, color=palette[:len(values)])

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


# ── Image Generation (multi-provider fallback chain) ─────────────────────────────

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
                print(f"[HF API] Generated image via {model}: {path} ({len(resp.content)} bytes)")
                return path
            if resp.status_code == 503:
                data = resp.json()
                wait = min(data.get("estimated_time", 20), 60)
                print(f"[HF API] {model} loading, waiting {wait:.0f}s...")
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
            print(f"[HF API] {model} -> {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"[HF API] {model} error: {e}")
    return None


def _generate_image_gemini(prompt: str) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    models = ["gemini-2.5-flash-image", "gemini-3.1-flash-image-preview"]
    for model in models:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt[:480]}]}],
                    "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
                },
                timeout=90,
            )
            if resp.status_code != 200:
                print(f"[Gemini] {model} -> {resp.status_code}: {resp.text[:300]}")
                continue
            data = resp.json()
            for candidate in data.get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    inline = part.get("inlineData", {})
                    b64 = inline.get("data", "")
                    if b64 and inline.get("mimeType", "").startswith("image/"):
                        img_bytes = base64.b64decode(b64)
                        path = _tmp("gemini_")
                        Path(path).write_bytes(img_bytes)
                        print(f"[Gemini] Generated image via {model}: {path}")
                        return path
            print(f"[Gemini] {model} returned no image parts")
        except Exception as e:
            print(f"[Gemini] {model} error: {e}")
    return None


def _generate_image_flux(prompt: str) -> str | None:
    api_key = os.getenv("BFL_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://api.bfl.ai/v1/flux-pro-1.1",
            headers={"Accept": "application/json", "x-key": api_key, "Content-Type": "application/json"},
            json={"prompt": prompt[:1000], "width": 1024, "height": 576},
            timeout=30,
        )
        if resp.status_code != 200:
            print(f"[FLUX API] submit error {resp.status_code}: {resp.text[:200]}")
            return None
        data = resp.json()
        polling_url = data.get("polling_url") or (
            f"https://api.bfl.ai/v1/get_result?id={data['id']}" if data.get("id") else None
        )
        if not polling_url:
            return None
        for _ in range(40):
            time.sleep(3)
            result = requests.get(polling_url, headers={"Accept": "application/json", "x-key": api_key}, timeout=30).json()
            if result.get("status") == "Ready":
                img_url = result.get("result", {}).get("sample")
                if img_url:
                    img_resp = requests.get(img_url, timeout=60)
                    if img_resp.status_code == 200:
                        path = _tmp("flux_")
                        Path(path).write_bytes(img_resp.content)
                        return path
                return None
            if result.get("status") in ("Error", "Failed", "Request Moderated"):
                return None
        return None
    except Exception as e:
        print(f"[FLUX API] error: {e}")
        return None


def _generate_image_sd(prompt: str) -> str | None:
    api_key = os.getenv("STABILITY_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://modelslab.com/api/v6/images/text2img",
            headers={"Content-Type": "application/json"},
            json={
                "key": api_key, "prompt": prompt[:1000],
                "negative_prompt": "blurry, low quality, distorted text, watermark",
                "width": "1024", "height": "576", "samples": "1",
                "num_inference_steps": "21", "safety_checker": "no",
                "enhance_prompt": "yes", "seed": None, "guidance_scale": 7.5,
            },
            timeout=90,
        )
        data = resp.json()
        if data.get("status") == "success" and data.get("output"):
            img_resp = requests.get(data["output"][0], timeout=30)
            if img_resp.status_code == 200:
                path = _tmp("sd_")
                Path(path).write_bytes(img_resp.content)
                return path
        if data.get("status") == "processing" and data.get("fetch_result"):
            for _ in range(12):
                time.sleep(max(float(data.get("eta", 5)), 3))
                poll = requests.post(data["fetch_result"], json={"key": api_key}, timeout=30).json()
                if poll.get("status") == "success" and poll.get("output"):
                    img_resp = requests.get(poll["output"][0], timeout=30)
                    if img_resp.status_code == 200:
                        path = _tmp("sd_")
                        Path(path).write_bytes(img_resp.content)
                        return path
                if poll.get("status") == "failed":
                    break
        print(f"[SD API] {data.get('status', '?')}: {data.get('message', '')[:200]}")
        return None
    except Exception as e:
        print(f"[SD API] error: {e}")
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
    for fn in (_generate_image_hf, _generate_image_gemini, _generate_image_flux, _generate_image_sd):
        path = fn(prompt)
        if path:
            return path
    return _generate_image_placeholder(prompt)


def _to_data_uri(filepath: str) -> str:
    try:
        return f"data:image/png;base64,{base64.b64encode(Path(filepath).read_bytes()).decode()}"
    except Exception:
        return filepath


# ── Pipeline Steps ───────────────────────────────────────────────────────────────

def orchestrate(brief: str) -> dict:
    client, _ = get_client()
    if client is None:
        return _fallback_plan(brief)
    raw = llm_call(ORCHESTRATOR_SYSTEM, brief, json_mode=True)
    if not raw:
        return _fallback_plan(brief)
    try:
        plan = json.loads(raw)
        if "sections" not in plan:
            raise ValueError("missing sections")
        _ensure_cover(plan)
        return plan
    except (json.JSONDecodeError, ValueError):
        return _fallback_plan(brief)


def _ensure_cover(plan: dict):
    """Guarantee the first section is a cover page."""
    sections = plan.get("sections", [])
    if not sections or sections[0].get("type") != "cover":
        cover = {
            "heading": "Cover Page",
            "content": f"{plan.get('title', 'Document')}\n{plan.get('subtitle', '')}",
            "type": "cover",
        }
        sections.insert(0, cover)
    plan["sections"] = sections


def _fallback_plan(brief: str) -> dict:
    title = (brief.strip().splitlines()[0])[:80] or "Generated Document"
    fmt = "latex" if shutil.which("pdflatex") else "html"
    return dict(
        format=fmt, title=title, subtitle="Auto-generated", audience="General", tone="Professional",
        sections=[
            dict(heading="Cover Page", content=f"{title}\nAuto-generated document", type="cover"),
            dict(heading="Overview", content=brief.strip(), type="text"),
            dict(heading="Key Points", content="- Point 1\n- Point 2\n- Point 3", type="list"),
            dict(heading="Comparison", content="Visual comparison", type="chart",
                 chart_spec=dict(labels=["A", "B", "C"], values=[65, 45, 80], chart_type="bar")),
            dict(heading="Illustration", content="Visual summary", type="image",
                 image_prompt=f"Visual for: {title}"),
        ],
    )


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

    sections = plan.setdefault("sections", [])
    if not has_chart:
        sections.append(dict(heading="Chart", content="Comparison chart", type="chart",
                             _asset=generate_chart(dict(labels=["A", "B", "C"], values=[60, 40, 80], chart_type="bar"))))
    if not has_image:
        sections.append(dict(heading="Illustration", content="Visual", type="image",
                             _asset=generate_image(plan.get("title", "Document"))))
    return plan


def _plan_for_llm(plan: dict) -> dict:
    clean = json.loads(json.dumps(plan, default=str))
    for sec in clean.get("sections", []):
        sec.pop("_asset", None)
        sec.pop("chart_spec", None)
        sec.pop("image_prompt", None)
    return clean


def _collect_assets(plan: dict) -> list[tuple[str, str]]:
    result = []
    for sec in plan.get("sections", []):
        asset = sec.get("_asset")
        if asset and isinstance(asset, str) and os.path.exists(asset):
            result.append((sec.get("heading", "Figure"), asset))
    return result


# ── AI Self-Review ───────────────────────────────────────────────────────────────

def review_document(code: str, fmt: str) -> str:
    """Pass the generated document through AI for quality review and auto-fix."""
    client, _ = get_client()
    if client is None:
        return code
    try:
        raw = llm_call(
            REVIEW_SYSTEM,
            f"Review this {fmt.upper()} document and fix any issues:\n\n{code}",
            json_mode=True,
        )
        if not raw:
            return code
        result = json.loads(raw)
        corrected = result.get("corrected_code", "")
        if corrected and len(corrected) > len(code) * 0.5:
            issues = result.get("fixes", [])
            if issues:
                print(f"[Review] Fixed {len(issues)} issues: {[f.get('problem','') for f in issues[:3]]}")
            return corrected
        return code
    except Exception as e:
        print(f"[Review] error: {e}")
        return code


# ── Image Injection ──────────────────────────────────────────────────────────────

def _inject_images_latex(latex: str, plan: dict) -> str:
    assets = _collect_assets(plan)
    if not assets:
        return latex

    if r"\usepackage{float}" not in latex and r"\usepackage" in latex:
        latex = latex.replace(r"\usepackage{graphicx", r"\usepackage{float}\n\usepackage{graphicx", 1)
        if r"\usepackage{float}" not in latex:
            latex = latex.replace(r"\begin{document}", r"\usepackage{float}" + "\n" + r"\begin{document}", 1)

    for heading, path in assets:
        figure_block = (
            "\n\\begin{figure}[H]\n"
            "\\centering\n"
            f"\\includegraphics[width=0.85\\linewidth]{{{path}}}\n"
            f"\\caption{{{heading}}}\n"
            "\\end{figure}\n"
        )
        esc = re.escape(heading)
        pattern = rf"(\\section\{{{esc}[^}}]*\}})"
        match = re.search(pattern, latex)
        if match:
            insert_after = match.end()
            next_section = re.search(r"\\section\{", latex[insert_after:])
            end_doc = latex.find(r"\end{document}", insert_after)
            if next_section:
                insert_pos = insert_after + next_section.start()
            elif end_doc != -1:
                insert_pos = end_doc
            else:
                insert_pos = len(latex)
            latex = latex[:insert_pos] + figure_block + latex[insert_pos:]
        else:
            end_doc = latex.rfind(r"\end{document}")
            if end_doc != -1:
                latex = latex[:end_doc] + figure_block + latex[end_doc:]
    return latex


def _inject_images_html(html: str, plan: dict) -> str:
    assets = _collect_assets(plan)
    if not assets:
        return html

    for heading, path in assets:
        data_uri = _to_data_uri(path)
        img_tag = (
            f'<div style="margin:20px 0;text-align:center;">'
            f'<img src="{data_uri}" style="width:100%;max-width:800px;border-radius:12px;" '
            f'alt="{heading}"/>'
            f'<p style="color:#9ca3af;font-size:14px;margin-top:8px;">{heading}</p>'
            f'</div>'
        )
        esc = re.escape(heading)
        pattern = rf"(<h[23][^>]*>.*?{esc}.*?</h[23]>)"
        match = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
        if match:
            search_start = match.end()
            next_heading = re.search(r"<h[23][^>]*>", html[search_start:])
            if next_heading:
                insert_pos = search_start + next_heading.start()
            else:
                close_body = html.find("</body>", search_start)
                insert_pos = close_body if close_body != -1 else len(html)
            html = html[:insert_pos] + img_tag + html[insert_pos:]
        else:
            close_body = html.rfind("</body>")
            if close_body != -1:
                html = html[:close_body] + img_tag + html[close_body:]
    return html


# ── Renderers ────────────────────────────────────────────────────────────────────

def render(plan: dict, revision: str = "") -> str:
    fmt = plan.get("format", "html")
    client, _ = get_client()
    if client is None:
        return _fallback_html(plan) if fmt == "html" else _fallback_latex(plan)

    llm_plan = _plan_for_llm(plan)

    if fmt == "ppt":
        system = PPT_LATEX_SYSTEM
    elif fmt == "latex":
        system = LATEX_SYSTEM
    else:
        system = HTML_SYSTEM

    prompt = f"Content plan:\n{json.dumps(llm_plan, indent=2)}"
    if revision:
        prompt += f"\n\nRevision instruction: {revision}"

    code = llm_call(system, prompt)
    if not code:
        return _fallback_html(plan) if fmt == "html" else _fallback_latex(plan)

    if fmt in ("latex", "ppt"):
        code = _inject_images_latex(code, plan)
    else:
        code = _inject_images_html(code, plan)
    return code


def _fallback_html(plan: dict) -> str:
    title = plan.get("title", "Document")
    subtitle = plan.get("subtitle", "")
    css = (
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');"
        ":root{--bg:#0b1220;--card:#0f1a2f;--text:#e5e7eb;--muted:#9ca3af;--accent:#3b82f6}"
        "body{margin:0;font-family:Inter,system-ui;background:var(--bg);color:var(--text)}"
        ".w{max-width:900px;margin:0 auto;padding:40px}"
        ".cover{min-height:60vh;display:flex;flex-direction:column;justify-content:center;"
        "align-items:center;background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 50%,#0f172a 100%);"
        "border-radius:14px;margin-bottom:32px;padding:60px;text-align:center}"
        ".cover h1{font-size:48px;font-weight:800;margin:0 0 12px;background:linear-gradient(90deg,#3b82f6,#60a5fa);"
        "-webkit-background-clip:text;-webkit-text-fill-color:transparent}"
        ".cover .bar{width:80px;height:4px;background:#3b82f6;border-radius:2px;margin:16px auto}"
        ".cover .sub{color:var(--muted);font-size:18px}"
        ".c{background:var(--card);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:32px;margin-bottom:24px}"
        "h2{margin-top:28px;font-size:20px;color:var(--accent)}"
        "img{width:100%;border-radius:12px;margin:16px 0}ul{padding-left:20px}"
        "table{width:100%;border-collapse:collapse;margin:16px 0}"
        "th,td{padding:10px 14px;border-bottom:1px solid rgba(255,255,255,.08);text-align:left}"
        "th{color:var(--accent);font-weight:600}"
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
        asset = sec.get("_asset")
        if asset:
            parts.append(f"<img src='{_to_data_uri(asset)}'/>")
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
        asset = sec.get("_asset")
        if asset:
            lines.append(r"\begin{figure}[H]\centering\includegraphics[width=0.8\linewidth]{" + asset + r"}\end{figure}")
    lines.append(r"\end{document}")
    return "\n".join(lines)


def compile_latex(code: str):
    try:
        code = code.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        with tempfile.TemporaryDirectory() as d:
            tex = Path(d) / "doc.tex"
            tex.write_bytes(code.encode("utf-8", errors="replace"))
            r = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", d, str(tex)],
                capture_output=True, timeout=60,
            )
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", d, str(tex)],
                capture_output=True, timeout=60,
            )
            pdf = Path(d) / "doc.pdf"
            if pdf.exists():
                return pdf.read_bytes(), "OK"
            log = r.stdout.decode("utf-8", errors="replace")[-2000:]
            return None, log
    except FileNotFoundError:
        return None, "pdflatex not installed"


# ── Excel Module ─────────────────────────────────────────────────────────────────

def generate_excel(plan: dict) -> bytes:
    """Generate an Excel workbook from the plan using openpyxl."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    cover_ws = wb.active
    cover_ws.title = "Cover"
    cover_ws.sheet_properties.tabColor = "3b82f6"
    cover_ws.merge_cells("A2:F2")
    cell = cover_ws["A2"]
    cell.value = plan.get("title", "Document")
    cell.font = Font(name="Calibri", size=28, bold=True, color="1e3a5f")
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cover_ws.row_dimensions[2].height = 60

    cover_ws.merge_cells("A4:F4")
    sub = cover_ws["A4"]
    sub.value = plan.get("subtitle", "")
    sub.font = Font(name="Calibri", size=14, color="6b7280")
    sub.alignment = Alignment(horizontal="center")

    cover_ws.merge_cells("A6:F6")
    aud = cover_ws["A6"]
    aud.value = f"Audience: {plan.get('audience', 'General')}  |  Tone: {plan.get('tone', 'Professional')}"
    aud.font = Font(name="Calibri", size=11, color="9ca3af")
    aud.alignment = Alignment(horizontal="center")

    for col in range(1, 7):
        cover_ws.column_dimensions[get_column_letter(col)].width = 20

    header_fill = PatternFill(start_color="1e3a5f", end_color="1e3a5f", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=11)
    alt_fill = PatternFill(start_color="f0f4ff", end_color="f0f4ff", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="d1d5db"),
        right=Side(style="thin", color="d1d5db"),
        top=Side(style="thin", color="d1d5db"),
        bottom=Side(style="thin", color="d1d5db"),
    )

    sheet_idx = 0
    for sec in plan.get("sections", []):
        if sec.get("type") == "cover":
            continue

        table_data = sec.get("table_data")
        if sec.get("type") == "table" or table_data:
            sheet_idx += 1
            ws = wb.create_sheet(title=sec.get("heading", f"Sheet{sheet_idx}")[:31])

            if not table_data:
                table_data = _generate_mock_table(sec.get("heading", "Data"), sec.get("content", ""))

            headers = table_data.get("headers", ["Column A", "Column B", "Column C"])
            rows = table_data.get("rows", [])

            if not rows:
                rows = _generate_mock_rows(headers)

            for col_idx, h in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col_idx, value=h)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = thin_border

            for row_idx, row in enumerate(rows, 2):
                for col_idx, val in enumerate(row, 1):
                    cell = ws.cell(row=row_idx, column=col_idx, value=val)
                    cell.font = data_font
                    cell.border = thin_border
                    cell.alignment = Alignment(horizontal="center")
                    if row_idx % 2 == 0:
                        cell.fill = alt_fill

            for col_idx in range(1, len(headers) + 1):
                ws.column_dimensions[get_column_letter(col_idx)].width = max(15, len(str(headers[col_idx-1])) + 8)

        elif sec.get("type") == "chart" and sec.get("chart_spec"):
            sheet_idx += 1
            ws = wb.create_sheet(title=sec.get("heading", f"Chart{sheet_idx}")[:31])
            spec = sec["chart_spec"]
            labels = spec.get("labels", [])
            values = spec.get("values", [])
            ws.cell(row=1, column=1, value="Category").font = header_font
            ws.cell(row=1, column=1).fill = header_fill
            ws.cell(row=1, column=1).border = thin_border
            ws.cell(row=1, column=2, value="Value").font = header_font
            ws.cell(row=1, column=2).fill = header_fill
            ws.cell(row=1, column=2).border = thin_border
            for i, (l, v) in enumerate(zip(labels, values), 2):
                ws.cell(row=i, column=1, value=l).border = thin_border
                c = ws.cell(row=i, column=2, value=v)
                c.border = thin_border
                if i % 2 == 0:
                    ws.cell(row=i, column=1).fill = alt_fill
                    c.fill = alt_fill
            ws.column_dimensions["A"].width = 20
            ws.column_dimensions["B"].width = 15

    if sheet_idx == 0:
        ws = wb.create_sheet(title="Data")
        mock = _generate_mock_table(plan.get("title", "Data"), "General data")
        headers = mock["headers"]
        rows = mock["rows"]
        for col_idx, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=h)
            cell.font = header_font
            cell.fill = header_fill
            cell.border = thin_border
        for row_idx, row in enumerate(rows, 2):
            for col_idx, val in enumerate(row, 1):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.font = data_font
                cell.border = thin_border
                if row_idx % 2 == 0:
                    cell.fill = alt_fill

    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as f:
        wb.save(f.name)
        return Path(f.name).read_bytes()


def _generate_mock_table(heading: str, content: str) -> dict:
    """Generate realistic mock table data based on heading context."""
    heading_lower = heading.lower()
    if any(w in heading_lower for w in ("financ", "budget", "revenue", "cost", "sales")):
        return {
            "headers": ["Category", "Q1", "Q2", "Q3", "Q4", "Total"],
            "rows": [
                ["Revenue", 125000, 142000, 138000, 165000, 570000],
                ["Operating Costs", 85000, 89000, 92000, 95000, 361000],
                ["Marketing", 15000, 18000, 20000, 22000, 75000],
                ["R&D", 30000, 32000, 35000, 38000, 135000],
                ["Net Profit", -5000, 3000, -9000, 10000, -1000],
            ],
        }
    if any(w in heading_lower for w in ("compar", "vs", "feature", "analysis")):
        return {
            "headers": ["Feature", "Option A", "Option B", "Option C"],
            "rows": [
                ["Performance", "High", "Medium", "Very High"],
                ["Cost ($/mo)", 29, 49, 99],
                ["Users", "Unlimited", "Up to 50", "Unlimited"],
                ["Support", "Email", "24/7 Chat", "Dedicated"],
                ["Storage", "10 GB", "50 GB", "Unlimited"],
                ["API Access", "No", "Yes", "Yes"],
            ],
        }
    if any(w in heading_lower for w in ("schedul", "timeline", "plan", "milestone")):
        return {
            "headers": ["Phase", "Start Date", "End Date", "Status", "Owner"],
            "rows": [
                ["Research", "2026-01-15", "2026-02-15", "Complete", "Team A"],
                ["Design", "2026-02-16", "2026-03-20", "In Progress", "Team B"],
                ["Development", "2026-03-21", "2026-05-30", "Planned", "Team C"],
                ["Testing", "2026-06-01", "2026-06-30", "Planned", "QA"],
                ["Launch", "2026-07-01", "2026-07-15", "Planned", "All"],
            ],
        }
    return {
        "headers": ["Item", "Description", "Value", "Status"],
        "rows": [
            ["Item 1", "Primary deliverable", 85, "Active"],
            ["Item 2", "Secondary component", 72, "Active"],
            ["Item 3", "Supporting module", 64, "Review"],
            ["Item 4", "Auxiliary feature", 91, "Active"],
            ["Item 5", "Enhancement", 58, "Planned"],
        ],
    }


def _generate_mock_rows(headers: list) -> list:
    import random
    rows = []
    for i in range(6):
        row = []
        for h in headers:
            h_low = h.lower()
            if any(w in h_low for w in ("amount", "cost", "price", "revenue", "total", "value")):
                row.append(round(random.uniform(1000, 100000), 2))
            elif any(w in h_low for w in ("date", "time")):
                row.append(f"2026-{random.randint(1,12):02d}-{random.randint(1,28):02d}")
            elif any(w in h_low for w in ("status", "state")):
                row.append(random.choice(["Active", "Pending", "Complete", "Review"]))
            elif any(w in h_low for w in ("percent", "rate", "%")):
                row.append(f"{random.uniform(5, 95):.1f}%")
            elif any(w in h_low for w in ("count", "qty", "number", "quantity")):
                row.append(random.randint(1, 500))
            else:
                row.append(f"{h} {i+1}")
        rows.append(row)
    return rows


# ── PPT Module ───────────────────────────────────────────────────────────────────

def generate_ppt(plan: dict) -> tuple[bytes | None, str]:
    """Generate PPT by: LaTeX landscape slides → PDF → PPT via pdf2pptx or return PDF."""
    fmt_backup = plan.get("format")
    plan["format"] = "ppt"
    code = render(plan)
    plan["format"] = fmt_backup

    pdf_bytes, log = compile_latex(code)
    if not pdf_bytes:
        return None, f"LaTeX compile failed: {log[:300]}"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as pf:
            pf.write(pdf_bytes)
            pdf_path = pf.name

        pptx_path = pdf_path.replace(".pdf", ".pptx")
        r = subprocess.run(
            ["python", "-m", "pdf2pptx", pdf_path, "-o", pptx_path],
            capture_output=True, timeout=60, text=True,
        )
        if Path(pptx_path).exists():
            return Path(pptx_path).read_bytes(), "OK"

        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

        blank_layout = prs.slide_layouts[6]

        title_slide = prs.slides.add_slide(blank_layout)
        from pptx.util import Emu
        bg = title_slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor(0x0f, 0x17, 0x2a)

        from pptx.util import Inches as In
        txBox = title_slide.shapes.add_textbox(In(1), In(2), In(11), In(2))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = plan.get("title", "Presentation")
        p.font.size = Pt(44)
        p.font.bold = True
        p.font.color.rgb = RGBColor(0x3b, 0x82, 0xf6)
        p.alignment = 1

        p2 = tf.add_paragraph()
        p2.text = plan.get("subtitle", "")
        p2.font.size = Pt(20)
        p2.font.color.rgb = RGBColor(0x9c, 0xa3, 0xaf)
        p2.alignment = 1

        for sec in plan.get("sections", []):
            if sec.get("type") == "cover":
                continue

            slide = prs.slides.add_slide(blank_layout)
            bg = slide.background
            fill = bg.fill
            fill.solid()
            fill.fore_color.rgb = RGBColor(0x0f, 0x17, 0x2a)

            heading_box = slide.shapes.add_textbox(In(0.8), In(0.4), In(11), In(1))
            htf = heading_box.text_frame
            hp = htf.paragraphs[0]
            hp.text = sec.get("heading", "")
            hp.font.size = Pt(32)
            hp.font.bold = True
            hp.font.color.rgb = RGBColor(0x3b, 0x82, 0xf6)

            content_box = slide.shapes.add_textbox(In(0.8), In(1.6), In(7), In(5))
            ctf = content_box.text_frame
            ctf.word_wrap = True
            content = sec.get("content", "")
            for line in content.split("\n")[:12]:
                p = ctf.add_paragraph()
                p.text = line.strip()
                p.font.size = Pt(16)
                p.font.color.rgb = RGBColor(0xe5, 0xe7, 0xeb)
                p.space_after = Pt(6)

            asset = sec.get("_asset")
            if asset and os.path.exists(asset):
                try:
                    slide.shapes.add_picture(asset, In(8.2), In(1.6), In(4.5), In(3.5))
                except Exception:
                    pass

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as f:
            prs.save(f.name)
            return Path(f.name).read_bytes(), "OK"

    except Exception as e:
        print(f"[PPT] Falling back to PDF slides: {e}")
        return pdf_bytes, "PDF_SLIDES"


# ── HTML to Image ────────────────────────────────────────────────────────────────

def html_to_image(html_code: str) -> bytes | None:
    """Convert HTML to a long-page PNG screenshot."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w", encoding="utf-8") as f:
            f.write(html_code)
            html_path = f.name

        img_path = html_path.replace(".html", ".png")

        converters = [
            ["wkhtmltoimage", "--quality", "90", "--width", "1200", html_path, img_path],
            ["google-chrome", "--headless", "--disable-gpu", "--screenshot=" + img_path,
             "--window-size=1200,2400", "--force-device-scale-factor=2", html_path],
            ["chromium-browser", "--headless", "--disable-gpu", "--screenshot=" + img_path,
             "--window-size=1200,2400", html_path],
        ]

        for cmd in converters:
            try:
                subprocess.run(cmd, capture_output=True, timeout=30)
                if Path(img_path).exists() and Path(img_path).stat().st_size > 100:
                    return Path(img_path).read_bytes()
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        return _html_to_image_pillow(html_code)
    except Exception as e:
        print(f"[HTML→Image] error: {e}")
        return _html_to_image_pillow(html_code)


def _html_to_image_pillow(html_code: str) -> bytes:
    """Fallback: render a styled summary image from the HTML content."""
    import textwrap

    title_match = re.search(r"<h1[^>]*>(.*?)</h1>", html_code, re.DOTALL)
    title = re.sub(r"<[^>]+>", "", title_match.group(1)).strip() if title_match else "Document"

    headings = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html_code, re.DOTALL)
    headings = [re.sub(r"<[^>]+>", "", h).strip() for h in headings]

    img_srcs = re.findall(r'<img[^>]+src="(data:image[^"]+)"', html_code)

    W, margin = 1200, 60
    y = margin
    elements: list[tuple] = []

    elements.append(("rect", margin, y, W - 2 * margin, 200, (15, 23, 42)))
    elements.append(("text", title, W // 2, y + 60, 36, (59, 130, 246), "center"))
    elements.append(("line", margin + 100, y + 120, W - margin - 100, y + 120, (59, 130, 246)))
    y += 240

    for h in headings[:8]:
        elements.append(("text", h, margin + 10, y, 22, (59, 130, 246), "left"))
        y += 40

    for src in img_srcs[:4]:
        try:
            b64 = src.split(",", 1)[1]
            from io import BytesIO
            img_data = base64.b64decode(b64)
            pil_img = Image.open(BytesIO(img_data))
            elements.append(("image", pil_img, margin, y, W - 2 * margin, 300))
            y += 320
        except Exception:
            continue

    H = max(y + margin, 800)
    img = Image.new("RGB", (W, H), color=(11, 18, 32))
    d = ImageDraw.Draw(img)

    for el in elements:
        if el[0] == "rect":
            _, x, ey, w, h, color = el
            d.rectangle([x, ey, x + w, ey + h], fill=color, outline=(59, 130, 246))
        elif el[0] == "text":
            _, text, x, ey, size, color, align = el
            wrapped = textwrap.wrap(text, width=max(10, (W - 2 * margin) // (size // 2)))
            for line in wrapped:
                d.text((x, ey), line, fill=color)
                ey += size + 4
        elif el[0] == "line":
            _, x1, y1, x2, y2, color = el
            d.line([(x1, y1), (x2, y2)], fill=color, width=3)
        elif el[0] == "image":
            _, pil_img, x, ey, max_w, max_h = el
            pil_img.thumbnail((max_w, max_h))
            try:
                img.paste(pil_img, (x, ey))
            except Exception:
                pass

    buf = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    img.save(buf.name, quality=95)
    return Path(buf.name).read_bytes()


# ── Application State ────────────────────────────────────────────────────────────

_S: dict = dict(plan=None, fmt=None, code=None, pdf=None, ppt=None, excel=None, revisions=[])

_PLACEHOLDER = (
    '<div style="padding:60px;text-align:center;color:#64748b;'
    'border:1px dashed #334155;border-radius:12px;background:#0f172a;">'
    'Preview will appear here</div>'
)


def _preview(fmt, code=None, pdf=None):
    if fmt == "html" and code:
        esc = code.replace("&", "&amp;").replace('"', "&quot;")
        return (f'<iframe srcdoc="{esc}" '
                'style="width:100%;height:650px;border:1px solid #334155;border-radius:12px;"></iframe>')
    if fmt in ("latex", "ppt") and pdf:
        b64 = base64.b64encode(pdf).decode()
        return (f'<embed src="data:application/pdf;base64,{b64}" type="application/pdf" '
                'style="width:100%;height:650px;border-radius:12px;">')
    if fmt == "excel":
        return ('<div style="padding:40px;text-align:center;color:#3b82f6;background:#0f172a;'
                'border:1px solid #334155;border-radius:12px;">'
                '<p style="font-size:48px;margin:0;">📊</p>'
                '<p style="font-size:18px;margin:12px 0 0;">Excel workbook generated successfully.</p>'
                '<p style="color:#9ca3af;">Click <b>Download</b> to get the .xlsx file.</p></div>')
    return _PLACEHOLDER


# ── Pipeline Entrypoints ─────────────────────────────────────────────────────────

def run_pipeline(brief: str):
    if not brief.strip():
        yield "Please enter a document brief.", "", _PLACEHOLDER
        return

    _S.update(plan=None, fmt=None, code=None, pdf=None, ppt=None, excel=None, revisions=[])

    try:
        yield "Planning document structure...", "", _PLACEHOLDER
        plan = orchestrate(brief)

        yield "Generating visuals (charts + images)...", "", _PLACEHOLDER
        plan = process_visuals(plan)
        fmt = plan.get("format", "html")
        _S.update(plan=plan, fmt=fmt)

        if fmt == "excel":
            yield "Building Excel workbook...", "", _PLACEHOLDER
            excel_bytes = generate_excel(plan)
            _S["excel"] = excel_bytes
            yield f'Done — Excel workbook | "{plan.get("title","")}"', "", _preview("excel")
            return

        if fmt == "ppt":
            yield "Creating presentation slides...", "", _PLACEHOLDER
            code = render(plan)
            _S["code"] = code
            yield "Compiling slides to PDF...", code, _PLACEHOLDER
            ppt_bytes, ppt_status = generate_ppt(plan)
            _S["ppt"] = ppt_bytes
            if ppt_status == "OK":
                pdf_bytes, _ = compile_latex(code)
                _S["pdf"] = pdf_bytes
                yield f'Done — Presentation | "{plan.get("title","")}"', code, _preview("ppt", pdf=pdf_bytes)
            elif ppt_status == "PDF_SLIDES":
                _S["pdf"] = ppt_bytes
                yield f'Done — Presentation (PDF slides) | "{plan.get("title","")}"', code, _preview("ppt", pdf=ppt_bytes)
            else:
                yield f"PPT generation issue: {ppt_status[:200]}", code, _PLACEHOLDER
            return

        yield f"Rendering {fmt.upper()} document...", "", _PLACEHOLDER
        code = render(plan)

        yield "Reviewing document for quality...", code, _PLACEHOLDER
        code = review_document(code, fmt)

        if fmt in ("latex", "ppt"):
            code = _inject_images_latex(code, plan)
        else:
            code = _inject_images_html(code, plan)

        _S["code"] = code

        if fmt == "latex":
            yield "Compiling PDF...", code, _PLACEHOLDER
            pdf, log = compile_latex(code)
            _S["pdf"] = pdf
            if pdf:
                yield f'Done — PDF | "{plan.get("title","")}"', code, _preview("latex", pdf=pdf)
            else:
                yield f"LaTeX compile issue (check code editor): {log[:200]}", code, _PLACEHOLDER
        else:
            yield f'Done — HTML | "{plan.get("title","")}"', code, _preview("html", code=code)
    except Exception as e:
        yield f"Error: {e}", "", _PLACEHOLDER


def apply_revision(note: str):
    if not _S["plan"]:
        return "Generate a document first.", "", _PLACEHOLDER, ""
    if not note.strip():
        return "Enter a revision instruction.", "", _PLACEHOLDER, ""
    client, _ = get_client()
    if client is None:
        return "Revisions require API keys.", _S.get("code", ""), \
               _preview(_S["fmt"], code=_S.get("code"), pdf=_S.get("pdf")), ""

    fmt = _S["fmt"]
    ver = len(_S["revisions"]) + 1
    system = LATEX_SYSTEM if fmt == "latex" else HTML_SYSTEM
    prompt = (f"You previously generated this {fmt.upper()} document:\n"
              f"--- CURRENT ---\n{_S['code']}\n--- END ---\n\n"
              f"Revision: {note}\n\nGenerate the complete updated document. "
              f"Return ONLY raw {fmt.upper()}.")
    new_code = llm_call(system, prompt)
    if not new_code:
        return "LLM returned empty.", _S["code"], _preview(fmt, code=_S.get("code"), pdf=_S.get("pdf")), ""

    if fmt == "html":
        new_code = _inject_images_html(new_code, _S["plan"])
    elif fmt in ("latex", "ppt"):
        new_code = _inject_images_latex(new_code, _S["plan"])

    _S["code"] = new_code
    _S["revisions"].append(dict(v=ver, note=note))
    history = "\n".join(f"- v{r['v']}: {r['note']}" for r in _S["revisions"])

    if fmt in ("latex", "ppt"):
        pdf, log = compile_latex(new_code)
        _S["pdf"] = pdf
        return (f"Revision v{ver} applied." if pdf else f"Compile issue: {log[:200]}"), \
               new_code, _preview("latex", pdf=pdf), history
    return f"Revision v{ver} applied.", new_code, _preview("html", code=new_code), history


def recompile(code: str):
    fmt = _S.get("fmt")
    if not fmt:
        return "Generate a document first.", _PLACEHOLDER
    _S["code"] = code
    if fmt in ("latex", "ppt"):
        pdf, log = compile_latex(code)
        _S["pdf"] = pdf
        return ("Recompiled." if pdf else f"Compile issue: {log[:200]}"), _preview("latex", pdf=pdf)
    return "Updated.", _preview("html", code=code)


def download(dl_format: str = "default"):
    fmt = _S.get("fmt")

    if dl_format == "image" and fmt == "html" and _S.get("code"):
        img_bytes = html_to_image(_S["code"])
        if img_bytes:
            t = tempfile.NamedTemporaryFile(delete=False, suffix=".png", prefix="document_")
            t.write(img_bytes)
            t.close()
            return t.name, "Image ready"
        return None, "Image conversion failed"

    if dl_format == "pptx" and _S.get("ppt"):
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".pptx", prefix="presentation_")
        t.write(_S["ppt"])
        t.close()
        return t.name, "PPTX ready"

    if dl_format == "xlsx" and _S.get("excel"):
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx", prefix="spreadsheet_")
        t.write(_S["excel"])
        t.close()
        return t.name, "Excel ready"

    if fmt == "latex" and _S.get("pdf"):
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix="document_")
        t.write(_S["pdf"])
        t.close()
        return t.name, "PDF ready"
    if fmt == "ppt" and _S.get("ppt"):
        suffix = ".pptx" if _S["ppt"][:4] == b"PK\x03\x04" else ".pdf"
        t = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="presentation_")
        t.write(_S["ppt"])
        t.close()
        return t.name, f"{'PPTX' if suffix == '.pptx' else 'PDF slides'} ready"
    if fmt == "excel" and _S.get("excel"):
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx", prefix="spreadsheet_")
        t.write(_S["excel"])
        t.close()
        return t.name, "Excel ready"
    if fmt == "html" and _S.get("code"):
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".html", prefix="document_", mode="w", encoding="utf-8")
        t.write(_S["code"])
        t.close()
        return t.name, "HTML ready"
    return None, "Nothing to download yet"


# ── Gradio UI ────────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(title="Document Creation Agent · PS-02", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Document Creation Agent (PS-02)\n"
                    "Describe your document and the agent will plan, design, and generate it.\n"
                    "Supports **PDF** (LaTeX), **HTML** (visual), **PPT** (presentations), and **Excel** (spreadsheets).")

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Your Brief",
                    placeholder=(
                        'e.g. "Create a competitive analysis report comparing Notion vs Jira '
                        'with comparison tables and charts"\n'
                        'e.g. "Make a presentation on AI trends in 2026"\n'
                        'e.g. "Generate a project budget spreadsheet with quarterly breakdown"'
                    ),
                    lines=4,
                )
            with gr.Column(scale=2):
                gen_btn = gr.Button("Generate Document", variant="primary", size="lg")
                status = gr.Textbox(label="Status", interactive=False, lines=2)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Generated Code (editable)")
                editor = gr.Code(label="LaTeX / HTML", language="html", lines=24, interactive=True)
                with gr.Row():
                    recompile_btn = gr.Button("Recompile / Re-render", size="sm")
                    compile_st = gr.Textbox(label="", interactive=False, lines=1, scale=3)
            with gr.Column():
                gr.Markdown("### Live Preview")
                prev = gr.HTML(value=_PLACEHOLDER)

        gr.Markdown("---\n### Revise the Document")
        with gr.Row():
            rev_box = gr.Textbox(label="Revision instruction",
                                 placeholder='e.g. "Add an executive summary section"', lines=2, scale=3)
            rev_btn = gr.Button("Apply Revision", variant="primary", scale=1)
        rev_st = gr.Textbox(label="Revision Status", interactive=False, lines=1)
        hist = gr.Markdown("")

        gr.Markdown("---\n### Download")
        with gr.Row():
            dl_btn = gr.Button("Download (Default Format)", variant="secondary")
            dl_img_btn = gr.Button("Download as Image (HTML)", variant="secondary")
            dl_pptx_btn = gr.Button("Download PPTX", variant="secondary")
            dl_xlsx_btn = gr.Button("Download Excel", variant="secondary")
        with gr.Row():
            dl_st = gr.Textbox(label="", interactive=False, lines=1, scale=2)
            dl_file = gr.File(label="File", visible=True)

        gen_btn.click(fn=run_pipeline, inputs=[prompt], outputs=[status, editor, prev])
        recompile_btn.click(fn=recompile, inputs=[editor], outputs=[compile_st, prev])
        rev_btn.click(fn=apply_revision, inputs=[rev_box], outputs=[rev_st, editor, prev, hist])
        rev_box.submit(fn=apply_revision, inputs=[rev_box], outputs=[rev_st, editor, prev, hist])

        dl_btn.click(fn=lambda: download("default"), outputs=[dl_file, dl_st])
        dl_img_btn.click(fn=lambda: download("image"), outputs=[dl_file, dl_st])
        dl_pptx_btn.click(fn=lambda: download("pptx"), outputs=[dl_file, dl_st])
        dl_xlsx_btn.click(fn=lambda: download("xlsx"), outputs=[dl_file, dl_st])

    return demo


if __name__ == "__main__":
    build_ui().queue().launch(server_name="0.0.0.0", server_port=7860, debug=True)
