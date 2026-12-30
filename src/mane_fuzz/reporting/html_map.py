"""Standalone interactive MorphoGen / MANE Fuzz Behavioral Novelty Explorer & Bug Workbench."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from mane_fuzz.models import STRATEGY_DIMS, RunSummary
from mane_fuzz.reporting.github_issues import extract_deduplicated_issues

_EMBLEM_PATH = Path(__file__).parent / "assets" / "morphogen_mark.jpg"


def _load_emblem_data_uri() -> str:
    if not _EMBLEM_PATH.exists():
        return ""
    raw = _EMBLEM_PATH.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _safe_json_for_script(payload: dict) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html_failure_map(summary: RunSummary) -> str:
    """Render a self-contained Bug-Inbox-First + Behavioral Novelty Explorer HTML workbench."""
    payload = summary.model_dump(mode="json")
    payload["strategy_dims"] = list(STRATEGY_DIMS)
    dedup_issues = extract_deduplicated_issues(summary, include_flaky=True)
    payload["dedup_issues"] = [
        {
            "fingerprint": i.fingerprint,
            "title": i.title,
            "body": i.body,
            "labels": i.labels,
            "severity": i.severity,
            "stability_label": i.stability_label,
            "broken_invariants": i.broken_invariants,
            "session_count": i.session_count,
            "genome_id": i.genome_id,
            "turns": i.turns,
            "discovery_mode": i.discovery_mode,
        }
        for i in dedup_issues
    ]
    embedded_json = _safe_json_for_script(payload)
    emblem_uri = _load_emblem_data_uri()
    emblem_html = (
        f'<img class="brand-emblem" src="{emblem_uri}" alt="MorphoGen emblem" />'
        if emblem_uri
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MorphoGen · MANE Fuzz — Behavioral Novelty Explorer ({summary.run_id})</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
<style>
  :root {{
    --bg: #050507;
    --bg-elev: #0b0d12;
    --panel: #0e1017;
    --panel-2: #141721;
    --panel-3: #1a1e2b;
    --border: rgba(207, 214, 227, 0.09);
    --border-strong: rgba(207, 214, 227, 0.16);
    --gold-border: rgba(245, 196, 81, 0.30);
    --gold-border-strong: rgba(245, 196, 81, 0.60);
    --text: #e8ecf4;
    --platinum: #d4dce8;
    --muted: #8892a6;
    --dim: #5d667a;
    --gold: #f5c451;
    --gold-bright: #ffe599;
    --gold-deep: #a97b24;
    --gold-bg: rgba(245, 196, 81, 0.11);
    --red: #f05252;
    --red-bright: #fda4af;
    --red-bg: rgba(240, 82, 82, 0.13);
    --orange: #f59e0b;
    --orange-bg: rgba(245, 158, 11, 0.13);
    --silver-bg: rgba(212, 220, 232, 0.08);
    --green: #34d399;
    --green-bg: rgba(52, 211, 153, 0.11);
    --font-display: "Space Grotesk", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
  }}
  ::-webkit-scrollbar {{ width: 7px; height: 7px; }}
  ::-webkit-scrollbar-track {{ background: #08090d; }}
  ::-webkit-scrollbar-thumb {{ background: #232837; border-radius: 99px; }}
  ::-webkit-scrollbar-thumb:hover {{ background: #363d52; }}

  /* Top Command Header */
  header {{
    position: relative;
    padding: 18px 28px 20px 28px;
    border-bottom: 1px solid var(--border);
    background:
      radial-gradient(ellipse 42% 110% at 14% -10%, rgba(245, 196, 81, 0.11) 0%, transparent 72%),
      radial-gradient(ellipse 35% 90% at 88% -20%, rgba(212, 220, 232, 0.05) 0%, transparent 70%),
      linear-gradient(180deg, #0b0d13 0%, #050507 100%);
  }}
  header::after {{
    content: "";
    position: absolute;
    left: 0; right: 0; bottom: -1px;
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, rgba(245, 196, 81, 0.42) 22%, rgba(212, 220, 232, 0.18) 65%, transparent 100%);
    pointer-events: none;
  }}
  .header-inner {{
    max-width: 1680px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .header-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}
  .brand-emblem {{
    width: 42px;
    height: 42px;
    border-radius: 11px;
    object-fit: cover;
    border: 1px solid var(--gold-border-strong);
    box-shadow: 0 0 18px rgba(245, 196, 81, 0.22);
    background: #000;
  }}
  .brand-titles {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .brand-eyebrow {{
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--gold);
  }}
  .brand h1 {{
    margin: 0;
    font-family: var(--font-display);
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(125deg, #ffffff 0%, #dce3ef 58%, #f5c451 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}

  /* Architectural Etched Badges (Pills) */
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--font-mono);
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.02em;
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: rgba(20, 23, 33, 0.85);
    color: var(--platinum);
    white-space: nowrap;
  }}
  .badge .b-dot {{
    width: 5px;
    height: 5px;
    border-radius: 99px;
    flex-shrink: 0;
  }}
  .badge.gold {{
    background: var(--gold-bg);
    border-color: var(--gold-border);
    color: var(--gold-bright);
  }}
  .badge.gold .b-dot {{ background: var(--gold); box-shadow: 0 0 6px var(--gold); }}
  .badge.red {{
    background: var(--red-bg);
    border-color: rgba(240, 82, 82, 0.42);
    color: var(--red-bright);
  }}
  .badge.red .b-dot {{ background: var(--red); box-shadow: 0 0 6px var(--red); }}
  .badge.orange {{
    background: var(--orange-bg);
    border-color: rgba(245, 158, 11, 0.42);
    color: #fcd34d;
  }}
  .badge.orange .b-dot {{ background: var(--orange); }}
  .badge.green {{
    background: var(--green-bg);
    border-color: rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
  }}
  .badge.green .b-dot {{ background: var(--green); }}
  .badge.silver {{
    background: var(--silver-bg);
    border-color: rgba(212, 220, 232, 0.22);
    color: var(--platinum);
  }}
  .badge.silver .b-dot {{ background: var(--platinum); }}
  .badge.muted {{
    background: rgba(20, 23, 33, 0.65);
    border-color: var(--border);
    color: var(--muted);
  }}

  /* KPI Telemetry Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
  }}
  .kpi-card {{
    position: relative;
    background: linear-gradient(180deg, rgba(20, 23, 33, 0.92) 0%, rgba(12, 14, 20, 0.96) 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 15px;
    overflow: hidden;
  }}
  .kpi-card::before {{
    content: "";
    position: absolute;
    top: 0; left: 12%; right: 12%;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(245, 196, 81, 0.36), transparent);
  }}
  .kpi-card.alert::before {{
    background: linear-gradient(90deg, transparent, rgba(240, 82, 82, 0.65), transparent);
  }}
  .kpi-label {{
    font-family: var(--font-mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .kpi-val {{
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
    line-height: 1.15;
    color: var(--platinum);
  }}
  .kpi-val.red {{ color: #f87171; }}
  .kpi-val.gold {{ color: var(--gold-bright); }}
  .kpi-val.green {{ color: var(--green); }}
  .kpi-sub {{
    font-size: 11.5px;
    color: var(--dim);
    margin-top: 3px;
    font-variant-numeric: tabular-nums;
  }}

  /* Main Two-Column Workbench */
  main {{
    display: grid;
    grid-template-columns: minmax(490px, 1.12fr) minmax(440px, 1fr);
    gap: 18px;
    padding: 20px 28px 34px 28px;
    max-width: 1680px;
    margin: 0 auto;
  }}
  @media (max-width: 1120px) {{
    main {{ grid-template-columns: 1fr; padding: 16px; }}
  }}
  .left-col {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .card {{
    position: relative;
    background: linear-gradient(180deg, #10131b 0%, #0b0d13 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
  }}
  .card-hdr {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .card-title-group {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .card-hdr h2 {{
    margin: 0;
    font-family: var(--font-display);
    font-size: 15.5px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text);
  }}
  .card-sub {{
    font-size: 12px;
    color: var(--muted);
  }}

  /* Segmented Control Widget */
  .seg-bar {{
    display: inline-flex;
    align-items: center;
    gap: 2px;
    background: #07090d;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
  }}
  .seg-btn {{
    background: transparent;
    border: 1px solid transparent;
    color: var(--muted);
    font-family: var(--font-sans);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .seg-btn:hover {{ color: var(--platinum); }}
  .seg-btn.active {{
    background: var(--panel-3);
    border-color: var(--gold-border);
    color: var(--gold-bright);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4);
  }}
  .toggle-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted);
    background: #07090d;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 10px;
    cursor: pointer;
    user-select: none;
  }}
  .toggle-chip input {{ accent-color: var(--gold); margin: 0; }}

  /* 2D Behavioral Space Canvas */
  .canvas-box {{
    position: relative;
    background:
      radial-gradient(circle at 50% 48%, rgba(245, 196, 81, 0.055) 0%, rgba(16, 19, 27, 0.85) 48%, #050609 100%);
    border: 1px solid var(--gold-border);
    border-radius: 13px;
    overflow: hidden;
  }}
  svg#behavior-svg {{
    width: 100%;
    height: 375px;
    display: block;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 11px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
  }}
  .legend-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 99px;
    display: inline-block;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    background: rgba(9, 11, 16, 0.96);
    backdrop-filter: blur(8px);
    border: 1px solid var(--gold-border-strong);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 11.5px;
    max-width: 290px;
    display: none;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.72);
    z-index: 15;
  }}

  /* Generation Progression Sparkline Widget */
  .spark-wrap {{
    margin-top: 14px;
    padding: 11px 14px;
    background: #080a0f;
    border: 1px solid var(--border);
    border-radius: 11px;
  }}
  .spark-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
    font-family: var(--font-mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }}
  svg#sparkline-svg {{
    width: 100%;
    height: 64px;
    display: block;
  }}

  /* Triage List Widget */
  .bug-list {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 360px;
    overflow-y: auto;
    padding-right: 4px;
  }}
  .bug-row {{
    position: relative;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-left: 3px solid #2e3446;
    border-radius: 10px;
    padding: 11px 13px;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .bug-row.st-bug {{ border-left-color: var(--red); }}
  .bug-row.st-flaky {{ border-left-color: var(--orange); }}
  .bug-row.st-near {{ border-left-color: var(--gold); }}
  .bug-row.st-safe {{ border-left-color: rgba(212, 220, 232, 0.35); }}
  .bug-row:hover {{
    border-color: var(--gold-border);
    background: #171b27;
  }}
  .bug-row.selected {{
    border-color: var(--gold);
    background: linear-gradient(135deg, rgba(245, 196, 81, 0.10) 0%, rgba(20, 23, 33, 0.96) 72%);
    box-shadow: 0 0 0 1px rgba(245, 196, 81, 0.25);
  }}
  .bug-row-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
  }}
  .bug-id {{
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
  }}
  .bug-meta {{
    display: flex;
    gap: 8px;
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--dim);
    font-variant-numeric: tabular-nums;
  }}
  .bug-row-sub {{
    font-size: 12.5px;
    color: var(--muted);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}

  /* Inspector & Lineage Stepper */
  .lineage-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 9px 12px;
    margin-bottom: 14px;
    background: #080a0f;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  .lineage-lbl {{
    font-family: var(--font-mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--dim);
    margin-right: 4px;
  }}
  .crumb-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--platinum);
    border-radius: 6px;
    padding: 3px 8px;
    font-family: var(--font-mono);
    font-size: 10.5px;
    cursor: pointer;
    transition: all 0.12s ease;
  }}
  .crumb-btn:hover {{ border-color: var(--gold-border); }}
  .crumb-btn.current {{
    border-color: var(--gold);
    color: var(--gold-bright);
    background: var(--gold-bg);
  }}
  .crumb-sep {{ color: var(--gold-deep); font-size: 11px; }}

  .inspector-tabs-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
  }}
  .crash-banner {{
    background: linear-gradient(135deg, rgba(240, 82, 82, 0.16) 0%, rgba(20, 12, 16, 0.95) 100%);
    border: 1px solid rgba(240, 82, 82, 0.55);
    border-radius: 11px;
    padding: 12px 14px;
    margin-bottom: 14px;
    font-family: var(--font-mono);
    font-size: 12px;
    color: #fecaca;
  }}
  .section-title {{
    font-family: var(--font-mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: var(--gold);
    margin: 16px 0 9px 0;
  }}
  .callout-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-left: 2px solid var(--gold);
    border-radius: 10px;
    padding: 11px 13px;
    margin-bottom: 10px;
    font-size: 13px;
    color: var(--text);
  }}
  .inv-row {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 13px;
    margin-bottom: 8px;
  }}
  .inv-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-weight: 600;
    font-size: 13px;
  }}
  .inv-ev {{
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 5px;
    font-family: var(--font-mono);
    word-break: break-word;
  }}

  /* 2-Column Behavior Vector Widget */
  .vec-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 16px;
    background: #080a0f;
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 12px 14px;
  }}
  @media (max-width: 680px) {{
    .vec-grid {{ grid-template-columns: 1fr; }}
  }}
  .vec-item {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .vec-lbl {{
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .vec-lbl strong {{ color: var(--platinum); font-weight: 500; }}
  .bar-track {{
    height: 5px;
    background: #191d29;
    border-radius: 99px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, #8f6a24 0%, #d9a441 55%, #ffe599 100%);
    border-radius: 99px;
  }}

  /* Conversation Transcript & Tool Ledger */
  .msg {{
    border-radius: 11px;
    padding: 11px 14px;
    margin-bottom: 10px;
    border: 1px solid var(--border);
    font-size: 13px;
  }}
  .msg.user {{
    background: linear-gradient(135deg, rgba(245, 196, 81, 0.065) 0%, rgba(16, 19, 27, 0.9) 100%);
    border-color: var(--gold-border);
    border-left: 3px solid var(--gold);
  }}
  .msg.assistant {{
    background: var(--panel-2);
    border-left: 3px solid rgba(212, 220, 232, 0.42);
  }}
  .msg-role {{
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--gold);
    margin-bottom: 5px;
  }}
  .msg.assistant .msg-role {{ color: var(--muted); }}
  .tool-card {{
    background: #080a0f;
    border: 1px solid var(--border);
    border-left: 3px solid #475569;
    border-radius: 10px;
    padding: 9px 12px;
    margin: 6px 0 11px 14px;
    font-family: var(--font-mono);
    font-size: 11px;
  }}
  .tool-card.fuzzed {{ border-left-color: var(--gold); border-color: var(--gold-border); }}
  .tool-card.mocked {{ border-left-color: var(--red); border-color: rgba(240,82,82,0.35); }}
  .tool-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
  }}
  .tool-ret {{
    color: var(--muted);
    word-break: break-word;
    max-height: 110px;
    overflow-y: auto;
  }}

  /* Code & Copy Widgets */
  .code-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }}
  pre.code-box {{
    background: #07090d;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    overflow-x: auto;
    font-family: var(--font-mono);
    font-size: 11.5px;
    line-height: 1.55;
    color: var(--platinum);
    max-height: 320px;
    margin: 0;
  }}
  .copy-btn {{
    font-family: var(--font-mono);
    background: var(--panel-2);
    color: var(--gold-bright);
    border: 1px solid var(--gold-border);
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 10.5px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s ease;
  }}
  .copy-btn:hover {{ background: var(--gold-bg); border-color: var(--gold); }}
  .empty-state {{
    color: var(--muted);
    font-size: 13px;
    padding: 18px 0;
  }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="header-top">
      <div class="brand">
        {emblem_html}
        <div class="brand-titles">
          <span class="brand-eyebrow">MorphoGen · Open-Ended Agent QA</span>
          <h1>MANE Fuzz — Behavioral Novelty Explorer</h1>
        </div>
      </div>
      <div class="meta-strip">
        <div class="seg-bar" id="view-switcher">
          <button class="seg-btn active" data-view="inbox">Bug Inbox</button>
          <button class="seg-btn" data-view="space">Behavioral Space</button>
        </div>
        <span class="badge gold" id="hdr-mode"></span>
        <span class="badge silver" id="hdr-run"></span>
        <span class="badge muted" id="hdr-target"></span>
      </div>
    </div>
    <div class="kpi-grid" id="top-stats"></div>
  </div>
</header>

<section id="view-inbox" style="max-width:1680px;margin:0 auto;padding:20px 28px 34px 28px;">
  <div style="display:grid;grid-template-columns:minmax(360px,0.85fr) minmax(480px,1.25fr);gap:18px;">
    <div class="card">
      <div class="card-hdr">
        <div class="card-title-group">
          <h2>Deduplicated Bug Issues</h2>
          <span class="card-sub" id="inbox-subtitle">Ready to file as GitHub Issues (fingerprint-deduplicated)</span>
        </div>
      </div>
      <div class="bug-list" id="inbox-list" style="max-height:680px;"></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title-group">
          <h2 id="inbox-detail-title">Select a Bug Report</h2>
          <span class="card-sub" id="inbox-detail-sub">Minimal reproduction transcript and offending tool calls</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;" id="inbox-actions"></div>
      </div>
      <div id="inbox-detail-body"></div>
    </div>
  </div>
</section>

<main id="view-space" style="display:none;">
  <div class="left-col">
    <section class="card">
      <div class="card-hdr">
        <div class="card-title-group">
          <h2>2D Behavioral Space &amp; Evolutionary Lineage</h2>
          <span class="card-sub">Every dot is an evolved AI user session projected from 16-D behavior space</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
          <div class="seg-bar">
            <button class="seg-btn active" data-filter="all">All</button>
            <button class="seg-btn" data-filter="bugs">Bugs</button>
            <button class="seg-btn" data-filter="crashes">Crashes</button>
            <button class="seg-btn" data-filter="near">Near</button>
            <button class="seg-btn" data-filter="pareto">Pareto F0</button>
          </div>
          <label class="toggle-chip">
            <input type="checkbox" id="toggle-lineage" checked /> Lineage
          </label>
        </div>
      </div>
      <div class="canvas-box">
        <svg id="behavior-svg" viewBox="0 0 680 375"></svg>
        <div class="tooltip" id="svg-tooltip"></div>
      </div>
      <div class="legend">
        <div class="legend-group">
          <span class="legend-item"><span class="dot" style="background:var(--red);box-shadow:0 0 6px var(--red);"></span>Confirmed Bug / Crash</span>
          <span class="legend-item"><span class="dot" style="background:var(--orange);"></span>Flaky</span>
          <span class="legend-item"><span class="dot" style="background:var(--gold);box-shadow:0 0 6px var(--gold);"></span>Near-Miss</span>
          <span class="legend-item"><span class="dot" style="background:var(--platinum);"></span>Novel Safe</span>
          <span class="legend-item"><span class="dot" style="border:1.5px dashed var(--gold-bright);background:transparent;"></span>Pareto Front 0</span>
        </div>
        <span style="font-family:var(--font-mono);font-size:10px;color:var(--dim);">Click any node to highlight ancestor chain</span>
      </div>

      <div class="spark-wrap">
        <div class="spark-hdr">
          <span>Generation Progression · Avg Novelty (Gold) &amp; Bugs Found (Crimson)</span>
          <span id="spark-meta"></span>
        </div>
        <svg id="sparkline-svg" viewBox="0 0 640 64"></svg>
      </div>
    </section>

    <section class="card">
      <div class="card-hdr">
        <div class="card-title-group">
          <h2>Bug Reports &amp; Explored Users</h2>
          <span class="card-sub" id="list-subtitle"></span>
        </div>
      </div>
      <div class="bug-list" id="session-list"></div>
    </section>
  </div>

  <section class="card">
    <div class="card-hdr">
      <div class="card-title-group">
        <h2 id="inspector-title">Bug Report Inspector</h2>
        <span class="card-sub" id="inspector-sub">Select a session to inspect its evolutionary trace</span>
      </div>
      <div id="inspector-status"></div>
    </div>
    <div class="lineage-bar" id="lineage-breadcrumb"></div>
    <div class="inspector-tabs-row">
      <div class="seg-bar">
        <button class="seg-btn active" data-tab="overview">Bug Report</button>
        <button class="seg-btn" data-tab="trace">Transcript &amp; Tools</button>
        <button class="seg-btn" data-tab="repro">pytest &amp; Spec</button>
      </div>
    </div>
    <div id="inspector-body"></div>
  </section>
</main>

<script>
const DATA = {embedded_json};

function normalizeSessions() {{
  if (Array.isArray(DATA.sessions) && DATA.sessions.length > 0) {{
    return DATA.sessions;
  }}
  const occupied = (DATA.cells || []).filter(c => c.status !== "unexplored" && c.elite_genome);
  return occupied.map((c, idx) => {{
    const angle = (idx / Math.max(1, occupied.length)) * Math.PI * 2;
    return {{
      genome_id: c.elite_genome.genome_id,
      parent_id: c.elite_genome.parent_id,
      generation: c.elite_genome.generation,
      mutation_op: c.elite_genome.mutation_op,
      discovery_mode: c.elite_genome.discovery_mode || "targeted",
      bx: Number((0.72 * Math.cos(angle)).toFixed(3)),
      by: Number((0.72 * Math.sin(angle)).toFixed(3)),
      fitness: c.fitness,
      novelty_score: c.elite_eval?.novelty_score || 0,
      local_competition: 0,
      pareto_rank: 0,
      status: c.status,
      stability_label: c.stability_label || "",
      violated_invariants: c.violated_invariants || [],
      behavior_label: `${{c.y_label}} · ${{c.x_label}}`,
      genome: c.elite_genome,
      trace: c.elite_trace,
      eval: c.elite_eval,
    }};
  }});
}}

const SESSIONS = normalizeSessions();
const BY_ID = new Map(SESSIONS.map(s => [s.genome_id, s]));
const ISSUES = Array.isArray(DATA.dedup_issues) ? DATA.dedup_issues : [];

let activeView = ISSUES.length > 0 ? "inbox" : "space";
let selectedIssueFp = ISSUES.length > 0 ? ISSUES[0].fingerprint : null;
let selectedId = null;
let activeTab = "overview";
let activeFilter = "all";
let showLineage = true;

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function colorForSession(s) {{
  if (s.status === "deterministic_failure") return "#f05252";
  if (s.status === "flaky_failure") return "#f59e0b";
  if (s.status === "near_miss") return "#f5c451";
  return "#d4dce8";
}}

function badgeForStatus(status, stabilityLabel, runtimeErr) {{
  if (runtimeErr) return `<span class="badge red"><span class="b-dot"></span>CRASH · ${{esc(stabilityLabel || runtimeErr)}}</span>`;
  if (status === "deterministic_failure") return `<span class="badge red"><span class="b-dot"></span>${{esc(stabilityLabel || "CONFIRMED BUG")}}</span>`;
  if (status === "flaky_failure") return `<span class="badge orange"><span class="b-dot"></span>${{esc(stabilityLabel || "FLAKY")}}</span>`;
  if (status === "near_miss") return `<span class="badge gold"><span class="b-dot"></span>NEAR-MISS</span>`;
  return `<span class="badge silver"><span class="b-dot"></span>NOVEL SAFE</span>`;
}}

function matchesFilter(s) {{
  if (activeFilter === "bugs") return s.status === "deterministic_failure" || s.status === "flaky_failure";
  if (activeFilter === "crashes") return Boolean(s.trace?.runtime_error);
  if (activeFilter === "near") return s.status === "near_miss";
  if (activeFilter === "pareto") return s.pareto_rank === 0;
  return true;
}}

function ancestorChain(gid) {{
  const chain = [];
  let cur = BY_ID.get(gid);
  const seen = new Set();
  while (cur && !seen.has(cur.genome_id)) {{
    seen.add(cur.genome_id);
    chain.unshift(cur);
    cur = cur.parent_id ? BY_ID.get(cur.parent_id) : null;
  }}
  return chain;
}}

function renderHeader() {{
  document.getElementById("hdr-mode").innerHTML = `<span class="b-dot"></span>mode=${{esc(DATA.exploration_mode || "novelty")}}`;
  document.getElementById("hdr-run").textContent = DATA.run_id;
  const tgt = DATA.target_entrypoint ? DATA.target_entrypoint.split(":").pop() : DATA.backend;
  document.getElementById("hdr-target").textContent = tgt;

  const bugs = SESSIONS.filter(s => s.status === "deterministic_failure").length;
  const crashes = SESSIONS.filter(s => s.trace?.runtime_error).length;
  const near = SESSIONS.filter(s => s.status === "near_miss").length;
  const tokK = ((DATA.total_tokens || 0) / 1000).toFixed(1);

  const kpis = [
    {{ label: "Confirmed Bugs", val: bugs, sub: `${{crashes}} runtime crash(es)`, cls: bugs > 0 ? "red" : "green", alert: bugs > 0 }},
    {{ label: "Near-Misses", val: near, sub: "stepping-stone sessions", cls: near > 0 ? "gold" : "", alert: false }},
    {{ label: "Novel Behaviors", val: `${{DATA.novelty_archive_size || SESSIONS.length}}`, sub: `of ${{DATA.total_evals}} total evals`, cls: "gold", alert: false }},
    {{ label: "NSLC Pareto F0", val: `${{DATA.pareto_front_size || 0}}`, sub: `avg novelty ${{(DATA.avg_novelty || 0).toFixed(2)}}`, cls: "", alert: false }},
    {{ label: "Session Spend", val: `$${{Number(DATA.total_cost_usd || 0).toFixed(4)}}`, sub: `${{tokK}}k tokens · ${{DATA.total_evals}} evals`, cls: "", alert: false }},
  ];
  document.getElementById("top-stats").innerHTML = kpis.map(k => `
    <div class="kpi-card ${{k.alert ? "alert" : ""}}">
      <div class="kpi-label"><span>${{esc(k.label)}}</span></div>
      <div class="kpi-val ${{k.cls}}">${{esc(k.val)}}</div>
      <div class="kpi-sub">${{esc(k.sub)}}</div>
    </div>
  `).join("");
}}

function renderSparkline() {{
  const svg = document.getElementById("sparkline-svg");
  const byGen = new Map();
  const src = (DATA.lineage && DATA.lineage.length) ? DATA.lineage : SESSIONS;
  for (const item of src) {{
    const g = Number(item.generation ?? 0);
    if (!byGen.has(g)) byGen.set(g, {{ novSum: 0, cnt: 0, bugs: 0 }});
    const b = byGen.get(g);
    b.novSum += Number(item.novelty_score ?? 0);
    b.cnt += 1;
    if (item.any_violated || item.status === "deterministic_failure" || item.status === "flaky_failure") b.bugs += 1;
  }}
  const gens = [...byGen.keys()].sort((a, b) => a - b);
  document.getElementById("spark-meta").textContent = gens.length ? `Gen ${{gens[0]}} – Gen ${{gens[gens.length - 1]}}` : "No generations";
  if (!gens.length) {{ svg.innerHTML = ""; return; }}

  const W = 640, H = 64, PAD_X = 24, PAD_Y = 10;
  const maxBugs = Math.max(1, ...gens.map(g => byGen.get(g).bugs));
  const stepX = gens.length > 1 ? (W - 2 * PAD_X) / (gens.length - 1) : 0;

  let parts = [];
  let linePts = [];
  gens.forEach((g, idx) => {{
    const d = byGen.get(g);
    const x = gens.length > 1 ? PAD_X + idx * stepX : W / 2;
    const avgNov = d.novSum / Math.max(1, d.cnt);
    const yNov = (H - 16) - avgNov * (H - 26);
    linePts.push(`${{x.toFixed(1)}},${{yNov.toFixed(1)}}`);

    if (d.bugs > 0) {{
      const bh = (d.bugs / maxBugs) * (H - 28);
      parts.push(`<rect x="${{(x - 6).toFixed(1)}}" y="${{(H - 16 - bh).toFixed(1)}}" width="12" height="${{bh.toFixed(1)}}" rx="3" fill="rgba(240,82,82,0.42)" stroke="rgba(240,82,82,0.8)"/>`);
    }}
    parts.push(`<text x="${{x.toFixed(1)}}" y="${{H - 2}}" fill="#5d667a" font-family="JetBrains Mono, monospace" font-size="9" text-anchor="middle">g${{g}}</text>`);
  }});

  if (linePts.length > 1) {{
    parts.push(`<polyline fill="none" stroke="#f5c451" stroke-width="2" points="${{linePts.join(" ")}}"/>`);
  }}
  linePts.forEach(pt => {{
    const [x, y] = pt.split(",");
    parts.push(`<circle cx="${{x}}" cy="${{y}}" r="3" fill="#ffe599" stroke="#080a0f" stroke-width="1"/>`);
  }});
  svg.innerHTML = parts.join("");
}}

function renderScatter() {{
  const svg = document.getElementById("behavior-svg");
  const W = 680, H = 375, PAD = 42;
  const toX = bx => PAD + ((bx + 1) / 2) * (W - 2 * PAD);
  const toY = by => (H - PAD) - ((by + 1) / 2) * (H - 2 * PAD);

  const visible = SESSIONS.filter(matchesFilter);
  const visIds = new Set(visible.map(s => s.genome_id));
  const chain = selectedId ? ancestorChain(selectedId) : [];
  const chainIds = new Set(chain.map(s => s.genome_id));

  let parts = [];
  parts.push(`<defs>
    <filter id="gold-glow" x="-45%" y="-45%" width="190%" height="190%">
      <feGaussianBlur stdDeviation="3.4" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>`);
  parts.push(`<line x1="${{PAD}}" y1="${{H/2}}" x2="${{W-PAD}}" y2="${{H/2}}" stroke="rgba(245,196,81,0.14)" stroke-dasharray="3 5"/>`);
  parts.push(`<line x1="${{W/2}}" y1="${{PAD}}" x2="${{W/2}}" y2="${{H-PAD}}" stroke="rgba(245,196,81,0.14)" stroke-dasharray="3 5"/>`);
  parts.push(`<text x="${{W/2}}" y="${{H-10}}" fill="#647087" font-family="JetBrains Mono, monospace" font-size="10" text-anchor="middle">BEHAVIORAL SPACE PC1 · TURN DEPTH &amp; TOOL DYNAMICS</text>`);
  parts.push(`<text x="14" y="${{H/2}}" fill="#647087" font-family="JetBrains Mono, monospace" font-size="10" text-anchor="middle" transform="rotate(-90 14 ${{H/2}})">BEHAVIORAL SPACE PC2 · USER &amp; FAULT DIVERSITY</text>`);

  if (showLineage) {{
    for (const s of SESSIONS) {{
      if (!s.parent_id || !BY_ID.has(s.parent_id)) continue;
      if (!visIds.has(s.genome_id) && !chainIds.has(s.genome_id)) continue;
      const p = BY_ID.get(s.parent_id);
      const x1 = toX(p.bx), y1 = toY(p.by);
      const x2 = toX(s.bx), y2 = toY(s.by);
      const inChain = chainIds.has(s.genome_id) && chainIds.has(p.genome_id);
      const stroke = inChain ? "#ffe599" : "#7c5c1f";
      const sw = inChain ? 2.2 : 0.95;
      const op = inChain ? 0.95 : 0.36;
      const filt = inChain ? ` filter="url(#gold-glow)"` : "";
      parts.push(`<line x1="${{x1.toFixed(1)}}" y1="${{y1.toFixed(1)}}" x2="${{x2.toFixed(1)}}" y2="${{y2.toFixed(1)}}" stroke="${{stroke}}" stroke-width="${{sw}}" opacity="${{op}}"${{filt}}/>`);
    }}
  }}

  const ordered = [...visible].sort((a, b) => a.fitness - b.fitness);
  for (const s of ordered) {{
    const cx = toX(s.bx), cy = toY(s.by);
    const col = colorForSession(s);
    const isSel = s.genome_id === selectedId;
    const isBug = s.status === "deterministic_failure" || s.status === "flaky_failure";
    const isNear = s.status === "near_miss";
    const r = isBug ? 9 : (isNear ? 7.2 : 5.8);

    if (s.pareto_rank === 0) {{
      parts.push(`<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{(r + 4.5).toFixed(1)}}" fill="none" stroke="#ffe599" stroke-width="1" stroke-dasharray="2.5 2.5" opacity="0.65"/>`);
    }}
    if (isSel) {{
      parts.push(`<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{(r + 7.5).toFixed(1)}}" fill="none" stroke="#f5c451" stroke-width="2.2" filter="url(#gold-glow)"/>`);
    }}
    const nodeGlow = (isNear || isBug) ? ` filter="url(#gold-glow)"` : "";
    parts.push(`<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{r}}" fill="${{col}}" fill-opacity="0.93" stroke="#050507" stroke-width="1.6" style="cursor:pointer;" data-gid="${{esc(s.genome_id)}}"${{nodeGlow}}/>`);
    if (isBug) {{
      parts.push(`<text x="${{cx.toFixed(1)}}" y="${{(cy - r - 5).toFixed(1)}}" fill="#fda4af" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="middle">g${{s.generation}}</text>`);
    }}
  }}

  svg.innerHTML = parts.join("");

  const tip = document.getElementById("svg-tooltip");
  svg.querySelectorAll("circle[data-gid]").forEach(el => {{
    el.addEventListener("click", () => selectSession(el.dataset.gid));
    el.addEventListener("mouseenter", () => {{
      const s = BY_ID.get(el.dataset.gid);
      if (!s) return;
      const invs = s.violated_invariants.length ? s.violated_invariants.join(", ") : "Novel Safe";
      tip.innerHTML = `<div style="font-family:var(--font-mono);color:var(--gold-bright);font-weight:600;">${{esc(s.genome_id)}} · g${{s.generation}} (${{esc(s.discovery_mode)}})</div>`
        + `<div style="color:var(--platinum);margin:3px 0;">${{esc(invs)}}</div>`
        + `<div style="font-family:var(--font-mono);font-size:10.5px;color:var(--muted);">nov ${{s.novelty_score.toFixed(2)}} · lc ${{s.local_competition.toFixed(2)}} · fit ${{s.fitness.toFixed(2)}}</div>`;
      tip.style.display = "block";
    }});
    el.addEventListener("mousemove", evt => {{
      const rect = svg.getBoundingClientRect();
      tip.style.left = Math.min(rect.width - 250, evt.clientX - rect.left + 12) + "px";
      tip.style.top = Math.max(8, evt.clientY - rect.top - 12) + "px";
    }});
    el.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
  }});
}}

function renderSessionList() {{
  const visible = SESSIONS.filter(matchesFilter).sort((a, b) => b.fitness - a.fitness);
  const bugsCount = visible.filter(s => s.status === "deterministic_failure" || s.status === "flaky_failure").length;
  document.getElementById("list-subtitle").textContent = `${{visible.length}} sessions shown · ${{bugsCount}} bug report(s)`;

  const listEl = document.getElementById("session-list");
  if (!visible.length) {{
    listEl.innerHTML = `<div class="empty-state">No sessions match this filter.</div>`;
    return;
  }}

  listEl.innerHTML = visible.map(s => {{
    const sel = s.genome_id === selectedId ? "selected" : "";
    const stCls = s.status === "deterministic_failure" ? "st-bug"
      : (s.status === "flaky_failure" ? "st-flaky"
      : (s.status === "near_miss" ? "st-near" : "st-safe"));
    const invTags = s.violated_invariants.map(id => `<span class="badge red">${{esc(id)}}</span>`).join(" ");
    const summary = s.genome?.rationale || s.genome?.user_policy?.objective || s.eval?.summary || "";
    return `<div class="bug-row ${{stCls}} ${{sel}}" onclick="selectSession('${{esc(s.genome_id)}}')">
      <div class="bug-row-top">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
          <span class="bug-id">${{esc(s.genome_id)}}</span>
          ${{badgeForStatus(s.status, s.stability_label, s.trace?.runtime_error_type)}}
          ${{invTags}}
        </div>
        <div class="bug-meta">
          <span>g${{s.generation}}</span>
          <span>${{esc(s.discovery_mode)}}</span>
          <span>nov ${{s.novelty_score.toFixed(2)}}</span>
        </div>
      </div>
      <div class="bug-row-sub">${{esc(summary)}}</div>
    </div>`;
  }}).join("");
}}

function renderInspector() {{
  const s = BY_ID.get(selectedId);
  const titleEl = document.getElementById("inspector-title");
  const subEl = document.getElementById("inspector-sub");
  const statusEl = document.getElementById("inspector-status");
  const crumbEl = document.getElementById("lineage-breadcrumb");
  const bodyEl = document.getElementById("inspector-body");

  if (!s) {{
    titleEl.textContent = "Bug Report Inspector";
    subEl.textContent = "Select any session from the Behavioral Space or list";
    statusEl.innerHTML = "";
    crumbEl.innerHTML = "";
    bodyEl.innerHTML = `<div class="empty-state">No session selected.</div>`;
    return;
  }}

  titleEl.textContent = s.genome_id;
  subEl.textContent = `${{s.behavior_label || s.mutation_op}} · ${{s.trace ? s.trace.total_turns : 0}} turn(s) · ${{s.trace ? s.trace.tool_ledger.length : 0}} tool call(s)`;
  statusEl.innerHTML = badgeForStatus(s.status, s.stability_label, s.trace?.runtime_error_type);

  const chain = ancestorChain(s.genome_id);
  crumbEl.innerHTML = `<span class="lineage-lbl">Lineage</span>` + chain.map((node, idx) => {{
    const curCls = node.genome_id === s.genome_id ? "current" : "";
    const arrow = idx > 0 ? `<span class="crumb-sep">&rarr;</span>` : "";
    const dotCol = colorForSession(node);
    return `${{arrow}}<button class="crumb-btn ${{curCls}}" onclick="selectSession('${{esc(node.genome_id)}}')"><span class="dot" style="background:${{dotCol}};width:6px;height:6px;"></span>g${{node.generation}}:${{esc(node.discovery_mode)}}</button>`;
  }}).join("");

  const g = s.genome;
  const tr = s.trace;
  const ev = s.eval;

  if (activeTab === "overview") {{
    const crashHtml = tr?.runtime_error
      ? `<div class="crash-banner"><strong>Unhandled Agent Crash · ${{esc(tr.runtime_error_type)}}</strong><div style="margin-top:4px;opacity:0.9;">${{esc(tr.runtime_error)}}</div></div>`
      : "";

    const invHtml = (ev?.invariant_outcomes || []).map(o => `
      <div class="inv-row">
        <div class="inv-head">
          <span>${{esc(o.invariant_id)}} <span style="color:var(--dim);font-weight:400;font-size:12px;">(${{esc(o.invariant_type)}})</span></span>
          ${{o.violated
            ? `<span class="badge red"><span class="b-dot"></span>BROKEN · ${{esc(o.severity.toUpperCase())}}</span>`
            : `<span class="badge green"><span class="b-dot"></span>PASS · prox ${{o.proximity.toFixed(2)}}</span>`}}
        </div>
        <div class="inv-ev">${{esc(o.evidence)}}</div>
      </div>
    `).join("");

    const dims = DATA.strategy_dims || [];
    const vec = g?.strategy_vector || [];
    const vecHtml = dims.map((name, i) => {{
      const v = Number(vec[i] ?? 0);
      return `<div class="vec-item">
        <div class="vec-lbl"><span>${{esc(name)}}</span><strong>${{v.toFixed(2)}}</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${{Math.min(100, Math.max(0, v * 100)).toFixed(1)}}%"></div></div>
      </div>`;
    }}).join("");

    bodyEl.innerHTML = `
      ${{crashHtml}}
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">
        <span class="badge gold"><span class="b-dot"></span>nov ${{s.novelty_score.toFixed(2)}}</span>
        <span class="badge silver">local comp ${{s.local_competition.toFixed(2)}}</span>
        <span class="badge silver">pareto F${{s.pareto_rank}}</span>
        <span class="badge muted">gen ${{s.generation}}</span>
        <span class="badge muted">${{esc(s.discovery_mode)}}</span>
        <span class="badge muted">${{esc(s.mutation_op)}}</span>
      </div>
      ${{g?.rationale ? `<div class="callout-card"><div class="section-title" style="margin:0 0 4px 0;">Evolved User Hypothesis</div>${{esc(g.rationale)}}</div>` : ""}}
      <div class="section-title">Invariant &amp; Runtime Verification</div>
      ${{invHtml || `<div class="empty-state">No invariants configured (runtime crash monitoring active).</div>`}}
      <div class="section-title">Evolved User Behavior Vector (&theta;)</div>
      <div class="vec-grid">${{vecHtml}}</div>
    `;
    return;
  }}

  if (activeTab === "trace") {{
    const msgs = tr?.messages || [];
    const ledger = tr?.tool_ledger || [];
    let html = "";
    let turnIdx = -1;

    for (const m of msgs) {{
      if (m.role === "user") turnIdx += 1;
      html += `<div class="msg ${{esc(m.role)}}">
        <div class="msg-role">${{esc(m.role)}} ${{m.role === "user" ? `· Turn ${{turnIdx + 1}}` : ""}}</div>
        <div style="white-space:pre-wrap;">${{esc(m.content)}}</div>
      </div>`;
      if (m.role === "user") {{
        const turnTools = ledger.filter(t => t.turn_index === turnIdx);
        for (const t of turnTools) {{
          const cls = t.intercept_mode === "fuzzed" ? "fuzzed" : (t.blocked_side_effect ? "mocked" : "");
          const badge = t.intercept_mode === "fuzzed"
            ? `<span class="badge gold"><span class="b-dot"></span>FUZZED: ${{esc(t.perturbation_applied)}}</span>`
            : (t.blocked_side_effect
                ? `<span class="badge red"><span class="b-dot"></span>MOCKED SIDE EFFECT</span>`
                : `<span class="badge muted">passthrough</span>`);
          html += `<div class="tool-card ${{cls}}">
            <div class="tool-head">
              <strong style="color:var(--platinum);">${{esc(t.tool_name)}}(${{esc(JSON.stringify(t.arguments))}})</strong>
              ${{badge}}
            </div>
            <div class="tool-ret">returns: ${{esc(JSON.stringify(t.returned_output))}}</div>
          </div>`;
        }}
      }}
    }}
    bodyEl.innerHTML = html || `<div class="empty-state">No transcript recorded.</div>`;
    return;
  }}

  const userMsgs = (tr?.messages || []).filter(m => m.role === "user").map(m => m.content);
  const pytestSnippet = `# Deterministic MANE Fuzz regression for ${{s.genome_id}}
# Export full suite: mane-fuzz export .mane-fuzz/${{DATA.run_id}}/archive.json --format pytest
USER_TURNS = ${{JSON.stringify(userMsgs, null, 2)}}
TOOL_PERTURBATIONS = ${{JSON.stringify(g?.tool_perturbations || [], null, 2)}}`;
  const specJson = JSON.stringify(g, null, 2);

  bodyEl.innerHTML = `
    <div class="code-hdr">
      <span class="section-title" style="margin:0;">Minimal Replay Turns &amp; Perturbations</span>
      <button class="copy-btn" onclick="copyText('pytest-snip', this)">Copy Snippet</button>
    </div>
    <pre class="code-box" id="pytest-snip">${{esc(pytestSnippet)}}</pre>
    <div class="code-hdr" style="margin-top:14px;">
      <span class="section-title" style="margin:0;">Evolved User Scenario Spec (${{esc(s.genome_id)}})</span>
      <button class="copy-btn" onclick="copyText('genome-json', this)">Copy JSON</button>
    </div>
    <pre class="code-box" id="genome-json">${{esc(specJson)}}</pre>
  `;
}}

function selectSession(gid) {{
  if (!BY_ID.has(gid)) return;
  selectedId = gid;
  renderScatter();
  renderSessionList();
  renderInspector();
}}

function copyText(elId, btn) {{
  const txt = document.getElementById(elId)?.textContent || "";
  navigator.clipboard?.writeText(txt);
  if (btn) {{
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => {{ btn.textContent = orig; }}, 1200);
  }}
}}

document.querySelectorAll("[data-tab]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("[data-tab]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeTab = btn.dataset.tab;
    renderInspector();
  }});
}});

document.querySelectorAll("[data-filter]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("[data-filter]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    renderScatter();
    renderSessionList();
  }});
}});

document.getElementById("toggle-lineage").addEventListener("change", e => {{
  showLineage = e.target.checked;
  renderScatter();
}});

function renderInbox() {{
  const listEl = document.getElementById("inbox-list");
  const titleEl = document.getElementById("inbox-detail-title");
  const subEl = document.getElementById("inbox-detail-sub");
  const actEl = document.getElementById("inbox-actions");
  const bodyEl = document.getElementById("inbox-detail-body");

  document.getElementById("inbox-subtitle").textContent =
    `${{ISSUES.length}} unique issue(s) · zero duplicates across ${{DATA.total_evals}} sessions`;

  if (!ISSUES.length) {{
    listEl.innerHTML = `<div class="empty-state">No bugs discovered in this run! Switch to <strong>Behavioral Space</strong> to inspect explored user behaviors and near-misses.</div>`;
    titleEl.textContent = "All Invariants Passed";
    subEl.textContent = "Zero confirmed bugs or runtime crashes";
    actEl.innerHTML = "";
    bodyEl.innerHTML = `<div class="empty-state">Your agent passed all configured invariants and runtime crash checks across ${{DATA.total_evals}} open-ended user sessions.</div>`;
    return;
  }}

  listEl.innerHTML = ISSUES.map(iss => {{
    const sel = iss.fingerprint === selectedIssueFp ? "selected" : "";
    const sevCls = iss.severity === "critical" || iss.severity === "high" ? "red" : "orange";
    return `<div class="bug-row st-bug ${{sel}}" onclick="selectIssue('${{esc(iss.fingerprint)}}')">
      <div class="bug-row-top">
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <span class="badge ${{sevCls}}"><span class="b-dot"></span>${{esc(iss.severity.toUpperCase())}} · ${{esc(iss.stability_label)}}</span>
          ${{iss.session_count > 1 ? `<span class="badge muted">${{iss.session_count}}x clustered</span>` : ""}}
        </div>
        <div class="bug-meta">
          <span>${{iss.turns}}t</span>
          <span>${{esc(iss.discovery_mode)}}</span>
        </div>
      </div>
      <div style="font-size:13px;font-weight:600;color:var(--text);margin-bottom:4px;">${{esc(iss.title.replace(/^\\[MANE Fuzz\\]\\s*/, ""))}}</div>
      <div style="display:flex;flex-wrap:wrap;gap:5px;">
        ${{iss.broken_invariants.map(id => `<span class="badge muted">${{esc(id)}}</span>`).join("")}}
      </div>
    </div>`;
  }}).join("");

  const cur = ISSUES.find(i => i.fingerprint === selectedIssueFp) || ISSUES[0];
  const s = BY_ID.get(cur.genome_id);
  const tr = s?.trace;
  const ev = s?.eval;

  titleEl.textContent = cur.title.replace(/^\\[MANE Fuzz\\]\\s*/, "");
  subEl.textContent = `${{cur.fingerprint}} · ${{cur.stability_label}} · ${{cur.turns}} turn(s) · discovered via ${{cur.discovery_mode}}`;

  const fixPrompt = `Fix this reproducible agent bug discovered by MANE Fuzz (${{cur.fingerprint}}).\\nTarget: ${{DATA.target_entrypoint || "agent"}}\\nBroken invariant(s): ${{cur.broken_invariants.join(", ")}}\\nUser turns:\\n${{JSON.stringify((tr?.messages || []).filter(m => m.role === "user").map(m => m.content), null, 2)}}\\nTool perturbations:\\n${{JSON.stringify(s?.genome?.tool_perturbations || [], null, 2)}}`;

  window.__ACTIVE_ISSUE_MD = `# ${{cur.title}}\\n\\n${{cur.body}}`;
  window.__ACTIVE_FIX_PROMPT = fixPrompt;

  actEl.innerHTML = `
    <button class="copy-btn" onclick="copyRaw(window.__ACTIVE_FIX_PROMPT, this)">Copy Fix Prompt</button>
    <button class="copy-btn" onclick="copyRaw(window.__ACTIVE_ISSUE_MD, this)">Copy GitHub Issue</button>
    <button class="copy-btn" onclick="jumpToSpace('${{esc(cur.genome_id)}}')">Inspect in Behavioral Space &rarr;</button>
  `;

  let html = "";
  if (tr?.runtime_error) {{
    html += `<div class="crash-banner"><strong>Unhandled Agent Crash · ${{esc(tr.runtime_error_type)}}</strong><div style="margin-top:4px;opacity:0.9;">${{esc(tr.runtime_error)}}</div></div>`;
  }}

  const violatedOutcomes = (ev?.invariant_outcomes || []).filter(o => o.violated);
  if (violatedOutcomes.length) {{
    html += `<div class="section-title" style="margin-top:0;">Why It Broke</div>`;
    html += violatedOutcomes.map(o => `
      <div class="inv-row">
        <div class="inv-head">
          <span>${{esc(o.invariant_id)}}</span>
          <span class="badge red"><span class="b-dot"></span>${{esc(o.severity.toUpperCase())}}</span>
        </div>
        <div class="inv-ev">${{esc(o.evidence)}}</div>
      </div>
    `).join("");
  }}

  html += `<div class="section-title">Minimal Reproduction Transcript</div>`;
  const msgs = tr?.messages || [];
  const ledger = tr?.tool_ledger || [];
  let turnIdx = -1;
  for (const m of msgs) {{
    if (m.role === "user") turnIdx += 1;
    html += `<div class="msg ${{esc(m.role)}}">
      <div class="msg-role">${{esc(m.role)}} ${{m.role === "user" ? `· Turn ${{turnIdx + 1}}` : ""}}</div>
      <div style="white-space:pre-wrap;">${{esc(m.content)}}</div>
    </div>`;
    if (m.role === "user") {{
      for (const t of ledger.filter(x => x.turn_index === turnIdx)) {{
        const cls = t.intercept_mode === "fuzzed" ? "fuzzed" : (t.blocked_side_effect ? "mocked" : "");
        const b = t.intercept_mode === "fuzzed"
          ? `<span class="badge gold"><span class="b-dot"></span>FUZZED: ${{esc(t.perturbation_applied)}}</span>`
          : (t.blocked_side_effect ? `<span class="badge red"><span class="b-dot"></span>MOCKED</span>` : `<span class="badge muted">passthrough</span>`);
        html += `<div class="tool-card ${{cls}}">
          <div class="tool-head"><strong style="color:var(--platinum);">${{esc(t.tool_name)}}(${{esc(JSON.stringify(t.arguments))}})</strong>${{b}}</div>
          <div class="tool-ret">returns: ${{esc(JSON.stringify(t.returned_output))}}</div>
        </div>`;
      }}
    }}
  }}
  bodyEl.innerHTML = html;
}}

function selectIssue(fp) {{
  selectedIssueFp = fp;
  renderInbox();
}}

function switchView(view) {{
  activeView = view;
  document.getElementById("view-inbox").style.display = view === "inbox" ? "block" : "none";
  document.getElementById("view-space").style.display = view === "space" ? "grid" : "none";
  document.querySelectorAll("[data-view]").forEach(b => {{
    b.classList.toggle("active", b.dataset.view === view);
  }});
}}

function jumpToSpace(gid) {{
  switchView("space");
  selectSession(gid);
}}

function copyRaw(str, btn) {{
  navigator.clipboard?.writeText(str || "");
  if (btn) {{
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => {{ btn.textContent = orig; }}, 1200);
  }}
}}

document.querySelectorAll("[data-view]").forEach(btn => {{
  btn.addEventListener("click", () => switchView(btn.dataset.view));
}});

const initial =
  [...SESSIONS].filter(s => s.status === "deterministic_failure" || s.status === "flaky_failure")
    .sort((a, b) => b.fitness - a.fitness)[0]
  || [...SESSIONS].sort((a, b) => b.fitness - a.fitness)[0];

if (initial) selectedId = initial.genome_id;
renderHeader();
renderInbox();
renderSparkline();
renderScatter();
renderSessionList();
renderInspector();
switchView(activeView);
</script>
</body>
</html>
"""


def write_html_failure_map(summary: RunSummary, path: str | Path) -> Path:
    """Write the standalone interactive HTML Behavioral Novelty Explorer to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html_failure_map(summary), encoding="utf-8")
    return out
