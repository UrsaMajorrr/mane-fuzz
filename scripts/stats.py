#!/usr/bin/env python3
"""Quick founder analytics summary for MANE Fuzz (reads from Supabase via secret/service_role key).

Usage:
    SUPABASE_SECRET_KEY=sb_secret_... python scripts/stats.py
    SUPABASE_SECRET_KEY=sb_secret_... python scripts/stats.py --days 7
    SUPABASE_SECRET_KEY=sb_secret_... python scripts/stats.py --json

Find your secret key in:
    https://supabase.com/dashboard/project/ovpygxrxhjkwmfdcxzvg/settings/api-keys
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

DEFAULT_SUPABASE_URL = "https://ovpygxrxhjkwmfdcxzvg.supabase.co"


def _fetch_rows(
    base_url: str,
    secret_key: str,
    table: str,
    *,
    since_iso: str | None = None,
    limit: int = 5000,
) -> list[dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/rest/v1/{table}"
    headers = {
        "apikey": secret_key,
        "Accept": "application/json",
    }
    # Legacy service_role JWTs also need Authorization Bearer; modern sb_secret_ keys only use apikey
    if secret_key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {secret_key}"

    params: dict[str, str] = {
        "select": "*",
        "order": "created_at.desc",
        "limit": str(limit),
    }
    if since_iso:
        params["created_at"] = f"gte.{since_iso}"

    resp = httpx.get(url, headers=headers, params=params, timeout=15.0)
    if resp.status_code >= 400:
        raise RuntimeError(f"Supabase error ({resp.status_code}) reading {table}: {resp.text[:300]}")
    data = resp.json()
    return data if isinstance(data, list) else []


def summarize(events: list[dict[str, Any]], waitlist: list[dict[str, Any]], days: int) -> dict[str, Any]:
    web_events = [e for e in events if e.get("source") == "web"]
    cli_events = [e for e in events if e.get("source") == "cli"]

    web_uniques = {e.get("distinct_id") for e in web_events if e.get("distinct_id")}
    cli_uniques = {e.get("distinct_id") for e in cli_events if e.get("distinct_id")}

    web_counts = Counter(str(e.get("event", "")) for e in web_events)
    web_unique_by_event: dict[str, int] = {}
    for ev_name in web_counts:
        web_unique_by_event[ev_name] = len(
            {e.get("distinct_id") for e in web_events if e.get("event") == ev_name}
        )

    referrers = Counter()
    utms = Counter()
    for e in web_events:
        if e.get("event") == "page_view":
            props = e.get("properties") or {}
            referrers[str(props.get("referrer") or "direct")] += 1
            utm_src = props.get("utm_source") or props.get("ref")
            if utm_src:
                utms[str(utm_src)] += 1

    cli_cmds = Counter(str((e.get("properties") or {}).get("command") or e.get("event", "")) for e in cli_events)
    cli_providers = Counter(
        str((e.get("properties") or {}).get("provider") or "none")
        for e in cli_events
        if (e.get("properties") or {}).get("provider")
    )

    tiers = Counter(str(w.get("tier_interest") or "pro") for w in waitlist)
    page_views_u = max(1, web_unique_by_event.get("page_view", 0))
    copy_u = web_unique_by_event.get("copy_install_cmd", 0)
    waitlist_u = len(waitlist)

    return {
        "window_days": days,
        "web": {
            "unique_visitors": len(web_uniques),
            "total_events": len(web_events),
            "events": dict(web_counts.most_common()),
            "unique_by_event": web_unique_by_event,
            "copy_rate_pct": round((copy_u / page_views_u) * 100, 1) if web_uniques else 0.0,
            "waitlist_rate_pct": round((waitlist_u / page_views_u) * 100, 1) if web_uniques else 0.0,
            "top_referrers": referrers.most_common(6),
            "top_utm_sources": utms.most_common(6),
        },
        "cli": {
            "unique_users": len(cli_uniques),
            "total_runs": len(cli_events),
            "commands": dict(cli_cmds.most_common()),
            "providers": dict(cli_providers.most_common()),
        },
        "waitlist": {
            "total_signups": len(waitlist),
            "by_tier": dict(tiers),
            "latest": [
                {
                    "created_at": str(w.get("created_at", ""))[:19].replace("T", " "),
                    "email": w.get("email", ""),
                    "tier": w.get("tier_interest", "pro"),
                    "referrer": w.get("referrer", "direct"),
                }
                for w in waitlist[:10]
            ],
        },
    }


def render_ascii(stats: dict[str, Any]) -> str:
    w = stats["web"]
    c = stats["cli"]
    wl = stats["waitlist"]
    lines = [
        f"=== MANE Fuzz Analytics (last {stats['window_days']} day(s)) ===",
        "",
        f"Website Visitors:   {w['unique_visitors']} unique  ({w['events'].get('page_view', 0)} page views)",
        f"Install Copies:     {w['unique_by_event'].get('copy_install_cmd', 0)} unique  ({w['copy_rate_pct']}% of visitors)",
        f"Waitlist Signups:   {wl['total_signups']} total   ({w['waitlist_rate_pct']}% of visitors) | tiers={wl['by_tier']}",
        f"CLI Users:          {c['unique_users']} unique  ({c['total_runs']} commands)",
        "",
        "Web Funnel Events:",
    ]
    if w["events"]:
        for ev, cnt in w["events"].items():
            u = w["unique_by_event"].get(ev, 0)
            lines.append(f"  - {ev:<24} total={cnt:<5} unique={u}")
    else:
        lines.append("  (no website events yet)")

    if w["top_utm_sources"] or w["top_referrers"]:
        lines.append("")
        lines.append("Traffic Sources:")
        for src, cnt in w["top_utm_sources"]:
            lines.append(f"  - utm={src:<20} {cnt}")
        for ref, cnt in w["top_referrers"]:
            lines.append(f"  - ref={ref[:42]:<42} {cnt}")

    if c["commands"]:
        lines.append("")
        lines.append("CLI Commands:")
        for cmd, cnt in c["commands"].items():
            lines.append(f"  - {cmd:<16} {cnt}")
        if c["providers"]:
            lines.append(f"  Providers: {c['providers']}")

    lines.append("")
    lines.append("Latest Early Access Signups:")
    if wl["latest"]:
        for row in wl["latest"]:
            lines.append(f"  - {row['created_at']} | {row['tier']:<4} | {row['email']} ({row['referrer']})")
    else:
        lines.append("  (no signups yet)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pull MANE Fuzz website, CLI, and waitlist metrics from Supabase.")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30; 0 = all time)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output raw JSON summary")
    args = parser.parse_args(argv)

    base_url = os.environ.get("SUPABASE_URL", "").strip() or DEFAULT_SUPABASE_URL
    secret_key = (
        os.environ.get("SUPABASE_SECRET_KEY", "").strip()
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )
    if not secret_key:
        print(
            "Error: Set SUPABASE_SECRET_KEY (or SUPABASE_SERVICE_ROLE_KEY) in your environment.\n"
            "Get it from: https://supabase.com/dashboard/project/ovpygxrxhjkwmfdcxzvg/settings/api-keys",
            file=sys.stderr,
        )
        return 1

    since_iso = None
    if args.days > 0:
        since_iso = (datetime.now(timezone.utc) - timedelta(days=args.days)).isoformat()

    events = _fetch_rows(base_url, secret_key, "analytics_events", since_iso=since_iso)
    waitlist = _fetch_rows(base_url, secret_key, "waitlist_signups", since_iso=since_iso)
    stats = summarize(events, waitlist, args.days)

    if args.as_json:
        print(json.dumps(stats, indent=2))
    else:
        print(render_ascii(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
