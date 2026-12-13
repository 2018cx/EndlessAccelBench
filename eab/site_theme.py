"""Shared typography, navigation, and leaderboard styles for the EndlessAccelBench static website."""

from __future__ import annotations

_INF_PATH = (
    "M48 128C48 99 68 80 91 80C121 80 135 176 165 176"
    "C188 176 208 157 208 128C208 99 188 80 165 80"
    "C135 80 121 176 91 176C68 176 48 157 48 128Z"
)
_ACCEL_CHEVRON = "M154 64L180 80L154 96"

LOGO_SVG = (
    '<svg viewBox="0 0 256 256" aria-hidden="true">'
    '<rect width="256" height="256" rx="48" fill="#121316"/>'
    f'<path d="{_INF_PATH}" fill="none" stroke="#ffffff" stroke-width="18" stroke-linecap="round"/>'
    f'<path d="{_ACCEL_CHEVRON}" fill="none" stroke="#6ee7b7" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>'
    '<text x="128" y="218" text-anchor="middle" fill="#ffffff" font-family="ui-monospace,monospace" font-weight="700" font-size="34" letter-spacing="4">EAB</text>'
    "</svg>"
)

FAVICON_TAGS = (
    '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 256 256\'%3E'
    "%3Crect width='256' height='256' rx='48' fill='%23121316'/%3E"
    f"%3Cpath d='{_INF_PATH}' fill='none' stroke='white' stroke-width='18' stroke-linecap='round'/%3E"
    f"%3Cpath d='{_ACCEL_CHEVRON}' fill='none' stroke='%236ee7b7' stroke-width='14' stroke-linecap='round' stroke-linejoin='round'/%3E"
    '%3C/svg%3E" />'
)

SITE_CSS = """
  :root {
    --bg: #ffffff; --card: #ffffff; --surface: #f7f7f5; --chip: #f0efe9;
    --border: #e5e3dc; --border-strong: #cfccc2;
    --text: #181817; --muted: #403e3a; --subtle: #68655e; --faint: #969289;
    --accent: #0f5f53; --accent-soft: #e8f5f1; --accent-line: #b7dfd4;
    --blue: #1e4d8c; --blue-soft: #edf2fa;
    --amber: #8a5308; --amber-soft: #fdf4e7;
    --code-bg: #161615; --code-fg: #ecebe6;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --serif: "Iowan Old Style", "Source Serif 4", Charter, Georgia, serif;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
    color-scheme: light;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #111211; --card: #161716; --surface: #1b1c1a; --chip: #242623;
      --border: #2b2d29; --border-strong: #3c3f39;
      --text: #ecebe6; --muted: #c6c3bb; --subtle: #9a978e; --faint: #6c6a63;
      --accent: #6ee7b7; --accent-soft: #132922; --accent-line: #234e40;
      --blue: #93b8ef; --blue-soft: #172231;
      --amber: #f5b963; --amber-soft: #2a2012;
      --code-bg: #0b0c0b; --code-fg: #ecebe6;
      color-scheme: dark;
    }
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.6; -webkit-font-smoothing: antialiased; }
  a { color: inherit; text-decoration: none; }
  a.link { color: var(--accent); font-weight: 500; }
  a.link:hover { text-decoration: underline; text-underline-offset: 2px; }
  code, .mono { font-family: var(--mono); }
  code { font-size: 0.88em; background: var(--chip); padding: 1px 5px; border-radius: 4px; }
  .nav { position: sticky; top: 0; z-index: 20; background: color-mix(in srgb, var(--bg) 92%, transparent); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); }
  .nav-inner { max-width: 1120px; margin: 0 auto; padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 10px; font-family: var(--serif); font-weight: 600; font-size: 16.5px; }
  .logo { width: 30px; height: 30px; border-radius: 7px; overflow: hidden; display: block; flex: none; }
  .logo svg { width: 100%; height: 100%; display: block; }
  .nav-links { display: flex; align-items: center; gap: 6px; font-size: 13.5px; color: var(--subtle); flex-wrap: wrap; }
  .nav-links a { padding: 6px 10px; border-radius: 6px; }
  .nav-links a:hover { background: var(--surface); color: var(--text); }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 36px 24px 72px; }
  .hero { padding-bottom: 28px; border-bottom: 1px solid var(--border); margin-bottom: 28px; }
  .eyebrow { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: var(--accent); background: var(--accent-soft); border: 1px solid var(--accent-line); padding: 4px 10px; border-radius: 999px; margin-bottom: 14px; }
  h1 { font-family: var(--serif); font-size: clamp(26px, 4vw, 38px); line-height: 1.18; font-weight: 600; letter-spacing: -0.01em; margin-bottom: 12px; }
  .lead { font-size: 15.5px; color: var(--muted); max-width: 840px; line-height: 1.65; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-top: 22px; }
  .stat { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .stat-val { font-family: var(--mono); font-size: 22px; font-weight: 700; color: var(--text); }
  .stat-lbl { font-size: 12px; color: var(--subtle); margin-top: 2px; }
  section { margin-top: 36px; }
  .sec-hdr { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
  h2 { font-family: var(--serif); font-size: 22px; font-weight: 600; }
  .sec-sub { font-size: 13px; color: var(--subtle); }
  .tabs { display: inline-flex; gap: 4px; background: var(--surface); border: 1px solid var(--border); padding: 4px; border-radius: 9px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab-btn { font: inherit; font-size: 13px; font-weight: 500; color: var(--subtle); background: transparent; border: 0; padding: 6px 12px; border-radius: 6px; cursor: pointer; }
  .tab-btn.active { background: var(--card); color: var(--text); box-shadow: 0 1px 2px rgba(0,0,0,0.06); }
  .panel { display: none; }
  .panel.active { display: block; }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--card); }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtle); background: var(--surface); font-weight: 600; }
  tr:last-child td { border-bottom: 0; }
  td.num, th.num { text-align: right; font-family: var(--mono); }
  .bar-cell { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
  .bar-track { width: 72px; height: 6px; background: var(--chip); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
  .badge { display: inline-block; font-size: 11.5px; font-weight: 500; padding: 2px 8px; border-radius: 999px; background: var(--chip); color: var(--muted); }
  .badge-accent { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-line); }
  .badge-blue { background: var(--blue-soft); color: var(--blue); }
  .badge-amber { background: var(--amber-soft); color: var(--amber); }
  .tracks-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
  .track-card { border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: var(--card); display: flex; flex-direction: column; justify-content: space-between; gap: 8px; }
  .track-title { font-weight: 600; font-size: 14px; }
  .track-meta { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; color: var(--subtle); }
  .task-list { display: flex; flex-direction: column; gap: 12px; }
  details.task-card { border: 1px solid var(--border); border-radius: 10px; background: var(--card); overflow: hidden; }
  details.task-card summary { list-style: none; cursor: pointer; padding: 15px 18px; display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
  details.task-card summary::-webkit-details-marker { display: none; }
  details.task-card[open] summary { border-bottom: 1px solid var(--border); background: var(--surface); }
  .task-main { display: flex; flex-direction: column; gap: 4px; min-width: 260px; flex: 1; }
  .task-id { font-family: var(--mono); font-size: 13.5px; font-weight: 600; color: var(--text); }
  .task-desc { font-size: 13.5px; color: var(--muted); }
  .task-tags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }
  .task-metrics { display: flex; align-items: center; gap: 18px; text-align: right; font-family: var(--mono); }
  .metric-big { font-size: 18px; font-weight: 700; color: var(--accent); }
  .metric-sub { font-size: 11.5px; color: var(--subtle); }
  .task-body { padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  .task-prose { font-size: 13.5px; color: var(--muted); white-space: pre-wrap; line-height: 1.65; background: var(--surface); padding: 14px; border-radius: 8px; border: 1px solid var(--border); }
  pre.code { background: var(--code-bg); color: var(--code-fg); font-family: var(--mono); font-size: 12.2px; line-height: 1.55; padding: 14px; border-radius: 8px; overflow-x: auto; max-height: 360px; }
  .gates-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 12px; }
  .gate-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 15px 16px; }
  .gate-num { font-family: var(--mono); font-size: 11.5px; font-weight: 700; color: var(--accent); text-transform: uppercase; margin-bottom: 4px; }
  .gate-title { font-weight: 600; font-size: 14px; margin-bottom: 6px; }
  .gate-text { font-size: 13px; color: var(--muted); line-height: 1.55; }
  footer { margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--subtle); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
"""
