"""
Centralized HireIQ Design System:
  - Warm Cream & White Light theme + warm Dark mode tokens (zero blue palette)
  - Plus Jakarta Sans (UI) & JetBrains Mono (code/tokens)
  - Shared Plotly template (transparent backgrounds, theme text, card hoverlabels)
  - Inline SVG icon primitives (emoji-free) & accessible pill badges / KPI cards
"""

from typing import Any, Dict, List, Optional, Tuple
import plotly.graph_objects as go
import streamlit as st
from src.reports.html_utils import escape_html

FONT_UI = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

LIGHT_TOKENS: Dict[str, Any] = {
    "mode": "light",
    "bg": "#F9FAFB",
    "card": "#FFFFFF",
    "card_border": "#E5E7EB",
    "sidebar": "#FFFFFF",
    "text_primary": "#111827",
    "text_secondary": "#4B5563",
    "text_muted": "#9CA3AF",
    "accent": "#059669",
    "accent_hover": "#047857",
    "accent_secondary": "#10B981",
    "accent_soft": "#ECFDF5",
    "success": "#059669",
    "success_soft": "#DCFCE7",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "danger": "#DC2626",
    "danger_soft": "#FEE2E2",
    "info": "#7C3AED",
    "info_soft": "#F3E8FF",
    "neutral_soft": "#F3F4F6",
    # Clean White/Light-Gray + Emerald heatmap colors
    "heatmap_matched": "#10B981",
    "heatmap_matched_text": "#FFFFFF",
    "heatmap_missing": "#F3F4F6",
    "heatmap_missing_text": "#9CA3AF",
    # Clean 4-family score contribution palette (Emerald, Violet, Amber, Slate)
    "family_skills_primary": "#059669",
    "family_skills_secondary": "#34D399",
    "family_similarity_primary": "#7C3AED",
    "family_similarity_secondary": "#A78BFA",
    "family_background_primary": "#D97706",
    "family_background_mid": "#FBBF24",
    "family_background_light": "#FDE68A",
    "family_evidence_primary": "#4B5563",
    "family_evidence_secondary": "#9CA3AF",
    "white": "#FFFFFF",
    "hero_grad_start": "#FFFFFF",
    "hero_grad_mid": "#FFFFFF",
    "hero_grad_end": "#F9FAFB",
    "hero_pill_bg": "#F3F4F6",
    "hero_pill_border": "#E5E7EB",
    "zebra_tint": "rgba(17, 24, 39, 0.02)",
    "gridline": "rgba(156, 163, 175, 0.25)",
    "focus_ring": "rgba(5, 150, 105, 0.35)",
    "glow": "rgba(16, 185, 129, 0.03)",
    "glow_secondary": "rgba(17, 24, 39, 0.02)",
    "shadow": "0 1px 2px rgba(17, 24, 39, .04), 0 4px 14px rgba(17, 24, 39, .03)",
    "shadow_hover": "0 4px 12px rgba(17, 24, 39, .06), 0 10px 22px rgba(5, 150, 105, .06)",
}

DARK_TOKENS: Dict[str, Any] = {
    "mode": "dark",
    "bg": "#0F1115",
    "card": "#181B20",
    "card_border": "#2A2F38",
    "sidebar": "#13161B",
    "text_primary": "#F9FAFB",
    "text_secondary": "#D1D5DB",
    "text_muted": "#9CA3AF",
    "accent": "#10B981",
    "accent_hover": "#059669",
    "accent_secondary": "#34D399",
    "accent_soft": "#064E3B",
    "success": "#34D399",
    "success_soft": "#064E3B",
    "warning": "#FBBF24",
    "warning_soft": "#451A03",
    "danger": "#F87171",
    "danger_soft": "#450A0A",
    "info": "#A78BFA",
    "info_soft": "#2E1065",
    "neutral_soft": "#1F242D",
    "heatmap_matched": "#10B981",
    "heatmap_matched_text": "#FFFFFF",
    "heatmap_missing": "#1F242D",
    "heatmap_missing_text": "#6B7280",
    "family_skills_primary": "#10B981",
    "family_skills_secondary": "#6EE7B7",
    "family_similarity_primary": "#8B5CF6",
    "family_similarity_secondary": "#C4B5FD",
    "family_background_primary": "#F59E0B",
    "family_background_mid": "#FBBF24",
    "family_background_light": "#FDE68A",
    "family_evidence_primary": "#9CA3AF",
    "family_evidence_secondary": "#6B7280",
    "white": "#FFFFFF",
    "hero_grad_start": "#181B20",
    "hero_grad_mid": "#181B20",
    "hero_grad_end": "#1D2128",
    "hero_pill_bg": "#1F242D",
    "hero_pill_border": "#2A2F38",
    "zebra_tint": "rgba(255, 255, 255, 0.025)",
    "gridline": "rgba(156, 163, 175, 0.18)",
    "focus_ring": "rgba(16, 185, 129, 0.40)",
    "glow": "rgba(16, 185, 129, 0.05)",
    "glow_secondary": "rgba(255, 255, 255, 0.02)",
    "shadow": "0 2px 6px rgba(0, 0, 0, .28), 0 10px 26px rgba(0, 0, 0, .34)",
    "shadow_hover": "0 8px 20px rgba(0, 0, 0, .38), 0 14px 32px rgba(16, 185, 129, .12)",
}

# Preserve backward-compatible alias used across modules
ACCENT_COLOR = LIGHT_TOKENS["accent"]

_SVG_ICONS: Dict[str, str] = {
    "grid": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>'
    ),
    "layers": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "sliders": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/></svg>'
    ),
    "users": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
        '<path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "chart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
    ),
    "check": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "file": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
    "clock": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
    ),
    "cpu": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>'
    ),
}


def get_svg_icon(name: str, color_css: str = "var(--hireiq-accent)") -> str:
    svg = _SVG_ICONS.get(name, _SVG_ICONS["grid"])
    return f'<span class="hireiq-icon" style="color: {color_css};">{svg}</span>'


def is_dark_theme() -> bool:
    """Safely detects active Streamlit theme mode without failing outside runtime."""
    try:
        ctx = getattr(st, "context", None)
        theme_info = getattr(ctx, "theme", None)
        if theme_info is not None:
            t_type = getattr(theme_info, "type", None) or (
                theme_info.get("type") if isinstance(theme_info, dict) else None
            )
            if isinstance(t_type, str) and t_type.lower() == "dark":
                return True
    except Exception:
        pass
    return False


def get_theme_tokens(dark: Optional[bool] = None) -> Dict[str, Any]:
    """Returns LIGHT_TOKENS or DARK_TOKENS dictionary for CSS and Plotly consumers."""
    use_dark = is_dark_theme() if dark is None else bool(dark)
    return dict(DARK_TOKENS if use_dark else LIGHT_TOKENS)


def get_plotly_template(tokens: Optional[Dict[str, Any]] = None) -> go.layout.Template:
    """Builds the unified transparent Plotly template matching active design tokens."""
    t = tokens or get_theme_tokens()
    return go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family=FONT_UI,
                size=13,
                color=t["text_primary"],
            ),
            hoverlabel=dict(
                bgcolor=t["card"],
                bordercolor=t["card_border"],
                font=dict(
                    family=FONT_UI,
                    size=12,
                    color=t["text_primary"],
                ),
            ),
            margin=dict(l=8, r=8, t=8, b=8),
            xaxis=dict(automargin=True),
            yaxis=dict(automargin=True),
            colorway=[
                t["accent"],
                t["success"],
                t["warning"],
                t["family_evidence_primary"],
                t["family_background_mid"],
            ],
        )
    )


def _css_vars_block(t: Dict[str, Any]) -> str:
    return (
        f"--hireiq-bg: {t['bg']};"
        f"--hireiq-card: {t['card']};"
        f"--hireiq-border: {t['card_border']};"
        f"--hireiq-sidebar: {t['sidebar']};"
        f"--hireiq-text: {t['text_primary']};"
        f"--hireiq-text-secondary: {t['text_secondary']};"
        f"--hireiq-text-muted: {t['text_muted']};"
        f"--hireiq-accent: {t['accent']};"
        f"--hireiq-accent-hover: {t['accent_hover']};"
        f"--hireiq-accent-secondary: {t['accent_secondary']};"
        f"--hireiq-accent-soft: {t['accent_soft']};"
        f"--hireiq-success: {t['success']};"
        f"--hireiq-success-soft: {t['success_soft']};"
        f"--hireiq-warning: {t['warning']};"
        f"--hireiq-warning-soft: {t['warning_soft']};"
        f"--hireiq-danger: {t['danger']};"
        f"--hireiq-danger-soft: {t['danger_soft']};"
        f"--hireiq-info: {t['info']};"
        f"--hireiq-info-soft: {t['info_soft']};"
        f"--hireiq-neutral-soft: {t['neutral_soft']};"
        f"--hireiq-hero-start: {t['hero_grad_start']};"
        f"--hireiq-hero-mid: {t['hero_grad_mid']};"
        f"--hireiq-hero-end: {t['hero_grad_end']};"
        f"--hireiq-hero-pill-bg: {t['hero_pill_bg']};"
        f"--hireiq-hero-pill-border: {t['hero_pill_border']};"
        f"--hireiq-zebra: {t['zebra_tint']};"
        f"--hireiq-focus-ring: {t['focus_ring']};"
        f"--hireiq-glow: {t['glow']};"
        f"--hireiq-glow-2: {t['glow_secondary']};"
        f"--hireiq-shadow: {t['shadow']};"
        f"--hireiq-shadow-hover: {t['shadow_hover']};"
        f"--hireiq-white: {t['white']};"
    )


def inject_theme_css():
    active = get_theme_tokens()
    active_vars = _css_vars_block(active)
    dark_vars = _css_vars_block(DARK_TOKENS)
    st.markdown(
        f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

  :root {{
    {active_vars}
    --hireiq-space-1: 8px;
    --hireiq-space-2: 16px;
    --hireiq-space-3: 24px;
    --hireiq-radius: 16px;
    --hireiq-transition: 150ms cubic-bezier(0.22, 1, 0.36, 1);
  }}

  [data-theme="dark"], .stApp[data-theme="dark"] {{
    {dark_vars}
  }}

  html, body, .stApp, [class*="css"] {{
    font-family: {FONT_UI};
    color: var(--hireiq-text);
  }}

  code, pre, .hireiq-mono {{
    font-family: {FONT_MONO} !important;
  }}

  /* Warm Cream canvas + soft top glow */
  .stApp {{
    background-color: var(--hireiq-bg);
    background-image:
      radial-gradient(ellipse 75% 38% at 30% 0%, var(--hireiq-glow) 0%, transparent 72%),
      radial-gradient(ellipse 65% 34% at 85% 0%, var(--hireiq-glow-2) 0%, transparent 72%);
  }}

  .block-container {{
    padding-top: var(--hireiq-space-2);
    padding-bottom: var(--hireiq-space-3);
    max-width: 1280px;
  }}

  /* Warm Cream Sidebar */
  [data-testid="stSidebar"] {{
    background-color: var(--hireiq-sidebar);
    border-right: 1px solid var(--hireiq-border);
  }}
  [data-testid="stSidebar"] [data-testid="stExpander"] {{
    background-color: var(--hireiq-card);
    border: 1px solid var(--hireiq-border);
    border-radius: var(--hireiq-radius);
    box-shadow: var(--hireiq-shadow);
    margin-bottom: var(--hireiq-space-2);
  }}

  .hireiq-icon {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    vertical-align: middle;
    line-height: 1;
  }}

  /* Hero top bar: Warm Cream-to-White card with terracotta-bronze left border */
  .hireiq-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: var(--hireiq-space-2);
    padding: 18px 24px;
    border: 1px solid var(--hireiq-border);
    border-left: 4px solid var(--hireiq-accent);
    border-radius: var(--hireiq-radius);
    background: linear-gradient(120deg, var(--hireiq-hero-start) 0%, var(--hireiq-hero-mid) 55%, var(--hireiq-hero-end) 100%);
    box-shadow: var(--hireiq-shadow);
    margin-bottom: var(--hireiq-space-2);
  }}
  .hireiq-brand {{
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--hireiq-text);
  }}
  .hireiq-brand-dot {{
    color: var(--hireiq-accent);
  }}
  .hireiq-brand-sub {{
    font-size: 13px;
    font-weight: 500;
    color: var(--hireiq-text-secondary);
    margin-left: 12px;
  }}
  .hireiq-meta-group {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--hireiq-space-1);
  }}
  .hireiq-meta-pill {{
    padding: 5px 13px;
    border-radius: 9999px;
    background: var(--hireiq-hero-pill-bg);
    border: 1px solid var(--hireiq-hero-pill-border);
    font-size: 12px;
    font-weight: 600;
    color: var(--hireiq-text-secondary);
    transition: all var(--hireiq-transition);
  }}
  .hireiq-meta-accent {{
    background: var(--hireiq-accent);
    color: var(--hireiq-white);
    border-color: var(--hireiq-accent);
  }}

  /* KPI Grid & Cards (crisp white on cream canvas) */
  .hireiq-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--hireiq-space-2);
    margin-bottom: var(--hireiq-space-2);
  }}
  .hireiq-kpi-card {{
    background: var(--hireiq-card);
    border: 1px solid var(--hireiq-border);
    border-top: 3px solid var(--hireiq-accent);
    border-radius: var(--hireiq-radius);
    box-shadow: var(--hireiq-shadow);
    padding: 18px 22px;
    transition: transform var(--hireiq-transition), box-shadow var(--hireiq-transition);
  }}
  .hireiq-kpi-card:hover {{
    transform: translateY(-2px);
    box-shadow: var(--hireiq-shadow-hover);
  }}
  .hireiq-kpi-head {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .hireiq-kpi-dot {{
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    display: inline-block;
    flex-shrink: 0;
  }}
  .hireiq-kpi-label {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--hireiq-text-muted);
  }}
  .hireiq-kpi-val {{
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
    color: var(--hireiq-text);
  }}
  .hireiq-kpi-sub {{
    font-size: 13px;
    color: var(--hireiq-text-secondary);
    margin-top: 6px;
  }}

  /* Bordered Streamlit card containers ONLY */
  [data-testid="stVerticalBlockBorderWrapper"]:has(.hireiq-card-anchor):not(:has([data-testid="stHorizontalBlock"])) {{
    background: var(--hireiq-card) !important;
    border: 1px solid var(--hireiq-border) !important;
    border-radius: var(--hireiq-radius) !important;
    box-shadow: var(--hireiq-shadow) !important;
    padding: 20px 24px !important;
  }}
  .hireiq-card-anchor {{
    display: none;
  }}

  /* Section panel & titles */
  .hireiq-panel {{
    background: var(--hireiq-card);
    border: 1px solid var(--hireiq-border);
    border-left: 4px solid var(--hireiq-accent);
    border-radius: var(--hireiq-radius);
    box-shadow: var(--hireiq-shadow);
    padding: 20px 24px;
    margin-bottom: var(--hireiq-space-2);
  }}
  .hireiq-panel-title {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 16px;
    font-weight: 700;
    color: var(--hireiq-text);
    margin-bottom: 4px;
  }}
  .hireiq-panel-sub {{
    font-size: 13px;
    color: var(--hireiq-text-secondary);
    margin-bottom: 12px;
  }}
  .hireiq-chart-caption {{
    font-size: 13px;
    color: var(--hireiq-text-muted);
    margin-top: 6px;
  }}
  .hireiq-section-hdr {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 18px;
    font-weight: 700;
    color: var(--hireiq-text);
    margin: 12px 0 8px 0;
  }}

  /* Pill Tabs */
  [data-testid="stSegmentedControl"] > div {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    gap: 8px;
    padding: 4px 0;
  }}
  [data-testid="stSegmentedControl"] button {{
    border-radius: 9999px !important;
    border: 1px solid var(--hireiq-border) !important;
    background: var(--hireiq-card) !important;
    color: var(--hireiq-text-secondary) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 6px 16px !important;
    transition: all var(--hireiq-transition) !important;
  }}
  [data-testid="stSegmentedControl"] button p,
  [data-testid="stSegmentedControl"] button span {{
    color: inherit !important;
  }}
  [data-testid="stSegmentedControl"] button:hover {{
    background: var(--hireiq-accent-soft) !important;
    color: var(--hireiq-accent) !important;
    border-color: var(--hireiq-accent) !important;
  }}
  .stApp [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"],
  .stApp [data-testid="stSegmentedControl"] button[aria-checked="true"],
  .stApp [data-testid="stSegmentedControl"] button[aria-selected="true"] {{
    background: var(--hireiq-accent) !important;
    color: var(--hireiq-white) !important;
    border-color: var(--hireiq-accent) !important;
  }}

  [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid var(--hireiq-border) !important;
    padding-bottom: 6px;
  }}
  [data-baseweb="tab-list"] button[role="tab"] {{
    border-radius: 9999px !important;
    padding: 6px 16px !important;
    background: transparent !important;
    color: var(--hireiq-text-secondary) !important;
    font-weight: 600 !important;
    transition: all var(--hireiq-transition) !important;
  }}
  [data-baseweb="tab-list"] button[role="tab"]:hover {{
    background: var(--hireiq-accent-soft) !important;
    color: var(--hireiq-accent) !important;
  }}
  [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {{
    background: var(--hireiq-accent) !important;
    color: var(--hireiq-white) !important;
  }}
  [data-baseweb="tab-highlight"] {{
    display: none !important;
  }}

  /* Buttons */
  .stButton > button, .stDownloadButton > button {{
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    transition: all var(--hireiq-transition) !important;
  }}
  .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
    background: var(--hireiq-accent) !important;
    color: var(--hireiq-white) !important;
    border: 1px solid var(--hireiq-accent) !important;
  }}
  .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
    background: var(--hireiq-accent-hover) !important;
    border-color: var(--hireiq-accent-hover) !important;
  }}
  .stButton > button:not([kind="primary"]), .stDownloadButton > button:not([kind="primary"]) {{
    background: var(--hireiq-card) !important;
    color: var(--hireiq-accent) !important;
    border: 1px solid var(--hireiq-accent) !important;
  }}
  .stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:not([kind="primary"]):hover {{
    background: var(--hireiq-accent-soft) !important;
  }}

  /* Tables & Dataframes */
  [data-testid="stDataFrame"] {{
    border: 1px solid var(--hireiq-border);
    border-radius: var(--hireiq-radius);
    overflow: hidden;
    background: var(--hireiq-card);
    box-shadow: var(--hireiq-shadow);
  }}
  thead th {{
    background-color: var(--hireiq-accent-soft) !important;
    color: var(--hireiq-text) !important;
  }}
  tbody tr:nth-child(even) {{
    background-color: var(--hireiq-zebra) !important;
  }}

  [data-testid="stSpinner"] > div > div {{
    border-top-color: var(--hireiq-accent) !important;
  }}

  button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {{
    outline: none !important;
    box-shadow: 0 0 0 3px var(--hireiq-focus-ring) !important;
  }}

  /* Skill chips & Soft Tier Badges */
  .hireiq-chip {{
    display: inline-block;
    padding: 4px 11px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 600;
    margin: 3px;
    border: 1px solid transparent;
    transition: all var(--hireiq-transition);
  }}
  .hireiq-chip-matched {{
    background: var(--hireiq-success-soft);
    color: var(--hireiq-success);
  }}
  .hireiq-chip-missing {{
    background: var(--hireiq-neutral-soft);
    color: var(--hireiq-text-secondary);
    border-color: var(--hireiq-border);
  }}
  .hireiq-chip-neutral {{
    background: var(--hireiq-accent-soft);
    color: var(--hireiq-accent);
  }}

  .hireiq-tier-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 700;
  }}
  .hireiq-tier-strong {{
    background: var(--hireiq-success-soft);
    color: var(--hireiq-success);
  }}
  .hireiq-tier-qualified {{
    background: var(--hireiq-info-soft);
    color: var(--hireiq-info);
  }}
  .hireiq-tier-review {{
    background: var(--hireiq-warning-soft);
    color: var(--hireiq-warning);
  }}
  .hireiq-tier-low {{
    background: var(--hireiq-neutral-soft);
    color: var(--hireiq-text-secondary);
  }}

  .hireiq-resume-box {{
    border: 1px solid var(--hireiq-border);
    border-radius: var(--hireiq-radius);
    padding: 20px 24px;
    background: var(--hireiq-card);
    box-shadow: var(--hireiq-shadow);
    font-size: 14px;
    line-height: 1.65;
    max-height: 360px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  mark.hireiq-hl {{
    background: var(--hireiq-accent-soft);
    color: var(--hireiq-accent);
    border-bottom: 2px solid var(--hireiq-accent);
    padding: 0 4px;
    border-radius: 4px;
    font-weight: 600;
  }}

  .hireiq-why-box {{
    border: 1px solid var(--hireiq-border);
    border-left: 4px solid var(--hireiq-accent);
    padding: 16px 20px;
    background: var(--hireiq-card);
    border-radius: var(--hireiq-radius);
    box-shadow: var(--hireiq-shadow);
    font-size: 14px;
    margin-bottom: var(--hireiq-space-2);
  }}

  .hireiq-empty-box {{
    background: var(--hireiq-card);
    border: 1px dashed var(--hireiq-border);
    border-radius: var(--hireiq-radius);
    padding: 28px 24px;
    text-align: center;
    margin-bottom: var(--hireiq-space-2);
  }}
  .hireiq-empty-title {{
    font-size: 15px;
    font-weight: 700;
    color: var(--hireiq-text);
    margin-bottom: 6px;
  }}
  .hireiq-empty-sub {{
    font-size: 13px;
    color: var(--hireiq-text-secondary);
    margin-bottom: 10px;
  }}
  .hireiq-empty-action {{
    font-size: 13px;
    font-weight: 600;
    color: var(--hireiq-accent);
  }}

  @media (max-width: 768px) {{
    .hireiq-topbar {{ flex-direction: column; align-items: flex-start; }}
    .hireiq-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    [data-testid="stHorizontalBlock"] {{ flex-direction: column !important; }}
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, icon_name: str = "grid"):
    icon_html = get_svg_icon(icon_name)
    st.markdown(
        f'<div class="hireiq-section-hdr">{icon_html}<span>{escape_html(title)}</span></div>',
        unsafe_allow_html=True,
    )


def render_top_bar(
    role_title: str,
    pool_size: int,
    anonymous_mode: bool,
    hero_text: str = "Screen and rank resumes against your job description with clear skill and score breakdowns.",
):
    anon_badge = (
        '<span class="hireiq-meta-pill hireiq-meta-accent">Anonymous Mode ON</span>'
        if anonymous_mode
        else ""
    )
    st.markdown(
        f"""
<div class="hireiq-topbar">
  <div>
    <span class="hireiq-brand">Hire<span class="hireiq-brand-dot">IQ</span></span>
    <span class="hireiq-brand-sub">{escape_html(hero_text)}</span>
  </div>
  <div class="hireiq-meta-group">
    <span class="hireiq-meta-pill">Role: {escape_html(role_title)}</span>
    <span class="hireiq-meta-pill">Pool: {int(pool_size)} candidates</span>
    {anon_badge}
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(items: List[Tuple[Any, ...]]):
    """
    Renders a 4-column responsive KPI grid with warm top accent borders.
    Each item is (label, value, sub) or (label, value, sub, tone).
    """
    tone_val_css = {
        "primary": "var(--hireiq-text)",
        "accent": "var(--hireiq-accent)",
        "success": "var(--hireiq-success)",
        "info": "var(--hireiq-info)",
        "warning": "var(--hireiq-warning)",
    }
    tone_accent_css = {
        "primary": "var(--hireiq-border)",
        "accent": "var(--hireiq-accent)",
        "success": "var(--hireiq-success)",
        "info": "var(--hireiq-info)",
        "warning": "var(--hireiq-warning)",
    }

    cards_html = []
    for idx, item in enumerate(items):
        label, value, sub = item[0], item[1], item[2]
        tone = item[3] if len(item) > 3 else "primary"
        val_color = tone_val_css.get(tone, "var(--hireiq-text)")
        top_color = tone_accent_css.get(tone, "var(--hireiq-border)")
        dot_color = top_color if top_color != "var(--hireiq-border)" else "var(--hireiq-text-muted)"
        sub_html = f'<div class="hireiq-kpi-sub">{escape_html(sub)}</div>' if sub else ""
        cards_html.append(
            f'<div class="hireiq-kpi-card" style="border-top-color:{top_color};">'
            f'<div class="hireiq-kpi-head">'
            f'<span class="hireiq-kpi-dot" style="background:{dot_color};"></span>'
            f'<span class="hireiq-kpi-label">{escape_html(label)}</span>'
            f'</div>'
            f'<div class="hireiq-kpi-val" style="color:{val_color};">{escape_html(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="hireiq-kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_tier_badge(rating: str, capped: bool = False) -> str:
    cls_map = {
        "Strong Candidate": "hireiq-tier-strong",
        "Qualified": "hireiq-tier-qualified",
        "Under Review": "hireiq-tier-review",
        "Low Match": "hireiq-tier-low",
    }
    cls = cls_map.get(rating, "hireiq-tier-low")
    text = f"{rating} (Capped)" if capped else rating
    return f'<span class="hireiq-tier-pill {cls}">● {escape_html(text)}</span>'


def render_empty_state(title: str, message: str, action_hint: str = ""):
    action_html = f'<div class="hireiq-empty-action">{escape_html(action_hint)}</div>' if action_hint else ""
    st.markdown(
        f'<div class="hireiq-empty-box">'
        f'<div class="hireiq-empty-title">{escape_html(title)}</div>'
        f'<div class="hireiq-empty-sub">{escape_html(message)}</div>'
        f'{action_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_skill_chips(skills: list, variant: str = "matched", prefix: str = "✓ "):
    if not skills:
        return
    cls = {
        "matched": "hireiq-chip hireiq-chip-matched",
        "missing": "hireiq-chip hireiq-chip-missing",
        "neutral": "hireiq-chip hireiq-chip-neutral",
    }.get(variant, "hireiq-chip hireiq-chip-neutral")
    html_str = "".join(
        f'<span class="{cls}">{escape_html(prefix)}{escape_html(str(s))}</span>'
        for s in skills
    )
    st.markdown(html_str, unsafe_allow_html=True)
