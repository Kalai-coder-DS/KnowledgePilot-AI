"""Theme palettes and CSS injection.

Dark "Deep Teal" is the default (from the reference design).
Light "Ivory" uses the brief's ivory, forest green and copper palette.
"""

from __future__ import annotations

from importlib import resources

import streamlit as st

PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#071A1F",
        "bg-glow": "#0B2A30",
        "panel": "rgba(255, 255, 255, 0.05)",
        "border": "rgba(255, 255, 255, 0.10)",
        "accent": "#22D3EE",
        "accent-glow": "rgba(34, 211, 238, 0.35)",
        "on-accent": "#04262C",
        "teal-mid": "#14808F",
        "teal-deep": "#0E4F58",
        "text": "#E6F4F5",
        "text-2": "#8FB3B8",
        "success": "#34D399",
        "warning": "#FBBF24",
        "danger": "#F87171",
    },
    "light": {
        "bg": "#F5F2E9",
        "bg-glow": "#EFEADC",
        "panel": "#FFFFFF",
        "border": "#DDE5DC",
        "accent": "#173D32",
        "accent-glow": "rgba(23, 61, 50, 0.18)",
        "on-accent": "#FFFFFF",
        "teal-mid": "#B66C43",
        "teal-deep": "#DDE5DC",
        "text": "#26332E",
        "text-2": "#68766E",
        "success": "#2F7D57",
        "warning": "#B66C43",
        "danger": "#B42318",
    },
}

THEME_KEY = "kp_theme"


def current_theme() -> str:
    return st.session_state.get(THEME_KEY, "dark")


def palette(theme: str | None = None) -> dict[str, str]:
    return PALETTES[theme or current_theme()]


def _variables_css(colors: dict[str, str]) -> str:
    lines = [f"  --kp-{name}: {value};" for name, value in colors.items()]
    return ":root {\n" + "\n".join(lines) + "\n}"


def _light_overrides() -> str:
    # Streamlit's base theme is dark (config.toml); these rules re-colour core elements.
    c = PALETTES["light"]
    return f"""
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3
    {{ color: {c["text"]}; }}
    section[data-testid="stSidebar"] * {{ color: {c["text"]}; }}
    .stApp header {{ background: transparent; }}
    """


def apply_theme() -> None:
    css = resources.files("knowledgepilot.ui").joinpath("theme.css").read_text(encoding="utf-8")
    theme = current_theme()
    extra = _light_overrides() if theme == "light" else ""
    st.markdown(
        f"<style>{_variables_css(PALETTES[theme])}\n{css}\n{extra}</style>",
        unsafe_allow_html=True,  # static CSS only, never user or document content
    )
