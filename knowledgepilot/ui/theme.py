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
        "text-2": "#5B6961",
        "success": "#2A714E",
        "warning": "#9A5530",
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
    # Streamlit's base theme is dark (config.toml), so its widgets keep dark surfaces.
    # In light mode these rules re-colour text AND the widget surfaces, so text is never
    # dark-on-dark. (Interactive tables draw on a canvas and keep Streamlit's colours.)
    c = PALETTES["light"]
    field = (
        '[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],'
        ' [data-testid="stSelectbox"] div[aria-haspopup], [data-testid="stSelectbox"] > div > div,'
        ' [data-testid="stMultiSelect"] > div > div, [data-testid="stChatInput"],'
        ' [data-testid="stChatInputTextArea"], [data-testid="stChatInput"] > div,'
        ' [data-testid="stFileUploaderDropzone"],'
        " .stNumberInput input, .stDateInput input"
    )
    buttons = (
        '[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"],'
        ' [data-testid^="stBaseButton-pills"], [data-testid^="stBaseButton-segmented_control"],'
        ' [data-testid="stDownloadButton"] button:not([kind="primary"]),'
        ' [data-testid="stPageLink-NavLink"], [data-testid="stButtonGroup"] button'
    )
    return f"""
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp input, .stApp textarea, .stApp summary
    {{ color: {c["text"]}; }}
    section[data-testid="stSidebar"] * {{ color: {c["text"]}; }}
    section[data-testid="stSidebar"] small {{ color: {c["text-2"]}; }}
    .stApp header {{ background: transparent; }}
    {field} {{ background-color: {c["panel"]} !important; color: {c["text"]} !important;
      border-color: {c["border"]} !important; }}
    {field} * {{ background-color: transparent; color: {c["text"]}; }}
    .stApp input::placeholder, .stApp textarea::placeholder {{ color: {c["text-2"]} !important; }}
    {buttons} {{ background-color: {c["panel"]} !important; border: 1px solid {c["border"]}
      !important; }}
    {buttons} * {{ color: {c["text"]} !important; }}
    [data-testid^="stBaseButton-"][kind$="Active"],
    [data-testid^="stBaseButton-"][aria-checked="true"],
    [data-testid^="stBaseButton-"][aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[data-selected]
    {{ border-color: {c["accent"]} !important; background-color: {c["teal-deep"]} !important; }}
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"],
    [data-testid="stChatInputSubmitButton"]
    {{ background-color: {c["accent"]} !important; border-color: {c["accent"]} !important; }}
    [data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] *,
    [data-testid="stChatInputSubmitButton"] * {{ color: {c["on-accent"]} !important; }}
    [data-testid="stAlertContainer"] {{ background-color: {c["panel"]} !important;
      border: 1px solid {c["border"]}; border-left: 4px solid {c["accent"]}; }}
    [data-testid="stAlertContainer"] * {{ color: {c["text"]} !important; }}
    [data-testid="stBottom"], [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{ background: {c["bg"]} !important; }}
    [data-testid="stExpander"] details, [data-testid="stForm"]
    {{ background-color: {c["panel"]}; border-color: {c["border"]}; }}
    [data-testid="stTab"] p {{ color: {c["text-2"]}; }}
    [data-testid="stTab"][aria-selected="true"] p {{ color: {c["accent"]}; }}
    div[data-baseweb="popover"] *, ul[role="listbox"], ul[role="listbox"] li
    {{ background-color: {c["panel"]} !important; color: {c["text"]} !important; }}
    ul[role="listbox"] li:hover, ul[role="listbox"] li[aria-selected="true"]
    {{ background-color: {c["teal-deep"]} !important; }}
    [data-testid="stMultiSelectTagsContainer"] span[data-baseweb="tag"],
    [data-testid="stMultiSelect"] span[role="button"]
    {{ background-color: {c["accent"]} !important; }}
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] *
    {{ color: {c["on-accent"]} !important; }}
    .stApp code {{ background-color: {c["bg-glow"]}; color: {c["accent"]}; }}
    """


def apply_theme() -> None:
    css = resources.files("knowledgepilot.ui").joinpath("theme.css").read_text(encoding="utf-8")
    theme = current_theme()
    extra = _light_overrides() if theme == "light" else ""
    st.markdown(
        f"<style>{_variables_css(PALETTES[theme])}\n{css}\n{extra}</style>",
        unsafe_allow_html=True,  # static CSS only, never user or document content
    )
