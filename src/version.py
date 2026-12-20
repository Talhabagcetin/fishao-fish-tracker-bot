"""Single source of truth for the app version."""
APP_VERSION = "1.0.3"
APP_CHANNEL = "beta"


def display_version() -> str:
    """e.g. 'v1.0.0 Beta'."""
    return f"v{APP_VERSION} {APP_CHANNEL.capitalize()}".strip()
