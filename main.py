"""Root entrypoint for Vercel's Python framework preset.

The app itself lives in `api/index.py`; this module only re-exports it.

Two mechanisms can point Vercel at an app, and this project uses both on
purpose. `[tool.vercel] entrypoint` in pyproject.toml is the explicit one. This
file is the fallback: the preset also auto-detects an `app` in a module named
app.py / index.py / main.py / server.py / wsgi.py / asgi.py at the repository
root. Without one, detection finds nothing here -- `api/` is not on its search
path and `src/ui/app.py` is nested a level too deep -- and every route answers
FUNCTION_INVOCATION_FAILED with no traceback to read.
"""

from api.index import app

__all__ = ["app"]
