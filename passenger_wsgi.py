"""Entry point for cPanel "Setup Python App" (Phusion Passenger).

Passenger speaks WSGI; FastAPI is an ASGI app, so a2wsgi adapts it. Passenger looks
for a module-level variable called `application`.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
os.environ.setdefault("MODEL_DIR", os.path.join(HERE, "models"))

from a2wsgi import ASGIMiddleware  # noqa: E402

from credit_risk.api import app  # noqa: E402

application = ASGIMiddleware(app)
