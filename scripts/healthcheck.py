"""
Container health check used by Docker HEALTHCHECK and docker-compose.

Exit code 0 only if GET /health answers 200 AND reports {"status": "healthy"}
(i.e. the API is up *and* the model is loaded). Uses only the standard library,
so the slim image does not need curl.

Usage:
    python scripts/healthcheck.py [url]
"""

import json
import os
import sys
import urllib.request

DEFAULT_URL = f"http://localhost:{os.getenv('PORT', '8000')}/health"


def main(url: str = DEFAULT_URL) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
            healthy = response.status == 200 and body.get("status") == "healthy"
    except Exception as e:  # noqa: BLE001 - any failure means unhealthy
        print(f"unhealthy: {e}")
        return 1
    print("healthy" if healthy else f"unhealthy: {body}")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
