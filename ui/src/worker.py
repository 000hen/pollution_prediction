"""Cloudflare Worker: collect observations hourly and serve the latest forecast."""

import asyncio
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from js import Object
from pyodide.ffi import to_js
from workers import Response, WorkerEntrypoint, fetch

from forecast import (
    CWA_STATION_ID,
    SITE,
    build_payload,
    load_bundle,
    merge_history,
    parse_cwa,
    parse_moenv,
)

MOENV_URL = "https://data.moenv.gov.tw/api/v2/aqx_p_432"
CWA_URL = "https://opendata.cwa.gov.tw/api/v1/rest/datastore/O-A0001-001"
HISTORY_KEY = "history"
FORECAST_KEY = "forecast"

BUNDLE = load_bundle(Path(__file__).with_name("models.npz"))


async def fetch_observations(source, url, params, parse):
    """Return parsed observations, or nothing when this source is unavailable."""
    try:
        response = await fetch(f"{url}?{urlencode(params)}")
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return parse(json.loads(await response.text()))
    except Exception as error:
        # The request URL carries the API key, so only the error type is logged.
        detail = str(error) if isinstance(error, RuntimeError) else type(error).__name__
        print(json.dumps({"level": "error", "source": source, "error": detail}))
        return {}


def json_error(status, code, headers=None):
    return Response.json({"error": code}, status=status, headers=headers or {})


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        if urlsplit(request.url).path != "/api/forecast":
            return json_error(404, "not_found")
        if request.method != "GET":
            return json_error(405, "method_not_allowed", {"Allow": "GET"})

        client = request.headers.get("CF-Connecting-IP") or "unknown"
        key = to_js({"key": client}, dict_converter=Object.fromEntries)
        if not (await self.env.RATE_LIMITER.limit(key)).success:
            return json_error(429, "rate_limited", {"Retry-After": "60"})

        body = await self.env.STATE.get(FORECAST_KEY)
        if body is None:
            return json_error(503, "no_data", {"Retry-After": "1800"})
        return Response(
            body,
            headers={"Content-Type": "application/json", "Cache-Control": "public, max-age=60"},
        )

    async def scheduled(self, controller, env, ctx):
        stored, air, weather = await asyncio.gather(
            self.env.STATE.get(HISTORY_KEY),
            fetch_observations(
                "moenv",
                MOENV_URL,
                {
                    "api_key": self.env.MOENV_API_KEY,
                    "format": "json",
                    "limit": 10,
                    "filters": f"sitename,EQ,{SITE}",
                },
                parse_moenv,
            ),
            fetch_observations(
                "cwa",
                CWA_URL,
                {
                    "Authorization": self.env.CWA_API_KEY,
                    "format": "JSON",
                    "StationId": CWA_STATION_ID,
                },
                parse_cwa,
            ),
        )
        if not air and not weather:
            raise RuntimeError("both observation sources failed")

        history = merge_history(json.loads(stored) if stored else {}, air, weather)
        payload = build_payload(BUNDLE, history)
        await self.env.STATE.put(HISTORY_KEY, json.dumps(history))
        await self.env.STATE.put(FORECAST_KEY, json.dumps(payload, ensure_ascii=False))
        print(json.dumps({"level": "info", "ready_hours": payload["ready_hours"]}))
