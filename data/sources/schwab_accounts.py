from __future__ import annotations
import os
import time
from datetime import datetime
from typing import List, Optional

import requests

from data.sources.schwab_auth import SchwabAuth

_BASE = "https://api.schwabapi.com/trader/v1"
_FMT = "%Y-%m-%dT%H:%M:%S.000Z"

class SchwabAccounts:
    """Read-only Schwab Accounts & Trading client. GET requests only."""

    def __init__(self, auth: Optional[SchwabAuth] = None) -> None:
        self._auth = auth or SchwabAuth(
            client_id=os.environ["SCHWAB_ACCOUNT_CLIENT_ID"],
            client_secret=os.environ["SCHWAB_ACCOUNT_CLIENT_SECRET"],
            callback_url=os.environ["SCHWAB_CALLBACK_URL"],
            token_path=os.environ["SCHWAB_ACCOUNT_TOKEN_PATH"],
        )
        self._hash_cache: Optional[List[dict]] = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._auth.get_access_token()}"}

    def _get(self, url: str, params: Optional[dict] = None) -> object:
        for attempt in range(4):
            r = requests.get(url, headers=self._headers(), params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Schwab accounts: rate-limited after retries")

    def account_hashes(self) -> List[dict]:
        if self._hash_cache is None:
            self._hash_cache = self._get(f"{_BASE}/accounts/accountNumbers")
        return self._hash_cache

    def _default_hash(self) -> str:
        return self.account_hashes()[0]["hashValue"]

    def transactions(self, start: datetime, end: datetime, types: str = "TRADE",
                     account_hash: Optional[str] = None) -> List[dict]:
        h = account_hash or self._default_hash()
        params = {"startDate": start.strftime(_FMT), "endDate": end.strftime(_FMT),
                  "types": types}
        return self._get(f"{_BASE}/accounts/{h}/transactions", params=params)

    def positions(self, account_hash: Optional[str] = None) -> dict:
        h = account_hash or self._default_hash()
        return self._get(f"{_BASE}/accounts/{h}", params={"fields": "positions"})
