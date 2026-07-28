from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone
from data.sources.schwab_accounts import SchwabAccounts

class _FakeAuth:
    def get_access_token(self):
        return "TESTTOKEN"

def test_module_is_get_only():
    src = Path("data/sources/schwab_accounts.py").read_text()
    for verb in ("requests.post", "requests.put", "requests.delete", ".patch("):
        assert verb not in src, f"forbidden mutating call {verb} in read-only client"

@patch("data.sources.schwab_accounts.requests.get")
def test_transactions_hits_readonly_endpoint(mock_get):
    mocks = [
        MagicMock(status_code=200, json=lambda: [{"hashValue": "HASH1", "accountNumber": "12345678"}]),
        MagicMock(status_code=200, json=lambda: [{"activityId": 1}]),
    ]
    mock_get.side_effect = mocks
    for m in mocks:
        m.raise_for_status = lambda: None
    acc = SchwabAccounts(auth=_FakeAuth())
    txns = acc.transactions(datetime(2026,7,20,tzinfo=timezone.utc),
                            datetime(2026,7,27,tzinfo=timezone.utc))
    assert txns == [{"activityId": 1}]
    called_url = mock_get.call_args_list[1].args[0]
    assert "/accounts/HASH1/transactions" in called_url
