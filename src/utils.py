"""
Shared utility functions for the BTC Fraud Identifier project.
"""

import time
import numpy as np
import requests


def safe_request(url, params=None, headers=None, retries=3, delay=1, timeout=30):
    """Make an HTTP request with retry logic and rate limiting."""
    default_headers = {
        "User-Agent": "BTC-Fraud-Research/2.0 (Academic Research Project)"
    }
    if headers:
        default_headers.update(headers)

    for attempt in range(retries):
        try:
            resp = requests.get(
                url, params=params, headers=default_headers, timeout=timeout
            )
            if resp.status_code == 200:
                return resp
            elif resp.status_code == 429:
                wait = delay * (2 ** attempt)
                time.sleep(wait)
            else:
                time.sleep(delay)
        except requests.exceptions.RequestException:
            time.sleep(delay)
    return None


def satoshi_to_btc(satoshi):
    return satoshi / 1e8


def is_valid_btc_address(addr):
    """Basic validation for Bitcoin addresses."""
    if not addr or not isinstance(addr, str):
        return False
    addr = addr.strip()
    if addr.startswith("1") and 25 <= len(addr) <= 34:
        return True
    if addr.startswith("3") and 25 <= len(addr) <= 34:
        return True
    if addr.startswith("bc1") and 39 <= len(addr) <= 62:
        return True
    return False


def get_address_type(addr):
    if not isinstance(addr, str):
        return "unknown"
    if addr.startswith("bc1"):
        return "bech32"
    elif addr.startswith("3"):
        return "p2sh"
    elif addr.startswith("1"):
        return "legacy"
    return "unknown"


def address_entropy(addr):
    """Compute Shannon entropy of an address string."""
    if not addr or not isinstance(addr, str):
        return 0.0
    length = len(addr)
    return -sum(
        (addr.count(c) / length) * np.log2(addr.count(c) / length)
        for c in set(addr)
        if addr.count(c) > 0
    )
