"""
On-chain address feature fetcher with local CSV caching.

Uses Blockstream Esplora API with async concurrency for fast lookups.
Drop-in replacement for the original OnchainLookup — same interface,
same engineer_features() function, ~10-50x faster.

Usage:
    from onchain_lookup import OnchainLookup, engineer_features
    import asyncio

    lookup = OnchainLookup(cache_path="data/processed/onchain_cache.csv")
    df = asyncio.run(lookup.bulk_lookup_async(address_list, concurrency=25, labels=labels))
    df_feat, feature_cols = engineer_features(df)
"""

import asyncio
import itertools
import os
import random
import time
from datetime import datetime

import aiohttp
import numpy as np
import pandas as pd

from src.utils import safe_request, get_address_type, address_entropy


# Swap to local node any time: "http://localhost:8999/api" Incase of 600GB Blockchain
_PRIMARY = os.environ.get("MEMPOOL_API", "")

# Free Esplora-compatible endpoints — rotated on 429
API_POOL = (
    [_PRIMARY] if _PRIMARY else []
) + [
    "https://blockstream.info/api",
    "https://mempool.space/api",
]
MEMPOOL_API = API_POOL[0]


CACHE_COLUMNS = [
    "address", "funded_txo_count", "spent_txo_count",
    "funded_txo_sum", "spent_txo_sum",
    "mempool_funded_count", "mempool_spent_count",
    "mempool_funded_sum", "mempool_spent_sum",
    "fetched_at",
]


class OnchainLookup:
    """
    Fetch and cache on-chain address statistics.

    Async-first: use bulk_lookup_async() for speed.
    bulk_lookup() is kept for backwards compatibility but is slow.
    """

    def __init__(self, cache_path="data/processed/onchain_cache.csv"):
        self.cache_path = cache_path
        self._load_cache()
        print(f"OnchainLookup — {len(self._cache_set):,} addresses cached")

    
    # Cache helpers
    

    def _load_cache(self):
        if os.path.exists(self.cache_path):
            df = pd.read_csv(self.cache_path)
            self._cache_set = set(df["address"].tolist())
            self._cache_df = df
        else:
            self._cache_set = set()
            self._cache_df = pd.DataFrame(columns=CACHE_COLUMNS)

    def _save_cache(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        self._cache_df.to_csv(self.cache_path, index=False)

    def _get_cached(self, address):
        if address not in self._cache_set:
            return None
        row = self._cache_df[self._cache_df["address"] == address]
        return row.iloc[0].to_dict() if len(row) > 0 else None

    def _add_to_cache_bulk(self, records):
        """Add multiple records to cache at once — much faster than one-by-one."""
        if not records:
            return
        new_df = pd.DataFrame(records)
        self._cache_df = pd.concat([self._cache_df, new_df], ignore_index=True)
        self._cache_set.update(r["address"] for r in records)

    
    # Async fetch
    

    @staticmethod
    def _parse_response(address, data):
        """Parse a raw Blockstream/mempool API response dict into a record."""
        chain = data.get("chain_stats", {})
        mempool = data.get("mempool_stats", {})
        return {
            "address": address,
            "funded_txo_count":    chain.get("funded_txo_count", 0),
            "spent_txo_count":     chain.get("spent_txo_count", 0),
            "funded_txo_sum":      chain.get("funded_txo_sum", 0),
            "spent_txo_sum":       chain.get("spent_txo_sum", 0),
            "mempool_funded_count": mempool.get("funded_txo_count", 0),
            "mempool_spent_count":  mempool.get("spent_txo_count", 0),
            "mempool_funded_sum":   mempool.get("funded_txo_sum", 0),
            "mempool_spent_sum":    mempool.get("spent_txo_sum", 0),
            "fetched_at": datetime.now().isoformat(),
        }

    @staticmethod
    async def _fetch_one(session, address, semaphore, retries=6, api_base=None):
        bases = [api_base] if api_base else list(API_POOL)
        base_cycle = itertools.cycle(bases)
        base = next(base_cycle)

        for attempt in range(retries):
            url = f"{base}/address/{address}"
            try:
                async with semaphore:
                    # Small random jitter to spread requests
                    await asyncio.sleep(random.uniform(0, 0.1))
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=15)
                    ) as resp:
                        if resp.status == 429:
                        
                            # Rotate to next API before retrying
                            base = next(base_cycle)

                            if attempt == retries - 1:
                                wait = random.uniform(30, 60)
                                print(f"  429 on final retry — cooling down {wait:.1f}s before giving up")
                            else:
                                wait = (2 ** attempt) * 3 + random.uniform(0, 2)
                                print(f"  429 — rotating to {base}, waiting {wait:.1f}s")

                            await asyncio.sleep(wait)
                            continue
                        if resp.status != 200:
                            return None
                        data = await resp.json()
                        return OnchainLookup._parse_response(address, data)
            except asyncio.TimeoutError:
                base = next(base_cycle)
                if attempt < retries - 1:
                    await asyncio.sleep(2)
            except Exception:
                if attempt < retries - 1:
                    await asyncio.sleep(1)
        return None

    async def bulk_lookup_async(
        self,
        addresses,
        concurrency=3,
        checkpoint_every=250,
        labels=None,
        api_base=None,
    ):
        """
        Fetch on-chain features for a list of addresses using async concurrency.

        Parameters
        ----------
        addresses      : list of str
        concurrency    : int  — parallel requests (10 is safe for public APIs,
                                 use 200+ for a local node)
        checkpoint_every : int — save cache every N new records
        labels         : dict or None — {address: fraud_label}

        Returns
        -------
        pd.DataFrame with raw on-chain columns + fraud_label if provided
        """
        # --- Split cached vs uncached ---
        uncached = [a for a in addresses if a not in self._cache_set]
        cached_records = [self._get_cached(a) for a in addresses if a in self._cache_set]
        cached_records = [r for r in cached_records if r is not None]

        print(
            f"Bulk async lookup: {len(addresses):,} total | "
            f"{len(cached_records):,} from cache | "
            f"{len(uncached):,} to fetch (concurrency={concurrency})"
        )

        # --- Fetch uncached addresses ---
        new_records = []
        failed = 0
        start = time.time()

        if uncached:
            semaphore = asyncio.Semaphore(concurrency)
            connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)

            async with aiohttp.ClientSession(connector=connector) as session:
                tasks = [
                    self._fetch_one(session, addr, semaphore, api_base=api_base)
                    for addr in uncached
                ]

                # Process with progress reporting
                chunk_size = 500
                for i in range(0, len(tasks), chunk_size):
                    chunk_results = await asyncio.gather(*tasks[i:i + chunk_size])

                    batch = []
                    for result in chunk_results:
                        if result:
                            batch.append(result)
                            new_records.append(result)
                        else:
                            failed += 1

                    # Bulk-add to cache and checkpoint
                    self._add_to_cache_bulk(batch)
                    if len(new_records) % checkpoint_every < chunk_size:
                        self._save_cache()

                    done = min(i + chunk_size, len(uncached))
                    elapsed = time.time() - start
                    rate = done / elapsed if elapsed > 0 else 0
                    remaining = (len(uncached) - done) / rate / 60 if rate > 0 else 0
                    print(
                        f"  [{done:,}/{len(uncached):,}] "
                        f"ok={len(new_records):,} failed={failed} "
                        f"| {rate:.0f} addr/s | ~{remaining:.1f}min left"
                    )

        self._save_cache()

        elapsed = time.time() - start
        print(
            f"\nDone in {elapsed:.1f}s — "
            f"{len(new_records):,} fetched, {len(cached_records):,} cached, "
            f"{failed} failed"
        )

        # --- Combine and attach labels ---
        all_records = cached_records + new_records
        if labels:
            for r in all_records:
                if r["address"] in labels:
                    r["fraud_label"] = labels[r["address"]]

        return pd.DataFrame(all_records)

    
    # Legacy sync interface (kept for backwards compatibility)
    

    def fetch_raw(self, address):
        """Synchronous single-address fetch. Use bulk_lookup_async() instead."""
        resp = safe_request(f"{MEMPOOL_API}/address/{address}", retries=2, delay=0.5)
        if not resp:
            return None
        try:
            return self._parse_response(address, resp.json())
        except Exception:
            return None

    def bulk_lookup(self, addresses, delay=0.3, checkpoint_every=200, labels=None):
        """
        Legacy synchronous lookup. Kept for compatibility.
        Consider switching to bulk_lookup_async() for 10-50x speedup.
        """
        total = len(addresses)
        results = []
        new_fetches = 0
        failed = 0
        start = time.time()

        uncached = [a for a in addresses if a not in self._cache_set]
        print(
            f"Bulk lookup (sync): {total:,} total | "
            f"{total - len(uncached):,} cached | {len(uncached):,} to fetch\n"
            f"Tip: use bulk_lookup_async() for ~{len(uncached) * delay / max(len(uncached) * delay / 25, 1):.0f}x speedup"
        )

        for i, addr in enumerate(addresses):
            if addr in self._cache_set:
                record = self._get_cached(addr)
            else:
                record = self.fetch_raw(addr)
                if record:
                    self._add_to_cache_bulk([record])
                    new_fetches += 1
                else:
                    failed += 1
                    continue
                time.sleep(delay)

            if record and labels and addr in labels:
                record["fraud_label"] = labels[addr]
            if record:
                results.append(record)

            if (i + 1) % 100 == 0:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                remaining = (total - i - 1) / rate / 60 if rate > 0 else 0
                print(
                    f"  [{i+1:,}/{total:,}] new={new_fetches} "
                    f"cached={i+1-new_fetches-failed} failed={failed} "
                    f"| {rate:.1f}/s | ~{remaining:.1f}min left"
                )

            if new_fetches > 0 and new_fetches % checkpoint_every == 0:
                self._save_cache()

        self._save_cache()
        elapsed = time.time() - start
        print(
            f"\nDone in {elapsed/60:.1f}min — "
            f"{len(results):,} ok, {failed} failed, {new_fetches} new API calls"
        )
        return pd.DataFrame(results)



# Feature engineering — unchanged from original


def engineer_features(df):
    """
    Engineer ML features from raw on-chain data.

    Input: DataFrame with columns from OnchainLookup
    Output: (df_with_features, feature_column_names)
    """
    df = df.copy()

    df["total_tx_count"] = df["funded_txo_count"] + df["spent_txo_count"]
    df["balance"] = df["funded_txo_sum"] - df["spent_txo_sum"]
    df["total_volume"] = df["funded_txo_sum"] + df["spent_txo_sum"]
    df["unspent_txo_count"] = df["funded_txo_count"] - df["spent_txo_count"]

    df["spend_ratio"] = np.where(
        df["funded_txo_sum"] > 0, df["spent_txo_sum"] / df["funded_txo_sum"], 0
    )
    df["tx_count_ratio"] = np.where(
        df["funded_txo_count"] > 0,
        df["spent_txo_count"] / df["funded_txo_count"], 0,
    )
    df["avg_funded_value"] = np.where(
        df["funded_txo_count"] > 0,
        df["funded_txo_sum"] / df["funded_txo_count"], 0,
    )
    df["avg_spent_value"] = np.where(
        df["spent_txo_count"] > 0,
        df["spent_txo_sum"] / df["spent_txo_count"], 0,
    )
    df["spend_vs_receive_size"] = np.where(
        df["avg_funded_value"] > 0,
        df["avg_spent_value"] / df["avg_funded_value"], 0,
    )

    df["has_mempool_activity"] = (
        (df["mempool_funded_count"] + df["mempool_spent_count"]) > 0
    ).astype(int)
    df["mempool_total_count"] = df["mempool_funded_count"] + df["mempool_spent_count"]
    df["mempool_net_flow"] = df["mempool_funded_sum"] - df["mempool_spent_sum"]

    df["address_type"] = df["address"].apply(get_address_type)
    df["address_length"] = df["address"].str.len()
    df["is_bech32"] = (df["address_type"] == "bech32").astype(int)
    df["is_p2sh"] = (df["address_type"] == "p2sh").astype(int)
    df["is_legacy"] = (df["address_type"] == "legacy").astype(int)
    df["address_entropy"] = df["address"].apply(address_entropy)

    df["is_single_use"] = (df["total_tx_count"] <= 2).astype(int)
    df["is_dormant"] = ((df["balance"] > 0) & (df["spent_txo_count"] == 0)).astype(int)
    df["is_drained"] = ((df["funded_txo_sum"] > 0) & (df["balance"] == 0)).astype(int)

    q95 = df["total_tx_count"].quantile(0.95) if len(df) > 10 else 100
    df["is_high_volume"] = (df["total_tx_count"] > q95).astype(int)
    df["balance_per_tx"] = np.where(
        df["total_tx_count"] > 0, df["balance"] / df["total_tx_count"], 0
    )

    for col in [
        "funded_txo_sum", "spent_txo_sum", "total_volume", "balance",
        "avg_funded_value", "avg_spent_value", "total_tx_count",
    ]:
        df[f"{col}_log"] = np.log1p(np.abs(df[col]))

    df = df.replace([np.inf, -np.inf], 0).fillna(0)

    exclude = {"address", "fraud_label", "address_type", "fetched_at"}
    feature_cols = [
        c for c in df.columns
        if c not in exclude
        and df[c].dtype in ["int64", "float64", "int32", "float32"]
    ]

    return df, feature_cols