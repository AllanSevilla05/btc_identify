"""
Graph-based address feature fetcher.

For each address, fetches its recent transaction history from mempool.space
(/address/{addr}/txs — last 25 confirmed txs), extracts the 1-hop neighborhood,
and computes graph-level features used by Bank B.

Graph features:
  in_degree / out_degree / n_counterparties     — neighborhood size
  avg_inputs_per_tx / avg_outputs_per_tx        — structural tx patterns
  counterparty_concentration                    — Herfindahl-like (1.0 = peeling
                                                  chain, low = fan-out / mixing)
  self_churn_ratio                              — fraction of output value sent
                                                  back to self (change outputs)
  fraud_neighbor_count / fraud_exposure_ratio   — 1-hop proximity to known fraud
  has_fraud_neighbor                            — binary flag

Cache: JSON file mapping address → feature dict + neighbor list.
       Neighbor list is stored so fraud-neighbor features can be recomputed
       against any fraud set without re-fetching.
"""

import asyncio
import itertools
import json
import os
import random
import time
from collections import Counter
from datetime import datetime

import aiohttp
import numpy as np
import pandas as pd

_PRIMARY = os.environ.get("MEMPOOL_API", "")
API_POOL = ([_PRIMARY] if _PRIMARY else []) + [
    "https://blockstream.info/api",
    "https://mempool.space/api",
]


class GraphLookup:
    """
    Fetch and cache transaction-graph features for Bitcoin addresses.

    Cache is a JSON file: {address: {feature_dict, neighbors: [...]}}
    """

    def __init__(self, cache_path="data/processed/graph_cache.json"):
        self.cache_path = cache_path
        self._cache = self._load_cache()
        print(f"GraphLookup — {len(self._cache):,} addresses cached")


    # Cache helpers
   

    def _load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path) as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump(self._cache, f)

    
    # Feature extraction from raw tx list
    

    @staticmethod
    def _extract_features(address, txs):
        """
        From a list of raw transaction dicts (mempool.space /txs format),
        compute graph features and collect the neighbor list.
        """
        if not txs:
            return None

        in_addrs = set()    # unique senders to this address
        out_addrs = set()   # unique receivers from this address (excl. self)
        counterparty_freq = Counter()

        total_inputs = 0
        total_outputs = 0
        self_output_value = 0
        total_output_value = 0

        for tx in txs:
            vins = tx.get("vin", [])
            vouts = tx.get("vout", [])
            total_inputs += len(vins)
            total_outputs += len(vouts)

            is_sender = any(
                (vin.get("prevout") or {}).get("scriptpubkey_address") == address
                for vin in vins
            )
            is_receiver = any(
                vout.get("scriptpubkey_address") == address
                for vout in vouts
            )

            if is_sender:
                for vout in vouts:
                    addr = vout.get("scriptpubkey_address")
                    val = vout.get("value", 0)
                    if addr:
                        total_output_value += val
                        if addr == address:
                            self_output_value += val
                        else:
                            out_addrs.add(addr)
                            counterparty_freq[addr] += 1

            if is_receiver:
                for vin in vins:
                    addr = (vin.get("prevout") or {}).get("scriptpubkey_address")
                    if addr and addr != address:
                        in_addrs.add(addr)
                        counterparty_freq[addr] += 1

        n_txs = len(txs)
        all_counterparties = in_addrs | out_addrs
        n_cp = len(all_counterparties)

        total_interactions = sum(counterparty_freq.values())
        if total_interactions > 0 and counterparty_freq:
            concentration = max(counterparty_freq.values()) / total_interactions
        else:
            concentration = 0.0

        self_churn = (
            self_output_value / total_output_value
            if total_output_value > 0 else 0.0
        )

        return {
            "in_degree": len(in_addrs),
            "out_degree": len(out_addrs),
            "n_counterparties": n_cp,
            "avg_inputs_per_tx": round(total_inputs / n_txs, 4),
            "avg_outputs_per_tx": round(total_outputs / n_txs, 4),
            "counterparty_concentration": round(concentration, 6),
            "self_churn_ratio": round(self_churn, 6),
            "n_txs_fetched": n_txs,
            "neighbors": list(all_counterparties),
            "fetched_at": datetime.now().isoformat(),
        }

     # Async fetch
    
    @staticmethod
    async def _fetch_one(session, address, semaphore, retries=6):
        base_cycle = itertools.cycle(API_POOL)
        base = next(base_cycle)

        for attempt in range(retries):
            url = f"{base}/address/{address}/txs"
            try:
                async with semaphore:
                    await asyncio.sleep(random.uniform(0, 0.15))
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=20)
                    ) as resp:
                        if resp.status == 429:
                            base = next(base_cycle)

                            # Longer cooldown on the final retry before giving up
                            if attempt == retries - 1:
                                wait = random.uniform(30, 60)
                                print(f"  429 on final retry — cooling down {wait:.1f}s before giving up")
                            else:
                                wait = (2 ** attempt) * 3 + random.uniform(0, 2)
                                print(f"  429 — rotating to {base}, waiting {wait:.1f}s")

                            await asyncio.sleep(wait)
                            continue
                        if resp.status != 200:
                            return address, None
                        txs = await resp.json()
                        features = GraphLookup._extract_features(address, txs)
                        return address, features
            except asyncio.TimeoutError:
                base = next(base_cycle)
                if attempt < retries - 1:
                    await asyncio.sleep(2)
            except Exception:
                if attempt < retries - 1:
                    await asyncio.sleep(1)
        return address, None

    async def bulk_lookup_async(self, addresses, concurrency=3, checkpoint_every=200):
        """
        Fetch graph features for a list of addresses.

        Returns dict: {address: feature_dict} for all successfully fetched addresses.
        Cached addresses are returned immediately without API calls.
        """
        uncached = [a for a in addresses if a not in self._cache]
        n_cached = len(addresses) - len(uncached)
        print(
            f"Graph bulk lookup: {len(addresses):,} total | "
            f"{n_cached:,} from cache | {len(uncached):,} to fetch "
            f"(concurrency={concurrency})"
        )

        new_count = 0
        failed = 0
        start = time.time()

        if uncached:
            semaphore = asyncio.Semaphore(concurrency)
            connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)

            async with aiohttp.ClientSession(connector=connector) as session:
                tasks = [
                    self._fetch_one(session, addr, semaphore)
                    for addr in uncached
                ]

                chunk_size = 200
                for i in range(0, len(tasks), chunk_size):
                    results = await asyncio.gather(*tasks[i:i + chunk_size])
                    for addr, features in results:
                        if features:
                            self._cache[addr] = features
                            new_count += 1
                        else:
                            failed += 1

                    if new_count > 0 and new_count % checkpoint_every < chunk_size:
                        self._save_cache()

                    done = min(i + chunk_size, len(uncached))
                    elapsed = time.time() - start
                    rate = done / elapsed if elapsed > 0 else 0
                    remaining = (len(uncached) - done) / rate / 60 if rate > 0 else 0
                    print(
                        f"  [{done:,}/{len(uncached):,}] "
                        f"ok={new_count:,} failed={failed} "
                        f"| {rate:.0f} addr/s | ~{remaining:.1f}min left"
                    )

        self._save_cache()
        elapsed = time.time() - start
        print(
            f"\nGraph fetch done in {elapsed:.1f}s — "
            f"{new_count:,} fetched, {n_cached:,} cached, {failed} failed"
        )

        return {a: self._cache[a] for a in addresses if a in self._cache}


# Feature engineering

def engineer_graph_features(addresses, graph_cache, known_fraud_set):
    """
    Build a DataFrame of graph features for the given addresses.

    Parameters
    ----------
    addresses       : list of str
    graph_cache     : dict  {address: feature_dict}  (from GraphLookup)
    known_fraud_set : set   Known fraud addresses only — NOT holdout.
                            Used for fraud-neighbor features.

    Returns
    -------
    pd.DataFrame, one row per address, with graph feature columns.
    Addresses not in graph_cache are zero-filled.
    """
    rows = []
    for addr in addresses:
        g = graph_cache.get(addr)
        if g is None:
            rows.append({
                "address": addr,
                "in_degree": 0, "out_degree": 0, "n_counterparties": 0,
                "avg_inputs_per_tx": 0.0, "avg_outputs_per_tx": 0.0,
                "counterparty_concentration": 0.0, "self_churn_ratio": 0.0,
                "n_txs_fetched": 0,
                "fraud_neighbor_count": 0,
                "fraud_exposure_ratio": 0.0,
                "has_fraud_neighbor": 0,
            })
            continue

        neighbors = set(g.get("neighbors", []))
        fraud_nbrs = len(neighbors & known_fraud_set)
        n_cp = g["n_counterparties"]

        rows.append({
            "address": addr,
            "in_degree": g["in_degree"],
            "out_degree": g["out_degree"],
            "n_counterparties": n_cp,
            "avg_inputs_per_tx": g["avg_inputs_per_tx"],
            "avg_outputs_per_tx": g["avg_outputs_per_tx"],
            "counterparty_concentration": g["counterparty_concentration"],
            "self_churn_ratio": g["self_churn_ratio"],
            "n_txs_fetched": g["n_txs_fetched"],
            "fraud_neighbor_count": fraud_nbrs,
            "fraud_exposure_ratio": fraud_nbrs / max(1, n_cp),
            "has_fraud_neighbor": int(fraud_nbrs > 0),
        })

    return pd.DataFrame(rows)
