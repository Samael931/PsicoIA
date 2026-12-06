"""Cadena hash append-only: cada evento liga al anterior."""

import hashlib
import json


def canonical(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_hash(previous: str, payload: dict) -> str:
    seed = f"{previous}|{canonical(payload)}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()


def verify_chain(rows: list[dict]) -> bool:
    previous = "genesis"
    for row in rows:
        if row["prev_hash"] != previous:
            return False
        if compute_hash(previous, json.loads(row["payload"])) != row["hash"]:
            return False
        previous = row["hash"]
    return True
