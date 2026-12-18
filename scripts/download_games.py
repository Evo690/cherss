#!/usr/bin/env python3
"""Step 1 - download every public game of a chess.com player.

Uses the official public API (https://www.chess.com/news/view/published-data-api):
  /pub/player/{u}              profile
  /pub/player/{u}/stats        ratings per time class
  /pub/player/{u}/games/archives   list of monthly archives
  /pub/player/{u}/games/YYYY/MM    games of one month (JSON incl. full PGN + clocks)

Output
  <out>/games.jsonl   one game per line (chronological)
  <out>/profile.json  profile + latest ratings per time class
  <out>/archives/     cache of the monthly payloads (re-runs only re-fetch recent months)

Example
  python scripts/download_games.py --user uchihamadara_169 --out data/raw
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.chess.com/pub/player"


def get_json(session: requests.Session, url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 2 ** attempt
                print(f"  ! HTTP {r.status_code} for {url} - retrying in {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            r.raise_for_status()
        except requests.RequestException as e:  # network hiccup
            wait = 2 ** attempt
            print(f"  ! {e} - retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="chess.com username")
    ap.add_argument("--out", default="data/raw", help="output directory")
    ap.add_argument("--contact", default="", help="e-mail / URL put in the User-Agent (chess.com asks for it)")
    ap.add_argument("--refresh-months", type=int, default=2, help="always re-fetch the newest N months")
    args = ap.parse_args()

    user = args.user.strip().lower()
    out = Path(args.out)
    (out / "archives").mkdir(parents=True, exist_ok=True)

    s = requests.Session()
    s.headers.update({"User-Agent": f"player-clone-bot/1.0 (research; {args.contact or 'no-contact'})"})

    profile = get_json(s, f"{API}/{user}")
    if profile is None:
        sys.exit(f"Player '{user}' not found on chess.com")
    stats = get_json(s, f"{API}/{user}/stats") or {}

    ratings = {}
    for tc in ("bullet", "blitz", "rapid", "daily"):
        blk = stats.get(f"chess_{tc}")
        if blk and "last" in blk:
            ratings[tc] = {
                "rating": blk["last"]["rating"],
                "best": blk.get("best", {}).get("rating"),
                "record": blk.get("record"),
            }
    profile_out = {
        "username": profile.get("username", user),
        "url": profile.get("url"),
        "country": profile.get("country"),
        "joined": profile.get("joined"),
        "ratings": ratings,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    (out / "profile.json").write_text(json.dumps(profile_out, indent=2))
    print(f"Player: {profile_out['username']}")
    for tc, r in ratings.items():
        rec = r.get("record") or {}
        print(f"  {tc:7s} rating {r['rating']:>5}  (W {rec.get('win', 0)} / L {rec.get('loss', 0)} / D {rec.get('draw', 0)})")

    archives = (get_json(s, f"{API}/{user}/games/archives") or {}).get("archives", [])
    print(f"{len(archives)} monthly archives")

    games = []
    for i, url in enumerate(archives):
        ym = "-".join(url.split("/")[-2:])
        cache = out / "archives" / f"{ym}.json"
        fresh = i >= len(archives) - args.refresh_months
        if cache.exists() and not fresh:
            payload = json.loads(cache.read_text())
        else:
            payload = get_json(s, url) or {"games": []}
            cache.write_text(json.dumps(payload))
            time.sleep(0.3)  # be polite
        month_games = payload.get("games", [])
        print(f"  {ym}: {len(month_games):4d} games")
        for g in month_games:
            if not g.get("pgn"):
                continue
            games.append(
                {
                    "url": g.get("url"),
                    "uuid": g.get("uuid"),
                    "end_time": g.get("end_time"),
                    "time_class": g.get("time_class"),
                    "time_control": g.get("time_control"),
                    "rules": g.get("rules"),
                    "rated": g.get("rated"),
                    "white": g.get("white"),
                    "black": g.get("black"),
                    "pgn": g["pgn"],
                }
            )

    games.sort(key=lambda g: g.get("end_time") or 0)
    with open(out / "games.jsonl", "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    by_class: dict[str, int] = {}
    for g in games:
        by_class[g["time_class"]] = by_class.get(g["time_class"], 0) + 1
    print(f"\nSaved {len(games)} games -> {out / 'games.jsonl'}")
    print("By time class:", by_class)


if __name__ == "__main__":
    main()
