"""
Reorganize and Load OI Pulse Data for Any Date(s)
------------------------------------------------
Reusable utility to ingest raw copy-pasted table data from OI Pulse for single or multiple trading dates.

Workflow:
1. Detects all dates (DD-MM-YYYY) automatically from the raw file content.
2. Extracts core readings: Date, Time, LTP, Strength (handling unicode minus and positive signs cleanly).
3. Reorganizes and interpolates to standard 1-minute descending records matching:
   Date,Time,LTP,Strength
   DD-MM-YYYY,15:16:00,LTP,Strength
   DD-MM-YYYY,15:15:00,LTP,Strength
   ...
   DD-MM-YYYY,09:15:00,LTP,Strength
4. Saves date-specific reorganized CSV: data/oipulse_<Date>_reorganized.csv.
5. Deletes existing records for detected dates from table 'oi_strength' in data/backtest.db.
6. Inserts the newly reorganized 1-minute records into 'oi_strength'.
7. Updates master cumulative data files data/oipulse_data_new.txt and data/oipulse_data.txt.
8. Verifies database integrity and outputs summary report.

Usage:
    python scripts/load_anyonedate_oipulse.py
    python scripts/load_anyonedate_oipulse.py data/OI_data_from_oct21_2026.txt
    python scripts/load_anyonedate_oipulse.py "C:/path/to/any_oipulse_raw_file.txt"
"""

import os
import re
import sys
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RAW = DATA_DIR / "OI_data_from_oct21_2026.txt"
DB_PATH = DATA_DIR / "backtest.db"
MASTER_1M_FILE = DATA_DIR / "oipulse_data_new.txt"
MASTER_3M_FILE = DATA_DIR / "oipulse_data.txt"


def parse_raw_oipulse_file(input_path: Path):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Pattern to match table row starts: row_idx, Date (DD-MM-YYYY), Time (HH:MM:SS), LTP
    pattern = re.compile(
        r"^\s*(\d+)\s+(\d{2}-\d{2}-\d{4})\s+(\d{2}:\d{2}:\d{2})\s+([\d\.,]+)",
        re.MULTILINE,
    )
    matches = list(pattern.finditer(text))

    records = []
    dates_found = []

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end]

        # Support both ASCII minus and unicode minus \u2212
        st_match = re.search(r"([+\-\u2212]?\d+%)", chunk)
        if st_match:
            st_val = st_match.group(1).replace("\u2212", "-")
            if not st_val.startswith("+") and not st_val.startswith("-") and st_val != "0%":
                st_val = "+" + st_val
        else:
            st_val = "0%"

        d_str = m.group(2).strip()
        t_str = m.group(3).strip()
        ltp_str = m.group(4).replace(",", "").strip()

        records.append((d_str, t_str, ltp_str, st_val))
        if d_str not in dates_found:
            dates_found.append(d_str)

    def parse_dt(d_str):
        try:
            return datetime.strptime(d_str, "%d-%m-%Y")
        except Exception:
            return datetime.min

    dates_found.sort(key=parse_dt)
    return records, dates_found


def build_1m_records(date_str: str, time_map: dict):
    sorted_times = sorted(time_map.keys())
    if not sorted_times:
        return []

    earliest_time_str = sorted_times[0]
    start_val = time_map[earliest_time_str]

    # Standard market grid: 09:15:00 to 15:16:00
    grid = []
    curr = datetime.strptime("09:15:00", "%H:%M:%S")
    end = datetime.strptime("15:16:00", "%H:%M:%S")
    while curr <= end:
        grid.append(curr.strftime("%H:%M:%S"))
        curr += timedelta(minutes=1)

    val_map = {}
    last_val = None

    for t_str in grid:
        if t_str in time_map:
            last_val = time_map[t_str]
        elif last_val is None:
            last_val = start_val
        val_map[t_str] = last_val

    # Produce rows sorted in DESCENDING order by Time
    rows_desc = []
    for t_str in reversed(grid):
        rows_desc.append({
            "Date": date_str,
            "Time": t_str,
            "LTP": float(val_map[t_str][0]),
            "Strength": val_map[t_str][1],
        })

    return rows_desc


def update_master_files(all_new_1m_rows: list, all_raw_records: list):
    """Update cumulative master files oipulse_data_new.txt and oipulse_data.txt."""
    if not all_new_1m_rows:
        return

    processed_dates = set(r["Date"] for r in all_new_1m_rows)

    # 1. Update oipulse_data_new.txt
    if MASTER_1M_FILE.exists():
        existing_df = pd.read_csv(MASTER_1M_FILE, dtype=str)
        filtered_df = existing_df[~existing_df["Date"].isin(processed_dates)]
    else:
        filtered_df = pd.DataFrame(columns=["Date", "Time", "LTP", "Strength"])

    new_1m_df = pd.DataFrame(all_new_1m_rows)
    # Format LTP string nicely
    new_1m_df["LTP"] = new_1m_df["LTP"].apply(lambda v: f"{v:.2f}")

    combined_1m = pd.concat([filtered_df, new_1m_df], ignore_index=True)

    # Sort combined by Date chronological and Time descending
    def date_sort_key(d):
        try:
            return datetime.strptime(d, "%d-%m-%Y")
        except Exception:
            return datetime.min

    combined_1m["dt_sort"] = combined_1m["Date"].apply(date_sort_key)
    combined_1m = combined_1m.sort_values(by=["dt_sort", "Time"], ascending=[True, False]).drop(columns=["dt_sort"])
    combined_1m.to_csv(MASTER_1M_FILE, index=False)
    print(f"      [OK] Updated cumulative master 1m file: {MASTER_1M_FILE} ({len(combined_1m)} total rows)")

    # 2. Update oipulse_data.txt
    if MASTER_3M_FILE.exists():
        existing_3m = pd.read_csv(MASTER_3M_FILE, dtype=str)
        filtered_3m = existing_3m[~existing_3m["Date"].isin(processed_dates)]
    else:
        filtered_3m = pd.DataFrame(columns=["Date", "Time", "LTP", "Strength"])

    new_3m_df = pd.DataFrame([
        {"Date": r[0], "Time": r[1], "LTP": f"{float(r[2]):.2f}", "Strength": r[3]}
        for r in all_raw_records
    ])
    combined_3m = pd.concat([filtered_3m, new_3m_df], ignore_index=True)
    combined_3m["dt_sort"] = combined_3m["Date"].apply(date_sort_key)
    combined_3m = combined_3m.sort_values(by=["dt_sort", "Time"], ascending=[True, False]).drop(columns=["dt_sort"])
    combined_3m.to_csv(MASTER_3M_FILE, index=False)
    print(f"      [OK] Updated cumulative master 3m file: {MASTER_3M_FILE} ({len(combined_3m)} total rows)")


def process_raw_file(raw_file: Path, db_file: Path = DB_PATH):
    print(f"\n========================================================")
    print(f"OI PULSE INGESTION PIPELINE")
    print(f"Source Raw File: {raw_file}")
    print(f"Target Database: {db_file}")
    print(f"========================================================")

    # 1. Parse raw file
    raw_records, dates_found = parse_raw_oipulse_file(raw_file)
    if not raw_records:
        raise ValueError(f"No valid OI Pulse records detected in: {raw_file}")

    print(f"[1/4] Parsed {len(raw_records)} discrete readings.")
    print(f"      Dates detected in file ({len(dates_found)} dates): {dates_found}")

    all_1m_records = []

    # Connect to DB once
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    cursor.execute("PRAGMA table_info(oi_strength);")
    cols = [col[1] for col in cursor.fetchall()]
    has_trigger_time = "Trigger_Time" in cols
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n[2/4 & 3/4] Generating 1-minute interpolated records and updating DB...")
    for target_date in dates_found:
        sub_time_map = {r[1]: (r[2], r[3]) for r in raw_records if r[0] == target_date}

        rows_1m = build_1m_records(target_date, sub_time_map)
        all_1m_records.extend(rows_1m)

        # Save date-specific CSV
        safe_date_tag = target_date.replace("-", "")
        reorg_csv = DATA_DIR / f"oipulse_{safe_date_tag}_reorganized.csv"
        df_1m = pd.DataFrame(rows_1m)
        df_1m.to_csv(reorg_csv, index=False)

        # Delete existing data for target_date ONLY
        cursor.execute("DELETE FROM oi_strength WHERE Date = ?", (target_date,))

        # Insert new rows
        if has_trigger_time:
            insert_records = [
                (r["Date"], r["Time"], float(r["LTP"]), r["Strength"], now_str)
                for r in rows_1m
            ]
            cursor.executemany(
                """
                INSERT OR REPLACE INTO oi_strength (Date, Time, LTP, Strength, Trigger_Time)
                VALUES (?, ?, ?, ?, ?)
                """,
                insert_records,
            )
        else:
            insert_records = [
                (r["Date"], r["Time"], float(r["LTP"]), r["Strength"])
                for r in rows_1m
            ]
            cursor.executemany(
                """
                INSERT OR REPLACE INTO oi_strength (Date, Time, LTP, Strength)
                VALUES (?, ?, ?, ?)
                """,
                insert_records,
            )

        print(f"      Date: {target_date} -> {len(rows_1m)} rows ({rows_1m[0]['Time']} to {rows_1m[-1]['Time']}) -> DB & {reorg_csv.name}")

    conn.commit()

    # Update cumulative master files
    print(f"\n[3.5] Updating master cumulative text files...")
    update_master_files(all_1m_records, raw_records)

    # 4. Verification
    print(f"\n[4/4] Verifying database integrity...")
    cursor.execute("SELECT COUNT(*) FROM oi_strength;")
    total_cnt = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(DISTINCT Date) FROM oi_strength;")
    dist_dates = cursor.fetchone()[0]

    print(f"--------------------------------------------------------")
    print(f"DATABASE SUMMARY:")
    print(f"  Total records in oi_strength:     {total_cnt}")
    print(f"  Total distinct dates in DB:       {dist_dates}")
    print(f"--------------------------------------------------------")
    print(f"  Recent dates check (from {dates_found[0]} to {dates_found[-1]}):")
    for d in dates_found:
        cursor.execute("SELECT COUNT(*), MIN(Time), MAX(Time), MIN(LTP), MAX(LTP) FROM oi_strength WHERE Date = ?", (d,))
        cnt, min_t, max_t, min_p, max_p = cursor.fetchone()
        cursor.execute("SELECT Strength FROM oi_strength WHERE Date = ? AND Time = '09:15:00'", (d,))
        st_open = cursor.fetchone()[0]
        cursor.execute("SELECT Strength FROM oi_strength WHERE Date = ? AND Time = '15:15:00'", (d,))
        st_close = cursor.fetchone()[0]
        print(f"    {d}: {cnt} rows | Time: {min_t} -> {max_t} | LTP: {min_p:.2f} - {max_p:.2f} | Open: {st_open}, Close: {st_close}")

    conn.close()
    print(f"\n[ALL DONE] Ingestion completed successfully for all {len(dates_found)} dates!\n")


def process_single_date(raw_file: Path, db_file: Path = DB_PATH):
    """Backwards-compatible wrapper."""
    process_raw_file(raw_file, db_file)


def main():
    if len(sys.argv) > 1:
        target_file = Path(sys.argv[1])
    else:
        target_file = DEFAULT_RAW

    if not target_file.exists():
        print(f"[ERROR] Target file does not exist: {target_file}")
        print(f"Usage: python scripts/load_anyonedate_oipulse.py [path_to_raw_oipulse_txt]")
        sys.exit(1)

    process_raw_file(target_file)


if __name__ == "__main__":
    main()
