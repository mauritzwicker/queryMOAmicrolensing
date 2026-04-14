'''
Prepare the MOA lists for X-matching with BHTOM-coordinates to download data.
"https://moaprime.massey.ac.nz/moaarchive"

auther: Mauritz Wicker
date: 30.01.2026
'''

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd

from moa_utils import DIR_SAVETABLES, discover_archive_event, ensure_directories, session_with_defaults

YEAR_INIT = 2000
YEAR_FINAL = datetime.now().year - 1
OVERWRITE_TABLES = False
MAX_EVENT_NUMBER = 9999
MAX_CONSECUTIVE_MISSES = 10


def main() -> None:
    ensure_directories()
    session = session_with_defaults()

    years_to_load = range(YEAR_INIT, YEAR_FINAL + 1)
    print(list(years_to_load))
    for year in years_to_load:
        sv_this_year = os.path.join(DIR_SAVETABLES, f"moaEvents_{year}.csv")
        if os.path.exists(sv_this_year) and not OVERWRITE_TABLES:
            print(f"* Table MOA-table for year {year} exists -> continuing")
            continue

        print(f"* Loading MOA archival table for year {year}")
        year_data = {}
        misses = 0
        found_any = False

        for event_number in range(1, MAX_EVENT_NUMBER + 1):
            result = discover_archive_event(session, year, event_number)
            if result is None:
                misses += 1
                if found_any and misses >= MAX_CONSECUTIVE_MISSES:
                    print(f"  -> stopping year {year} after {misses} consecutive misses")
                    break
                continue

            event_name, metadata = result
            year_data[event_name] = metadata
            found_any = True
            misses = 0
            print(f"  -> found {event_name}")

        if not year_data:
            print(f"No archival events found for {year}")
            continue

        df_year = pd.DataFrame.from_dict(year_data, orient="index").reset_index()
        df_year = df_year.rename(columns={"index": "Object ID"})
        df_year.to_csv(sv_this_year, index=False)
        print(f"Saved {sv_this_year}")


if __name__ == "__main__":
    main()
