'''
Prepare the MOA lists for X-matching with BHTOM-coordinates to download data.
"https://moaprime.massey.ac.nz/alerts"
-> This is pretty useless so far because no page for 2026

auther: Mauritz Wicker
date: 30.01.2026
'''

from __future__ import annotations

import os
from datetime import datetime

from moa_utils import DIR_SAVETABLES, ensure_directories, new_moa_alerts_df, session_with_defaults

OVERWRITE_TABLES = True


def main() -> None:
    ensure_directories()
    session = session_with_defaults()
    current_year = datetime.now().year
    print(f"Collecting MOA alerts for {current_year}")

    url = f"https://moaprime.massey.ac.nz/alerts/index/moa/{current_year}"
    sv_this_year = os.path.join(DIR_SAVETABLES, f"moaEvents_{current_year}.csv")

    if os.path.exists(sv_this_year) and not OVERWRITE_TABLES:
        print(f"* Table MOA-table for year {current_year} exists -> continuing")
        return

    df_year = new_moa_alerts_df(url, telescope="MOA", session=session)
    df_year.to_csv(sv_this_year, index=False)
    print(f"Saved {sv_this_year}")


if __name__ == "__main__":
    main()
