'''
Format the MOA tables into a full moa_fullEvents.csv list with correct coordinates

author: Mauritz Wicker
email: mwicker@astrouw.edu.pl
date: 30.01.2026
'''

from __future__ import annotations

import os
from datetime import datetime

from moa_utils import (
    DIR_SAVEFULLTABLE,
    DIR_SAVETABLES,
    FN_SAVEFULLTABLE,
    loadcombine_moa_tables,
    standardize_moa_table,
)

YEAR_INIT = 2000
YEAR_FINAL = datetime.now().year
OVERWRITE_TABLES = True


def main() -> None:
    if not os.path.exists(DIR_SAVETABLES):
        print(f"Data directory does not exist: {DIR_SAVETABLES}")
        return

    sv_fulltable = os.path.join(DIR_SAVEFULLTABLE, FN_SAVEFULLTABLE)
    if os.path.exists(sv_fulltable) and not OVERWRITE_TABLES:
        print(f"* Full MOA-table {FN_SAVEFULLTABLE} exists -> continuing")
        return

    years_to_load = range(YEAR_INIT, YEAR_FINAL + 1)
    moa_event_df = loadcombine_moa_tables(years_to_load)
    if moa_event_df is None:
        print("Full MOA table is NONE -> cannot save")
        return
    
    moa_event_df = standardize_moa_table(moa_event_df, telescope="MOA")
    moa_event_df = moa_event_df.drop_duplicates(subset=["Event"], keep="last").reset_index(drop=True)
    moa_event_df.to_csv(sv_fulltable, index=False)
    print(f"Saved {sv_fulltable}")


if __name__ == "__main__":
    main()
