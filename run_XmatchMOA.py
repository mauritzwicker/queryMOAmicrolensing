'''
Run X-Match of an Source (cordinates) with MOA-Microlensing Catalogues
"https://moaprime.massey.ac.nz/moaarchive"

auther: Mauritz Wicker
date: 30.01.2026
'''

from __future__ import annotations

import os

import format_MOAfullList
import loadview_MOAdata
import prepare_MOA_AlertsEventList
import prepare_MOA_ArchivalEventList
import xMatch_MOAcoords

QUERY_NEW_ALERTS = False
FORMAT_ALERTS = False


def main() -> None:
    if QUERY_NEW_ALERTS:
        print("Creating / updating the MOA list of events")
        prepare_MOA_AlertsEventList.main()
        format_MOAfullList.main()
    elif not os.path.exists("./moa_fullEvents.csv"):
        print("Creating the MOA list of events")
        prepare_MOA_AlertsEventList.main()
        prepare_MOA_ArchivalEventList.main()
        format_MOAfullList.main()
    elif FORMAT_ALERTS:
        format_MOAfullList.main()
    else:
        print("MOA list of events exists and current alerts are not being queried and FORMAT_ALERTS = FALSE")

    obj_Name = "Gaia19epk" # MOA '2019-BLG-397'
    obj_ra = 272.72485
    obj_dec = -25.74608

    # obj_Name = "2023BLG018" # MOA '2023-BLG-018'
    # obj_ra = 271.019125
    # obj_dec = -27.049686

    xMatch_MOAcoords.main(obj_Name, obj_ra, obj_dec)
    loadview_MOAdata.main(obj_Name, obj_ra, obj_dec, pltInfo=True)


if __name__ == "__main__":
    main()
