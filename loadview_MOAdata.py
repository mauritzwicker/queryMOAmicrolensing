'''
Load a previously cross-matched MOA light curve and plot it.

author: Mauritz Wicker
email: mwicker@astrouw.edu.pl
date: 30.01.2026
'''

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import pandas as pd

from moa_utils import PTH_SAVEXMATCHEDFILES


def main(eventName_inp: str = "test_MW", ra_inp: float = 67.0, dec_inp: float = 76.0, pltInfo: bool = True) -> None:
    xmatch_dir = os.path.join(PTH_SAVEXMATCHEDFILES, eventName_inp)
    if not os.path.exists(xmatch_dir):
        print(f"X-match does not exist for {eventName_inp}")
        return

    json_files = [fn for fn in os.listdir(xmatch_dir) if fn.endswith(".json")]
    if not json_files:
        print(f"No X-match JSON file found for {eventName_inp}")
        return

    for xmatch in json_files:
        with open(os.path.join(xmatch_dir, xmatch), "r", encoding="utf-8") as handle:
            cross_match = json.load(handle)

        print(f"* Found an MOA X-match between {cross_match['Name']} : {cross_match['MOA_Name']}")
        proc_dir = cross_match["pth_Processed_data"]
        data_files = [fn for fn in os.listdir(proc_dir) if fn.endswith(".csv")]
        if not data_files:
            print(f"No processed data found in {proc_dir}")
            continue

        fig, ax = plt.subplots(figsize=(10, 7))
        for fn in data_files:
            df_now = pd.read_csv(os.path.join(proc_dir, fn))
            print(f" - {fn} ({len(df_now)})")
            ax.errorbar(df_now["MJD"], df_now["Magnitude"], yerr=df_now["Error"], fmt=" ", ms=0.5, capsize=1.0, lw=0.4, label=df_now["Facility"].iloc[0])

        ax.legend(loc="upper right")
        ax.set_xlabel("Time [MJD]")
        ax.set_ylabel("Magnitude")
        ax.set_title(f"{cross_match['Name']} : {cross_match['MOA_Name']}")
        ax.invert_yaxis()

        if pltInfo:
            keys_to_show = [
                "Name",
                "ra_input",
                "dec_input",
                "MOA_Name",
                "MOA_year",
                "separation_arcsec",
                "moa_t_max",
                "moa_umin",
                "moa_tE",
                "moa_ref_flux",
            ]
            lines = []
            for key in keys_to_show:
                value = cross_match.get(key, "N/A")
                if isinstance(value, float):
                    lines.append(f"{key}: {value:.4f}")
                else:
                    lines.append(f"{key}: {value}")
            ax.text(
                0.02,
                0.98,
                "\n".join(lines),
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    name_usr = "Gaia17bcu"
    ra_usr = 266.54918
    dec_usr = -25.62171
    main(eventName_inp=name_usr, ra_inp=ra_usr, dec_inp=dec_usr)
