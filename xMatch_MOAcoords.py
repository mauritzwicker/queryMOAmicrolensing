'''
Cross-Match the coordinates of a source with the MOA lists

auther: Mauritz Wicker
date: 30.01.2026
'''

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
import json

from moa_utils import (
    DIR_SAVEFULLTABLE,
    FN_SAVEFULLTABLE,
    PTH_SAVEPROCESSEDFILES,
    PTH_SAVETEMPFILES,
    PTH_SAVEXMATCHEDFILES,
    calibrate_moa_photometry,
    download_and_unpack_gzip,
    ensure_directories,
    event_suffix,
    get_calib,
    get_metadata,
    get_micro,
    load_moa_photometry,
    micro_param_value,
    normalize_event_name,
    parse_year_from_event,
    parse_moa_band_from_equation,
    resolve_moa_event_page,
    save_json,
    session_with_defaults,
)

MAX_SEP = 1.0  # arcsec
OVERWRITE_TABLES = False
RELOAD_DATA_IF_EXISTS = False
DELETE_TEMP_GZ = False


def find_nearest(ra: float, dec: float, df: pd.DataFrame, max_sep_arcsec: float):
    target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    catalog = SkyCoord(ra=df["ra_deg"].values * u.deg, dec=df["dec_deg"].values * u.deg)
    idx, sep2d, _ = target.match_to_catalog_sky(catalog)
    if sep2d < max_sep_arcsec * u.arcsec:
        return df.iloc[int(idx)], sep2d.arcsec
    return None, None


def main(eventName_inp: str = "test_MW", ra_inp: float = 67.0, dec_inp: float = 76.0) -> None:
    ensure_directories()
    saved_fulltable = os.path.join(DIR_SAVEFULLTABLE, FN_SAVEFULLTABLE)
    if not os.path.exists(saved_fulltable):
        print(f"Full table does not exist: {saved_fulltable}")
        return

    df_moa = pd.read_csv(saved_fulltable)
    row, sep = find_nearest(float(ra_inp), float(dec_inp), df_moa, max_sep_arcsec=MAX_SEP)
    if row is None:
        print("No MOA match")
        return

    moa_name = normalize_event_name(row["Event"], telescope="MOA")
    sep_sv = sep[0] if isinstance(sep, np.ndarray) else sep
    print(f"Found a match for ({ra_inp:.6f}, {dec_inp:.6f}) with {moa_name}")
    print(f"Separation: {sep_sv:.3e} arcsec")

    pth_save_temp = os.path.join(PTH_SAVETEMPFILES, moa_name)
    pth_save_processed = os.path.join(PTH_SAVEPROCESSEDFILES, moa_name)
    pth_save_xmatch = os.path.join(PTH_SAVEXMATCHEDFILES, eventName_inp)
    os.makedirs(pth_save_temp, exist_ok=True)
    os.makedirs(pth_save_processed, exist_ok=True)
    os.makedirs(pth_save_xmatch, exist_ok=True)

    session = session_with_defaults()
    page_url, soup, phot_url = resolve_moa_event_page(moa_name, session=session)
    if phot_url is None:
        raise RuntimeError(f"Could not determine a photometry URL for {moa_name}")

    metadata = get_metadata(soup.find("div", id="metadata"))
    micro = get_micro(soup.find("div", id="micro"))
    calib = get_calib(soup.find("div", id="calib"))
    equation = calib.get("equation")
    if not equation:
        raise RuntimeError(f"Could not find a calibration equation for {moa_name}")

    fn_gz = f"{moa_name}.dat.gz"
    fn_dat = f"{moa_name}.dat"
    gz_path = os.path.join(pth_save_temp, fn_gz)
    dat_path = os.path.join(pth_save_temp, fn_dat)

    if RELOAD_DATA_IF_EXISTS or (not os.path.exists(dat_path)):
        print(f"Downloading photometry for {moa_name}")
        download_and_unpack_gzip(phot_url, gz_path, dat_path, session=session)

    raw_df = load_moa_photometry(dat_path)
    moa_band = parse_moa_band_from_equation(equation, telescope="MOA")
    calibrated_df, calib_meta = calibrate_moa_photometry(raw_df, equation, telescope="MOA", band=moa_band)

    band_tag = moa_band.lower() if moa_band and moa_band != "Unknown" else "unknownband"
    save_fn = f"data_{moa_name}_MOA_{band_tag}.csv"
    save_path = os.path.join(pth_save_processed, save_fn)
    if not (os.path.exists(save_path) and not OVERWRITE_TABLES):
        calibrated_df.to_csv(save_path, index=False)
        print(f"Saved {save_path}")

    event_meta = {"event_name": moa_name,
                  "page_url": page_url,
                  "phot_url": phot_url,
                  "calibration_equation": equation,
                  "ref_flux": calib_meta["ref_flux"],
                  "moa_band": calib_meta["band"],
                  "zero_ref_flux": calib_meta["zero_ref_flux"],
                  "calibration_warning": calib_meta["calibration_warning"],
                  }
    meta_path = save_path.replace(".csv", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(event_meta, f, indent=2)

    cross_match = {
        "Name": eventName_inp,
        "ra_input": float(ra_inp),
        "dec_input": float(dec_inp),
        "MOA_Name": moa_name,
        "MOA_year": int(parse_year_from_event(moa_name) or row.get("table_year")),
        "MOA_event_suffix": event_suffix(moa_name),
        "MOA_url": page_url,
        "MOA_urldata": phot_url,
        "pth_Temp_data": pth_save_temp,
        "pth_Processed_data": pth_save_processed,
        "separation_arcsec": float(sep_sv),
        "moa_metadata": metadata,
        "moa_micro": micro,
        "moa_calibration": calib,
        "moa_ref_flux": calib_meta["ref_flux"],
        "moa_calibration_cleaned": calib_meta["cleaned_equation"],
        "moa_band": calib_meta["band"],
        "moa_t_max": micro_param_value(micro, "t_max"),
        "moa_umin": micro_param_value(micro, "u_min") or micro_param_value(micro, "umin"),
        "moa_tE": micro_param_value(micro, "tE") or micro_param_value(micro, "t_E"),
        "moa_alert_time_utc": row.get("alert_time_utc") if isinstance(row.get("alert_time_utc"), str) else str(row.get("alert_time_utc")),
    }

    xmatch_path = os.path.join(pth_save_xmatch, f"xmatch_{eventName_inp}_with_{moa_name}.json")
    if not (os.path.exists(xmatch_path) and not OVERWRITE_TABLES):
        save_json(cross_match, xmatch_path)
        print(f"Saved {xmatch_path}")

    if DELETE_TEMP_GZ and os.path.exists(gz_path):
        os.remove(gz_path)


if __name__ == "__main__":
    name_usr = "Gaia17bcu"
    ra_usr = 266.54918
    dec_usr = -25.62171
    main(eventName_inp=name_usr, ra_inp=ra_usr, dec_inp=dec_usr)
