'''
Helpers for the MOA data extraction.

author: Mauritz Wicker
email: mwicker@astrouw.edu.pl
date: 30.01.2026
'''

from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import sympy as sp
from astropy.coordinates import SkyCoord
import astropy.units as u
from bs4 import BeautifulSoup
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_SAVETABLES = os.path.join(BASE_DIR, "moa_archivalLists")
DIR_SAVEFULLTABLE = BASE_DIR
FN_SAVEFULLTABLE = "moa_fullEvents.csv"
PTH_SAVETEMPFILES = os.path.join(BASE_DIR, "tempData")
PTH_SAVEPROCESSEDFILES = os.path.join(BASE_DIR, "processedData")
PTH_SAVEXMATCHEDFILES = os.path.join(BASE_DIR, "xmatchedData")

MOA_ARCHIVE_EVENT_BASE = "https://moaprime.massey.ac.nz/moaarchive/event/"
MOA_ALERT_INDEX_BASE = "https://moaprime.massey.ac.nz/alerts/index/moa/"
MOA_ALERT_DISPLAY_BASE = "https://moaprime.massey.ac.nz/alerts/display/"
MOA_ARCHIVE_PHOT_BASE = "https://moaprime.massey.ac.nz/moaarchive/event/phot/"

DEFAULT_TIMEOUT = 45
REQUEST_VERIFY = False
USER_AGENT = "Mozilla/5.0 (compatible; getMOAdata/1.0)"

EVENT_RE = re.compile(r"^(?:MOA-)?(?P<year>\d{4})-BLG-(?P<num>\d{1,4})$", re.IGNORECASE)


class MOAError(RuntimeError):
    """Raised when an expected MOA page or product cannot be parsed."""


def ensure_directories() -> None:
    for path in [DIR_SAVETABLES, PTH_SAVETEMPFILES, PTH_SAVEPROCESSEDFILES, PTH_SAVEXMATCHEDFILES]:
        os.makedirs(path, exist_ok=True)


def session_with_defaults() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    return sess


def request_url(url: str, session: Optional[requests.Session] = None, stream: bool = False) -> requests.Response:
    sess = session or session_with_defaults()
    response = sess.get(url, timeout=DEFAULT_TIMEOUT, verify=REQUEST_VERIFY, stream=stream)
    response.raise_for_status()
    return response


def request_soup(url: str, session: Optional[requests.Session] = None) -> BeautifulSoup:
    response = request_url(url, session=session)
    return BeautifulSoup(response.text, "html.parser")


def parse_year_from_event(event_name: str) -> Optional[int]:
    match = EVENT_RE.match(event_name.strip())
    return int(match.group("year")) if match else None


def normalize_event_name(event_name: Any, telescope: str = "MOA") -> Optional[str]:
    if event_name is None or (isinstance(event_name, float) and math.isnan(event_name)):
        return None
    event_name = str(event_name).strip()
    if not event_name:
        return None

    event_name = event_name.upper().replace("_", "-")
    event_name = re.sub(r"\s+", "", event_name)
    match = EVENT_RE.match(event_name)
    if match is None:
        return event_name

    year = match.group("year")
    number = int(match.group("num"))
    return f"{telescope.upper()}-{year}-BLG-{number:04d}"


def event_suffix(event_name: str) -> str:
    normalized = normalize_event_name(event_name)
    if normalized is None:
        raise MOAError("Cannot derive MOA event suffix from an empty event name.")
    if normalized.startswith("MOA-"):
        return normalized[4:]
    return normalized


def discover_archive_event(session: requests.Session, year: int, event_number: int) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Try both 4-digit and 3-digit archive URLs, since the public site has not
    always been consistent about zero-padding.
    """
    tried = []
    for width in (4, 3):
        code = f"{year}-BLG-{event_number:0{width}d}"
        url = urljoin(MOA_ARCHIVE_EVENT_BASE, code)
        tried.append(url)
        response = session.get(url, timeout=DEFAULT_TIMEOUT, verify=REQUEST_VERIFY)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        metadata_div = soup.find("div", id="metadata")
        metadata = get_metadata(metadata_div)
        if metadata:
            return normalize_event_name(code), metadata
    return None


def table_to_dataframe(table) -> pd.DataFrame:
    headers: list[str] = []
    thead = table.find("thead")
    if thead and thead.find_all("th"):
        headers = [th.get_text(" ", strip=True) for th in thead.find_all("th")]
    else:
        first_row = table.find("tr")
        if first_row:
            headers = [c.get_text(" ", strip=True) for c in first_row.find_all(["th", "td"])]

    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if cells:
            rows.append(cells)

    if not rows:
        return pd.DataFrame(columns=headers)

    width = max(len(r) for r in rows)
    if len(headers) < width:
        headers = headers + [f"col_{i}" for i in range(len(headers) + 1, width + 1)]
    normalized_rows = [r + [None] * (width - len(r)) for r in rows]
    return pd.DataFrame(normalized_rows, columns=headers[:width])


def new_moa_alerts_df(url: str, telescope: str = "MOA", session: Optional[requests.Session] = None) -> pd.DataFrame:
    soup = request_soup(url, session=session)

    table = soup.find("table")
    if table is not None:
        df = table_to_dataframe(table)
    else:
        text = soup.get_text("\n", strip=True)
        lines = [ln.strip() for ln in text.splitlines() if telescope.upper() in ln.upper() and "," in ln]
        if not lines and telescope.upper() in text.upper() and "," in text:
            lines = [c.strip() for c in re.split(r"\s*;\s*", text) if telescope.upper() in c.upper() and "," in c]
        if not lines:
            raise MOAError(f"Could not find an HTML table or parseable {telescope} alert rows on {url}.")

        records = []
        for line in lines:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            records.append(parts)

        max_len = max(len(r) for r in records)
        base_cols = ["event_id", "alert_time_utc", "RA", "Dec"]
        cols = base_cols + [f"field_{i}" for i in range(len(base_cols) + 1, max_len + 1)]
        normalized_rows = [r + [None] * (max_len - len(r)) for r in records]
        df = pd.DataFrame(normalized_rows, columns=cols[:max_len])

    rename_map = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in {"alert date", "alert date (ut)", "alert_time_utc"}:
            rename_map[col] = "alert_time_utc"
        elif low in {"ra", "r.a.", "right ascension"}:
            rename_map[col] = "RA"
        elif low in {"dec", "declination"}:
            rename_map[col] = "Dec"
        elif low in {"event", "event id", "event_id", "object id"}:
            rename_map[col] = "Event"
        elif low in {"t0", "t_0"}:
            rename_map[col] = "t0"
        elif low in {"te (days)", "te", "t_e"}:
            rename_map[col] = "tE_days"
        elif low == "amax":
            rename_map[col] = "Amax"
        elif low == "i0":
            rename_map[col] = "I0"
        elif low == "h0":
            rename_map[col] = "H0"

    df = df.rename(columns=rename_map)
    if "Event" not in df.columns and "event_id" in df.columns:
        df = df.rename(columns={"event_id": "Event"})

    if "Event" in df.columns:
        df["Event"] = df["Event"].map(lambda x: normalize_event_name(x, telescope=telescope))

    if "alert_time_utc" in df.columns:
        df["alert_time_utc"] = pd.to_datetime(df["alert_time_utc"], errors="coerce", utc=True)

    df["telescope"] = telescope.upper()
    df["source_type"] = "alert"
    return df


CANONICAL_RENAME = {
    "object id": "Event",
    "objectid": "Event",
    "event": "Event",
    "event id": "Event",
    "event_id": "Event",
    "ra": "RA",
    "ra (j2000)": "RA",
    "right ascension": "RA",
    "dec": "Dec",
    "dec (j2000)": "Dec",
    "declination": "Dec",
    "alert date": "alert_time_utc",
    "alert date (ut)": "alert_time_utc",
    "internal id": "Internal_ID",
    "internal_id": "Internal_ID",
    "discovery date": "Discovery_Date",
    "assessment": "Assessment",
    "ccdx": "CCDx",
    "ccdy": "CCDy",
    "t0": "t0",
    "t_0": "t0",
    "te": "tE_days",
    "te (days)": "tE_days",
    "t_e": "tE_days",
    "amax": "Amax",
    "i0": "I0",
    "h0": "H0",
}


def _clean_header_name(col: Any) -> str:
    clean = re.sub(r"\s+", " ", str(col).strip()).lower()
    clean = re.sub(r":+$", "", clean)
    return clean


def _series_looks_like_event_id(series: pd.Series, telescope: str = "MOA") -> bool:
    if series is None:
        return False
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    if vals.empty:
        return False
    sample = vals.head(25)
    pattern = rf"^(?:{re.escape(telescope.upper())}-)?\d{{4}}-BLG-\d{{3,4}}$"
    frac = sample.str.upper().str.match(pattern).mean()
    return bool(frac >= 0.6)

def _coalesce_duplicate_columns(df: pd.DataFrame, canonical_name: str) -> pd.DataFrame:
    matches = [col for col in df.columns if str(col) == canonical_name]
    if len(matches) <= 1:
        return df

    combined = df[matches[0]].copy()
    for col in matches[1:]:
        combined = combined.combine_first(df[col])

    keep_cols = []
    first_done = False
    for col in df.columns:
        if str(col) != canonical_name:
            keep_cols.append(col)
        elif not first_done:
            keep_cols.append(col)
            first_done = True

    df = df.loc[:, keep_cols].copy()
    first_idx = next(i for i, col in enumerate(df.columns) if str(col) == canonical_name)
    df.iloc[:, first_idx] = combined
    return df

def standardize_moa_table(df: pd.DataFrame, telescope: str = "MOA") -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()

    out = df.copy()

    rename_map = {}
    for col in out.columns:
        clean = _clean_header_name(col)
        if clean in CANONICAL_RENAME:
            rename_map[col] = CANONICAL_RENAME[clean]
    out = out.rename(columns=rename_map)

    event_candidates = [
        col for col in out.columns
        if _clean_header_name(col).startswith("unnamed")
        or _series_looks_like_event_id(out[col], telescope=telescope)
    ]

    if "Event" not in out.columns and event_candidates:
        out = out.rename(columns={event_candidates[0]: "Event"})
    elif "Event" in out.columns and event_candidates:
        event_series = out["Event"]
        if isinstance(event_series, pd.DataFrame):
            event_series = event_series.bfill(axis=1).iloc[:, 0]
        for col in event_candidates:
            if str(col) == "Event":
                continue
            event_series = event_series.combine_first(out[col])
        out["Event"] = event_series

    for canonical in ["Event", "RA", "Dec", "alert_time_utc", "t0", "tE_days", "Amax", "I0", "H0"]:
        out = _coalesce_duplicate_columns(out, canonical)

    if "Event" not in out.columns:
        index_series = pd.Series(out.index, index=out.index)
        if _series_looks_like_event_id(index_series, telescope=telescope):
            out = out.reset_index().rename(columns={"index": "Event"})

    if "Event" not in out.columns:
        raise MOAError("Unable to identify an event-name column while formatting the MOA table.")

    out["Event"] = out["Event"].map(lambda x: normalize_event_name(x, telescope=telescope))
    out = out[out["Event"].notna()].copy()

    if "RA" not in out.columns or "Dec" not in out.columns:
        raise MOAError("Unable to identify RA/Dec columns while formatting the MOA table.")

    out["RA"] = out["RA"].astype(str).str.replace(r"^\+", "", regex=True).str.strip()
    out["Dec"] = out["Dec"].astype(str).str.strip()

    valid_rows = []
    ra_deg = []
    dec_deg = []
    for _, row in out.iterrows():
        try:
            coord = SkyCoord(ra=row["RA"], dec=row["Dec"], unit=(u.hourangle, u.deg))
            valid_rows.append(True)
            ra_deg.append(coord.ra.deg)
            dec_deg.append(coord.dec.deg)
        except Exception:
            valid_rows.append(False)
            ra_deg.append(np.nan)
            dec_deg.append(np.nan)

    out["ra_deg"] = ra_deg
    out["dec_deg"] = dec_deg
    out = out[np.isfinite(out["ra_deg"]) & np.isfinite(out["dec_deg"])].copy()

    if "alert_time_utc" in out.columns:
        out["alert_time_utc"] = pd.to_datetime(out["alert_time_utc"], errors="coerce", utc=True)

    for num_col in ["tE_days", "Amax", "I0", "H0"]:
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    if "telescope" not in out.columns:
        out["telescope"] = telescope.upper()

    return out

def loadcombine_moa_tables(years_to_load: Iterable[int], directory: str = DIR_SAVETABLES) -> Optional[pd.DataFrame]:
    loaded = {}
    for year in years_to_load:
        fn_to_load = os.path.join(directory, f"moaEvents_{year}.csv")
        if not os.path.exists(fn_to_load):
            print(f"Trying to load moaEvents_{year}.csv -- does not exist")
            continue

        print(f"* Loading MOA table for year {year} from {fn_to_load}")
        try:
            df_year = pd.read_csv(fn_to_load)
        except Exception as exc:
            print(f"Unable to load moaEvents_{year}.csv: {exc}")
            continue

        df_year["table_year"] = year

        try:
            df_year = standardize_moa_table(df_year, telescope="MOA")
        except Exception as exc:
            print(f"Unable to standardize moaEvents_{year}.csv: {exc}")
            continue

        loaded[year] = df_year

    if not loaded:
        return None

    combined = pd.concat(list(loaded.values()), ignore_index=True, sort=False)
    print(f"\nFound {len(combined)} MOA rows after per-year standardisation")
    return combined


def get_metadata(metadata_div) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if metadata_div is None:
        return data
    for row in metadata_div.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) == 2:
            key = cells[0].get_text(" ", strip=True)
            value = cells[1].get_text(" ", strip=True)
            data[key] = value
    return data


def get_calib(calib_div) -> Dict[str, Optional[str]]:
    if calib_div is None:
        return {}
    title = calib_div.find("h4")
    paragraph = calib_div.find("p")
    equation = paragraph.get_text(" ", strip=True) if paragraph else ""
    equation = re.sub(r"\s+", " ", equation).strip()
    return {
        "title": title.get_text(" ", strip=True) if title else None,
        "equation": equation or None,
    }


def get_micro(micro_div) -> Dict[str, Any]:
    if micro_div is None:
        return {}

    title = micro_div.find("h4")
    table = micro_div.find("table")
    if table is None:
        return {"title": title.get_text(" ", strip=True) if title else None, "params": {}}

    params: Dict[str, Dict[str, Any]] = {}
    for tr in table.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        cells = [re.sub(r"\s+", " ", cell).strip() for cell in cells if cell.strip()]
        if len(cells) < 3:
            continue

        name = re.sub(r"\s+", "_", cells[0].strip())
        try:
            eq_i = cells.index("=")
        except ValueError:
            eq_i = 0
        pm_i = cells.index("±") if "±" in cells else None
        value_str = cells[eq_i + 1] if eq_i + 1 < len(cells) else None
        unc_unit = cells[pm_i + 1] if pm_i is not None and pm_i + 1 < len(cells) else None
        note = cells[-1] if cells and cells[-1].startswith("(") and cells[-1].endswith(")") else None

        unc_str: Any = None
        unit = None
        if unc_unit:
            match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(.*)\s*$", unc_unit)
            if match:
                unc_str = match.group(1)
                unit = match.group(2).strip() or None
            else:
                unc_str = unc_unit

        params[name] = {
            "value": safe_float(value_str) if isinstance(safe_float(value_str), float) else value_str,
            "uncertainty": safe_float(unc_str) if isinstance(safe_float(unc_str), float) else unc_str,
            "unit": unit,
            "note": note,
            "raw": cells,
        }

    return {
        "title": title.get_text(" ", strip=True) if title else None,
        "params": params,
    }


def build_calibration_function(equation_str: str) -> Tuple[Callable[[float], float], sp.Expr, str, Optional[float]]:
    if not equation_str:
        raise MOAError("Missing calibration equation; cannot build magnitude calibration.")

    eq = equation_str.strip()
    eq = re.sub(r"^\s*[A-Za-z]\s*=\s*", "", eq)
    eq = eq.replace("Δ Flux", "dflux").replace("ΔFlux", "dflux")
    eq = re.sub(r"log\s*10", "log10", eq)
    eq = re.sub(r"\s+", "", eq)
    eq = re.sub(r"log10\(", "log(", eq)

    def add_base_10_to_log(expr_text: str) -> str:
        out = []
        i = 0
        while i < len(expr_text):
            if expr_text.startswith("log(", i):
                out.append("log(")
                i += 4
                depth = 1
                start = i
                while i < len(expr_text) and depth > 0:
                    if expr_text[i] == "(":
                        depth += 1
                    elif expr_text[i] == ")":
                        depth -= 1
                    i += 1
                content = expr_text[start : i - 1]
                out.append(content)
                out.append(",10)")
            else:
                out.append(expr_text[i])
                i += 1
        return "".join(out)

    eq = add_base_10_to_log(eq)
    match = re.search(r"log\(\s*dflux\+([+-]?\d+(?:\.\d+)?)\s*,10\)", eq)
    ref_flux = float(match.group(1)) if match else None

    dflux = sp.Symbol("dflux")
    transformations = standard_transformations + (implicit_multiplication_application,)
    expr = parse_expr(eq, local_dict={"dflux": dflux, "log": sp.log}, transformations=transformations)
    func = sp.lambdify(dflux, expr, modules="math")
    return func, expr, eq, ref_flux


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    except (ValueError, TypeError):
        return None
    
def event_suffix(event_name: str, number_width: Optional[int] = None) -> str:
    normalized = normalize_event_name(event_name)
    if normalized is None:
        raise MOAError("Cannot derive MOA event suffix from an empty event name.")
    suffix = normalized[4:] if normalized.startswith("MOA-") else normalized
    if number_width is None:
        return suffix

    match = EVENT_RE.match(normalized)
    if match is None:
        return suffix

    year = match.group("year")
    number = int(match.group("num"))
    return f"{year}-BLG-{number:0{number_width}d}"


def event_suffix_candidates(event_name: str) -> list[str]:
    normalized = normalize_event_name(event_name, telescope="MOA")
    if normalized is None:
        raise MOAError("Cannot derive MOA event suffix candidates from an empty event name.")

    year = parse_year_from_event(normalized)
    if year is None:
        return [event_suffix(normalized)]

    # Archive-era events use 3 digits in URLs, alert-era events use 4 digits
    widths = (3, 4) if year < 2025 else (4, 3)

    candidates = []
    for width in widths:
        suffix = event_suffix(normalized, number_width=width)
        if suffix not in candidates:
            candidates.append(suffix)
    return candidates


def resolve_moa_event_page(event_name: str, session: Optional[requests.Session] = None) -> Tuple[str, BeautifulSoup, Optional[str]]:
    normalized = normalize_event_name(event_name, telescope="MOA")
    if normalized is None:
        raise MOAError("Cannot resolve an empty MOA event name.")

    suffixes = event_suffix_candidates(normalized)
    candidates = []
    for suffix in suffixes:
        candidates.append((urljoin(MOA_ARCHIVE_EVENT_BASE, suffix), suffix, "archive"))
    candidates.append((urljoin(MOA_ALERT_DISPLAY_BASE, normalized), suffixes[0], "alert"))

    sess = session or session_with_defaults()
    last_error = None
    for page_url, suffix, source_kind in candidates:
        try:
            response = sess.get(page_url, timeout=DEFAULT_TIMEOUT, verify=REQUEST_VERIFY)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            phot_url = None
            for anchor in soup.find_all("a", href=True):
                href = anchor["href"]
                if "/phot/" in href or href.endswith(".dat.gz"):
                    phot_url = urljoin(page_url, href)
                    break

            if phot_url is None and source_kind == "archive":
                phot_url = urljoin(MOA_ARCHIVE_PHOT_BASE, suffix)

            return page_url, soup, phot_url
        except Exception as exc:
            last_error = exc
            continue

    raise MOAError(f"Unable to resolve a page for {normalized}. Last error: {last_error}")


def download_and_unpack_gzip(url: str, gz_path: str, output_path: str, session: Optional[requests.Session] = None) -> None:
    sess = session or session_with_defaults()
    response = request_url(url, session=sess, stream=True)
    with open(gz_path, "wb") as handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                handle.write(chunk)

    with gzip.open(gz_path, "rb") as f_in, open(output_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def load_moa_photometry(dat_path: str) -> pd.DataFrame:
    df = pd.read_csv(dat_path, delim_whitespace=True, comment="#", header=None)
    if df.shape[1] == 4:
        df.columns = ["JD", "dflux", "dflux_err", "frame"]
    elif df.shape[1] == 8:
        df.columns = ["JD", "dflux", "dflux_err", "frame", "a", "b", "c", "d"]
    else:
        raise MOAError(f"Unexpected number of columns in photometry file: {df.shape[1]}")
    return df


def parse_moa_band_from_equation(equation: str, telescope: str = "MOA") -> str:
    eq = str(equation or "")
    low = eq.lower()

    if re.search(r"\bred\b", low):
        return "Red"
    if re.search(r"\bblue\b", low):
        return "Blue"

    lhs = re.match(r"^\s*([A-Za-z]+)\s*=", eq)
    if lhs:
        token = lhs.group(1).upper()
        # Keep this fallback only if your MOA pages sometimes use the calibrated
        # magnitude name instead of the literal band word.
        if token == "I":
            return "Red"
        if token in {"B", "V"}:
            return "Blue"

    return "Unknown"


def calibrate_moa_photometry(
    df: pd.DataFrame,
    equation: str,
    telescope: str = "MOA",
    band: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    func, expr, cleaned, ref_flux = build_calibration_function(equation)

    band_label = band or parse_moa_band_from_equation(equation, telescope=telescope)

    zero_ref_flux = ref_flux in [None, 0.0]
    calibration_warning = None
    if ref_flux is None:
        calibration_warning = "reference_flux_missing"
        ref_flux = 0.0
    elif ref_flux == 0.0:
        calibration_warning = "reference_flux_zero"

    magnitudes = []
    for dflux in df["dflux"].values:
        try:
            magnitudes.append(func(dflux))
        except Exception:
            magnitudes.append(np.nan)

    calibrated = df.copy()
    calibrated["Magnitude"] = magnitudes
    calibrated = calibrated.dropna(subset=["Magnitude"]).copy()

    calibrated["Flux"] = calibrated["dflux"] + ref_flux
    calibrated["Error"] = np.nan

    good_flux = np.isfinite(calibrated["Flux"]) & (calibrated["Flux"] > 0)
    calibrated.loc[good_flux, "Error"] = (
        (2.5 / np.log(10)) * (
            calibrated.loc[good_flux, "dflux_err"] / calibrated.loc[good_flux, "Flux"]
        )
    )

    calibrated["MJD"] = calibrated["JD"] - 2400000.5
    calibrated["Facility"] = telescope.upper()
    calibrated["Band"] = band_label
    calibrated["Filter"] = f"{telescope.upper()}({band_label})"
    calibrated["Observer"] = telescope.upper()

    calibrated["ref_flux"] = ref_flux
    calibrated["zero_ref_flux"] = zero_ref_flux
    calibrated["calibration_warning"] = calibration_warning

    calibrated = calibrated.sort_values("MJD").reset_index(drop=True)

    meta = {
        "expr": str(expr),
        "cleaned_equation": cleaned,
        "ref_flux": ref_flux,
        "band": band_label,
        "zero_ref_flux": zero_ref_flux,
        "calibration_warning": calibration_warning,
    }

    

    return calibrated, meta
def micro_param_value(micro: Dict[str, Any], key: str) -> Any:
    return micro.get("params", {}).get(key, {}).get("value")


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4)
