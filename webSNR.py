from pathlib import Path
import re
import time
import datetime as dt
from datetime import datetime, timedelta
import pandas as pd
import argparse
import boto3
from botocore.exceptions import NoCredentialsError, PartialCredentialsError
import requests
import os
import htmlmin
import sqlite3
import numpy as np
import html
import json
from scipy.stats import linregress

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 2000)

ASSET_SOURCES = {
    "popper.min.js": "https://unpkg.com/@popperjs/core@2.11.8/dist/umd/popper.min.js",
    "tippy-bundle.umd.min.js": "https://unpkg.com/tippy.js@6.3.7/dist/tippy-bundle.umd.min.js",
    "tippy-scale.css": "https://unpkg.com/tippy.js@6.3.7/animations/scale.css",
}

#band_order = ['160', '80', '40', '30', '20', '17', '15', '12', '10', '6']
band_order = ['160', '80', '40', '20', '15', '10']

# Mapping zone numbers to descriptions...
zone_name_map = {
    1: 'Northwestern Zone of North America: KL (Alaska), VY1/VE8 Yukon, the Northwest and Nunavut Territories west of 102 degrees (Includes the islands of Victoria, Banks, Melville, and Prince Patrick).',
    2: 'Northeastern Zone of North America: VO2 Labrador, the portion of VE2 Quebec north of the 50th parallel, the VE8 Northwest and Nunavut Territories east of 102 degrees (Includes the islands of King Christian, King William, Prince of Wales, Somerset, Bathurst, Devon, Ellesmere, Baffin and the Melville and Boothia Peninsulas, excluding Akimiski Island).',
    3: 'Western Zone of North America: VE7, W6, and the W7 states of Arizona, Idaho, Nevada, Oregon, Utah, and Washington.',
    4: 'Central Zone of North America: VE3, VE4, VE5, VE6, VE8 Akimiski Island, and W7 states of Montana and Wyoming. W0, W9, W8 (except West Virginia), W5, and the W4 states of Alabama, Tennessee, and Kentucky.',
    5: 'Eastern Zone of North America: 4U1UN, CY9, CY0, FP, VE1, VE9, VY2, VO1 and the portion of VE2 Quebec south of the **th parallel. VP9, W1, W2, W3 and the W4 states of Florida, Georgia, South Carolina, North Carolina, Virginia and the W8 state of West Virginia.',
    6: 'Southern Zone of North America: XE/XF, XF4 (Revilla Gigedo).',
    7: 'Central American Zone: FO (Clipperton), HK0 (San Andres and Providencia), HP, HR, TG, TI, TI9, V3, YN and YS.',
    8: 'West Indies Zone: C6, CO, FG, FJ, FM, FS, HH, HI, J3, J6, J7, J8, KG4 (Guantanamo), KP1, KP2, KP4, KP5, PJ (Saba, St. Maarten, St. Eustatius), V2, V4, VP2, VP5, YV0 (Aves Is.), ZF, and 8P.',
    9: 'Northern Zone of South America: FY, HK, HK0 (Malpelo), P4, PJ (Bonaire, Curacao), PZ, YV, 8R, and 9Y.',
    10: 'Western Zone of South America: CP, HC, HC8, and OA.',
    11: 'Central Zone of South America: PY, PY0, and ZP.',
    12: 'Southwest Zone of South America: 3Y (Peter I), CE, CE0 (Easter Is., Juan Fernandez Is.), and some Antarctic stations.',
    13: 'Southeast Zone of South America: CX, LU, VP8 Islands, and some Antarctic stations.',
    14: 'Western Zone of Europe: C3, CT, CU, DL, EA, EA6, El, F, G, GD, GI, GJ, GM. GU, GW, HB, HB0, LA, LX, ON, OY, OZ, PA, SM, ZB, 3A and 4U1ITU.',
    15: 'Central European Zone: ES, HA, HV, I, IS0, LY, OE, OH, OH0, OJ0, OK, OM, S5, SP, T7, T9, TK, UA2, YL, YU, ZA, 1A0, Z3, 9A, 9H and 4U1VIC.',
    16: 'Eastern Zone of Europe: UR-UZ, EU-EW, ER, UA1, UA3, UA4, UA6, UA9 (S, T, W), and R1MV (Malyj Vysotskij).',
    17: 'Western Zone of Siberia: EZ, EY, EX, UA9 (A, C, F, G, J, K, L, M, Q, X) UK, UN-UQ, UH, UI and UJ-UM.',
    18: 'Central Siberian Zone: UA8 (T, V), UA9 (H, O, U, Y, Z), and UA0 (A, B, H, O, S, U, W).',
    19: 'Eastern Siberian Zone: UA0 (C, D, E, I, J, K, L, Q, X, Z).',
    20: 'Balkan Zone: E4, JY, LZ, OD, SV, SV5, SV9, SV/A, TA, YK, YO, ZC4, 4X and 5B.',
    21: 'Southwestern Zone of Asia: 4J, 4K, 4L, A4, A6, A7, A9, AP, EK, EP, HZ, YA, YI, 7O and 9K.',
    22: 'Southern Zone of Asia: A5, S2, VU, VU (Lakshadweep Is.), 4S, 8Q, and 9N.',
    23: 'Central Zone of Asia: JT, UA0Y, BY3G-L (Nei Mongol), BY9, BY0.',
    24: 'Eastern Zone of Asia: BQ9 (Pratas), BV, BY1, BY2, BY3A-F (Tian Jin), BY3M-R (He Bei), BY3S-X (Shan Xi), BY4, BY5, BY6, BY7, BY8, VR and XX.',
    25: 'Japanese Zone: HL, JA and P5.',
    26: 'Southeastern Zone of Asia: HS, VU (Andaman and Nicobar Islands), XV(3W), XU, XW, XZ and 1S (Spratly Islands).',
    27: 'Philippine Zone: DU (Philippines), JD1 (Minami Torishima), JD1 (Ogasawara), T8(KC6) (Palau), KH2 (Guam), KH0 (Marianas Is.), V6 (Fed. States of Micronesia) and BS7 (Scarborough Reef).',
    28: 'Indonesian Zone: H4, P2, V8, YB, 4W (East Timor), 9M and 9V.',
    29: 'Western Zone of Australia: VK6, VK8, VK9X (Christmas Is.), VK9C (Cocos-Keeling Is.) and some Antarctic stations.',
    30: 'Eastern Zone of Australia: FK/C (Chesterfield), VK1-5, VK7, VK9L (Lord Howe Is.), VK9W (Willis Is.), VK9M (Mellish Reef), VK0 (Macquarie Is.) and some Antarctic stations.',
    31: 'Central Pacific Zone: C2, FO (Marquesas), KH1, KH3, KH4, KH5, KH5K, KH6, KH7, KH7K, KH9, T2, T3, V7 and ZK3.',
    32: 'New Zealand Zone: A3, FK (except Chesterfield), FO (except Marquesas and Clipperton), FW, H40(Temotu), KH8, VK9N (Norfolk Is.) VP6 (Pitcairn and Ducie), YJ, ZK1, ZK2, ZL, ZL7, ZL8, 3D2, 5W and some Antarctic stations.',
    33: 'Northwestern Zone of Africa: CN, CT3, EA8, EA9, IG9, IH9 (Pantelleria Is.), S0, 3V and 7X.',
    34: 'Northeastern Zone of Africa: ST, SU and 5A.',
    35: 'Central Zone of Africa: C5, D4, EL J5, TU, TY, TZ, XT, 3X, 5N, 5T, 5U, 5V, 6W, 9G and 9L.',
    36: 'Equatorial Zone of Africa: D2, TJ, TL, TN, S9, TR, TT, ZD7, ZD8, 3C, 3C0, **, 9Q, 9U and 9X.',
    37: 'Eastern Zone of Africa: C9, ET, E3, J2, T5, 5H, 5X, 5Z, 7O and 7Q.',
    38: 'South African Zone: A2, V5, ZD9, Z2, ZS1-ZS8, 3DA, 3Y (Bouvet Is.), 7P, and some Antarctic stations.',
    39: 'Madagascar Zone: D6, FT-W, FT-X, FT-Z, FH, FR, S7, VK0 (Heard Is.) VQ9, 3B6/7, 3B8, 3B9, 5R8 and some Antarctic stations.',
    40: 'North Atlantic Zone: JW, JX, OX, R1FJ (Franz Josef Land), and TF.'
}

def get_aws_credentials():
    access_key = input("Enter your AWS Access Key ID: ")
    secret_key = input("Enter your AWS Secret Access Key: ")
    bucket = input("Enter the name of the S3 Bucket you'd like to write to: ")
    return {
        'aws_access_key_id': access_key,
        'aws_secret_access_key': secret_key,
        's3_bucket': bucket
    }

def upload_file_to_s3(file_name, bucket_name, acc_key, sec_key):
    """
    Uploads the html file to the AWS S3 bucket.
    """ 
    creds = {
        'aws_access_key_id': acc_key,
        'aws_secret_access_key': sec_key
    }
    s3_client = boto3.client('s3', **creds)
    obj_name = os.path.basename(file_name)

    try:
        s3_client.upload_file(file_name, bucket_name, obj_name, ExtraArgs={'ContentType':'text/html; charset=utf-8'})
        print(f"File {file_name} uploaded successfully to {bucket_name}/{obj_name}")
        return True
    except FileNotFoundError:
        print(f"The file {file_name} was not found")
    except NoCredentialsError:
        print("Credentials not available")
    except PartialCredentialsError:
        print("Incomplete credentials provided")
    except Exception as e:
        print(f"An error occurred: {e}")
    quit(1)

def compute_ema_slope(df, zone, band, span_minutes=5):
    """
    Computes the slope of the Exponential Moving Average (EMA) of SNR over time.
    Returns slope and the EMA series for sparkline.
    """
    relevant_spots = df[(df['zone'] == zone) & (df['band'] == band)].copy()

    if len(relevant_spots) < 2:
        return np.nan, pd.Series(dtype=float) # Return NaN slope and empty series for sparkline

    relevant_spots.loc[:, 'minute'] = relevant_spots['timestamp'].dt.floor('min')
    avg_per_minute = relevant_spots.groupby('minute')['snr'].mean().reset_index()

    if len(avg_per_minute) < 2:
        # Still return the (short) series for potential sparkline if needed
        return np.nan, avg_per_minute.set_index('minute')['snr'].sort_index() 

    # Ensure the index is datetime for EMA calculation
    avg_per_minute = avg_per_minute.set_index('minute').sort_index()

    # Calculate EMA
    # Adjust span based on expected data frequency (e.g., 1 minute)
    ema_snr = avg_per_minute['snr'].ewm(span=span_minutes, adjust=False).mean()

    # Prepare data for regression on EMA
    time_values = ema_snr.index.astype(np.int64) // 1e9 / 60 # Convert to minutes
    snr_values_ema = ema_snr.values

    if len(time_values) < 2 or time_values.nunique() == 1:
        return np.nan, ema_snr # Return NaN slope but still return EMA data for sparkline

    try:
        slope, _, _, _, _ = linregress(time_values, snr_values_ema)
        return slope, ema_snr # Return slope and EMA data
    except Exception as e:
        print(f"Error calculating EMA slope: {e}")
        return np.nan, ema_snr # Return NaN slope but still return EMA data

def generate_html_template(data_url, asset_urls, receiver=None):
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return (
        template.replace("__DATA_URL__", data_url)
        .replace("__TITLE__", html.escape(f"{receiver} SNR Report") if receiver else "Hamradio SNR Overview")
        .replace("__PAGE_WIDTH__", "1200" if receiver else "1280")
        .replace("__GRID_WIDTH__", "640" if receiver else "720")
        .replace("__TOOLTIP_CSS__", asset_urls["tooltip_css"])
        .replace("__TOOLTIP_JS__", asset_urls["tooltip_js"])
        .replace("__TOOLTIP_LIB__", asset_urls["tooltip_library"])
    )

def ensure_assets(output_folder):
    assets_dir = os.path.join(output_folder, "assets")
    os.makedirs(assets_dir, exist_ok=True)
    local_paths = {}

    for filename, url in ASSET_SOURCES.items():
        asset_path = os.path.join(assets_dir, filename)
        local_paths[filename] = asset_path
        if not os.path.exists(asset_path) or os.path.getsize(asset_path) == 0:
            try:
                response = requests.get(url, timeout=(3, 10))
                response.raise_for_status()
                with open(asset_path, "wb") as handle:
                    handle.write(response.content)
            except Exception as e:
                print(f"Warning: failed to fetch asset {url}: {e}")

    use_local = all(
        os.path.exists(path) and os.path.getsize(path) > 0
        for path in local_paths.values()
    )

    if use_local:
        return {
            "tooltip_js": "assets/popper.min.js",
            "tooltip_library": "assets/tippy-bundle.umd.min.js",
            "tooltip_css": "assets/tippy-scale.css",
        }

    return {
        "tooltip_js": ASSET_SOURCES["popper.min.js"],
        "tooltip_library": ASSET_SOURCES["tippy-bundle.umd.min.js"],
        "tooltip_css": ASSET_SOURCES["tippy-scale.css"],
    }

def run(args, access_key=None, secret_key=None, s3_buck=None):
    span = args.range
    output_folder = args.output_folder
    debug = args.debug
    suffix = "_" + args.output_name if args.output_name else ""
    html_filename = f"index{suffix}.html"
    data_filename = f"data{suffix}.json"
    # Connect to the SQLite database
    conn = sqlite3.connect('callsigns.db', timeout=5)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
  
    now = datetime.now(dt.timezone.utc)
    min_ts = now.timestamp() - (span * 3600)
    # Read data from the SQLite table `callsigns` into a pandas DataFrame
    query = """
    SELECT zone, band, CAST(snr AS FLOAT) as snr, timestamp, spotter, spotted_station
    FROM callsigns
    WHERE timestamp BETWEEN ? AND ?
    """
    
    params = [min_ts, now.timestamp()]
    if args.receiver:
        query += " AND spotter = ?"
        params.append(args.receiver)

    try:
        df = pd.read_sql_query(
            query,
            conn,
            params=params,
            dtype={
                'zone': 'Int64',
                'band': 'str',
                'snr': 'float',
                'spotter': 'str',
                'spotted_station': 'str'
            }
        )
        
        # Convert 'timestamp' from UNIX timestamp (seconds) to datetime with UTC timezone
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', utc=True, errors='coerce')
    except Exception as e:
        print(f"Error: Unable to read data from the SQLite database. {e}")
        return
    finally:
        conn.close()

    if debug:
        print("Initial DataFrame:")
        print(df.head())

    if debug:
        print(f"DataFrame after filtering for last {span} hours:")
        print(df.head())

    # Set 'zone' as a categorical variable with categories from 1 to 40
    df['zone'] = df['zone'].astype(int)
    df['zone'] = df['zone'].astype('category')
    df['zone'] = df['zone'].cat.set_categories(range(1, 41))

    # Set 'band' as a categorical variable with desired order
    df['band'] = df['band'].astype(str)
    df['band'] = df['band'].astype('category')
    df['band'] = df['band'].cat.set_categories(band_order)

    all_zones = pd.Index(range(1, 41), name='zone') # Index 1-40 for accessing data

    # --- Calculate Aggregated Stats (Median, IQR, Count) ---
    agg_funcs = {
        'snr': ['median', lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)],
        # Use a unique name for the count aggregation to avoid potential conflicts
        'spotter': [('unique_spots', lambda x: len(set(zip(x, df.loc[x.index, 'spotted_station']))))] 
    }
    
    # Group, aggregate, and unstack by band
    stats_table = df.groupby(['zone', 'band'], observed=True).agg(agg_funcs).unstack(level='band')
    stats_table = stats_table.sort_index(axis=0).sort_index(axis=1)
    
    # Select stats directly using MultiIndex columns and reindex to ensure all zones/bands
    # These tables will have index 1-40
    median_table = stats_table.get(('snr', 'median'), pd.DataFrame()).reindex(index=all_zones, columns=band_order)
    q1_table = stats_table.get(('snr', '<lambda_0>'), pd.DataFrame()).reindex(index=all_zones, columns=band_order)
    q3_table = stats_table.get(('snr', '<lambda_1>'), pd.DataFrame()).reindex(index=all_zones, columns=band_order)
    count_table = stats_table.get(('spotter', 'unique_spots'), pd.DataFrame()).reindex(index=all_zones, columns=band_order).fillna(0).astype(int)

    if debug:
        print("Count Table:")
        print(count_table.head())
        print("Median Table:")
        print(median_table.head())
        print("Q1 Table:")
        print(q1_table.head())
        print("Q3 Table:")
        print(q3_table.head())

    def to_number(value):
        if pd.isna(value):
            return None
        return float(value)

    def series_to_list(series, limit=24):
        if series is None or series.empty:
            return []
        values = [float(v) for v in series.tail(limit).tolist() if not pd.isna(v)]
        return [round(v, 2) for v in values]

    stations_by_zone_band = {}
    if not df.empty:
        stations_by_zone_band = (
            df.groupby(['zone', 'band'], observed=True)['spotted_station']
            .apply(lambda x: sorted(set(x)))
            .to_dict()
        )

    zones_data = []
    for zone in range(1, 41):
        zone_entry = {
            "zone": zone,
            "label": f"{zone:02d}",
            "name": zone_name_map.get(zone, "Unknown Zone"),
            "bands": {},
        }
        for band in band_order:
            median_snr = median_table.get(band, pd.Series(dtype=float)).get(zone, np.nan)
            q1_snr = q1_table.get(band, pd.Series(dtype=float)).get(zone, np.nan)
            q3_snr = q3_table.get(band, pd.Series(dtype=float)).get(zone, np.nan)
            count = count_table.get(band, pd.Series(dtype=int)).get(zone, 0)

            ema_slope, ema_series = compute_ema_slope(df, zone, band)

            zone_entry["bands"][band] = {
                "median": to_number(median_snr),
                "q1": to_number(q1_snr),
                "q3": to_number(q3_snr),
                "count": int(count) if not pd.isna(count) else 0,
                "slope": to_number(ema_slope),
                "sparkline": series_to_list(ema_series),
                "stations": stations_by_zone_band.get((zone, band), []),
            }
        zones_data.append(zone_entry)

    generated_at = now.strftime("%Y-%m-%d %H:%M UTC")
    data_payload = {
        "generated_at": generated_at,
        "last_observed_at": df["timestamp"].max().strftime("%Y-%m-%d %H:%M UTC") if not df.empty else None,
        "receiver": args.receiver,
        "span_minutes": int(span * 60),
        "band_order": band_order,
        "zones": zones_data,
    }

    os.makedirs(output_folder, exist_ok=True)
    with open(data_filename, "w", encoding="utf-8") as data_file:
        json.dump(data_payload, data_file, ensure_ascii=True)
    with open(os.path.join(output_folder, data_filename), "w", encoding="utf-8") as data_file:
        json.dump(data_payload, data_file, ensure_ascii=True)

    # Generate final HTML shell
    asset_urls = ensure_assets(output_folder)
    final_html = generate_html_template(data_filename, asset_urls, args.receiver)

    # Minify the HTML
    minified_html = htmlmin.minify(final_html, remove_empty_space=True, remove_comments=True)

    # Save files
    with open(html_filename, "w", encoding="utf-8") as text_file:
        text_file.write(minified_html)

    os.makedirs(output_folder, exist_ok=True)
    local_file_path = os.path.join(output_folder, html_filename)
    with open(local_file_path, "w", encoding="utf-8") as local_file:
        local_file.write(minified_html)

    print(f"Table updated in {html_filename} and saved to '{output_folder}' at {generated_at}")
    
    if args.use_s3:
        if not (access_key and secret_key and s3_buck):
            access_key = input("Enter your AWS Access Key ID: ")
            secret_key = input("Enter your AWS Secret Access Key: ")
            s3_buck = input("Enter the name of the S3 Bucket you'd like to write to: ")
        upload_file_to_s3(html_filename, s3_buck, access_key, secret_key)

def main(default_receiver=None):
    parser = argparse.ArgumentParser(description="Generate a rolling SNR dashboard.")
    parser.add_argument("-f", "--frequency", type=float, default=1, help="Refresh interval in minutes")
    parser.add_argument("-r", "--range", type=float, default=0.25, help="Observation window in hours")
    parser.add_argument("-o", "--output-folder", default="local_html")
    parser.add_argument("--receiver", default=default_receiver, help="Filter by receiver callsign")
    parser.add_argument("--output-name", help="Suffix for index_NAME.html and data_NAME.json")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--use-s3", action="store_true")
    parser.add_argument("-d", "--debug", action="store_true")
    # Accept historical no-op switches used by older general-dashboard invocations.
    parser.add_argument("-l", "--lower", type=int, help=argparse.SUPPRESS)
    parser.add_argument("-u", "--upper", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--include-solar-data", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.receiver:
        args.receiver = args.receiver.upper()
    if args.output_name is None and args.receiver:
        args.output_name = re.sub(r"[^a-z0-9_-]", "_", args.receiver.lower())
    if args.output_name and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.output_name):
        parser.error("--output-name accepts only letters, digits, underscores and hyphens")
    if not all(np.isfinite(v) and v > 0 for v in (args.range, args.frequency)):
        parser.error("--range and --frequency must be finite positive numbers")
    credentials = get_aws_credentials() if args.use_s3 else {}
    while True:
        run(args, credentials.get("aws_access_key_id"), credentials.get("aws_secret_access_key"),
            credentials.get("s3_bucket"))
        if args.once:
            break
        time.sleep(args.frequency * 60)


if __name__ == "__main__":
    main()
