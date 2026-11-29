#!/usr/bin/env python3
# connect.py

import re
from functools import lru_cache
import socket
import plistlib
from datetime import datetime, timedelta
import sqlite3
import argparse
import os
import uuid
import signal
from threading import Event
import select
import time
import logging
import paho.mqtt.client as mqtt
import json
import math
from collections import Counter

# Regular expression pattern for telnet data
telnet_pattern = re.compile(
    r'DX de (\S+):\s+(\d+\.\d+)\s+(\S+)\s+(FT8|FT4|CW)\s+([+-]?\d+)\s*dB'
)

# SQLite database file name
db_file = os.environ.get("COPILOT_DB", "callsigns.db")


def setup_database():
    """
    Sets up the SQLite database and creates the necessary table if it doesn't exist.
    Includes the 'spotted_station' field.
    """
    logging.debug("Setting up the database.")
    conn = sqlite3.connect(db_file, timeout=5)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    cursor = conn.cursor()

    # Create table to store callsign information if it doesn't already exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS callsigns (
            zone INTEGER,
            band INTEGER,
            snr INTEGER,
            timestamp REAL,
            spotter TEXT,
            spotted_station TEXT
        )
    ''')

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON callsigns(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_spotter_timestamp ON callsigns(spotter, timestamp)")
    conn.commit()
    logging.debug("Database setup complete.")
    return conn, cursor

def insert_batch(cursor, buffer_list):
    """
    Inserts a batch of data into the SQLite database using executemany.
    Now includes 'spotted_station'.
    """
    logging.debug(f"Inserting batch of {len(buffer_list)} entries into the database.")
    cursor.executemany('''
        INSERT INTO callsigns (zone, band, snr, timestamp, spotter, spotted_station)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', buffer_list)

def delete_old_entries(cursor):
    """
    Deletes entries older than 60 minutes from the SQLite database to keep the data current.
    """
    time_ago = datetime.now().timestamp() - timedelta(minutes=60).total_seconds()
    logging.debug(f"Deleting entries older than timestamp {time_ago}.")
    cursor.execute('DELETE FROM callsigns WHERE timestamp IS NULL OR timestamp <= ?', (time_ago,))

def callsign_resolver(cty_list):
    """Bind the lookup table and a bounded cache to this collector instance."""
    @lru_cache(maxsize=16384)
    def resolve(call_sign):
        for length in range(len(call_sign), 0, -1):
            info = cty_list.get(call_sign[:length])
            if info and (length == len(call_sign) or not info.get("ExactCallsign")):
                return {"CQZone": info.get("CQZone"), "CountryCode": info.get("ADIF")}
        return None

    return resolve


def calculate_band(freq, is_telnet=True):
    """
    Calculate the radio band category based on the frequency.
    For telnet data, the frequency is in kHz.
    For MQTT data, the frequency is in Hz.
    """
    logging.debug(f"Calculating band for frequency '{freq}' with is_telnet={is_telnet}.")

    if is_telnet:
        freq_khz = float(freq)  # Frequency is in kHz
    else:
        freq_hz = float(freq)
        freq_khz = freq_hz / 1000.0  # Convert Hz to kHz

    if 1800 <= freq_khz <= 2000:
        return 160
    elif 3500 <= freq_khz <= 4000:
        return 80
    elif 7000 <= freq_khz <= 7300:
        return 40
    elif 10100 <= freq_khz <= 10150:
        return 30
    elif 14000 <= freq_khz <= 14350:
        return 20
    elif 18068 <= freq_khz <= 18168:
        return 17
    elif 21000 <= freq_khz <= 21450:
        return 15
    elif 24890 <= freq_khz <= 24990:
        return 12
    elif 28000 <= freq_khz <= 29700:
        return 10
    elif 50000 <= freq_khz <= 54000:
        return 6
    else:
        logging.debug(f"Frequency '{freq_khz}' does not match any known band.")
        return None

def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("invalid number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def parse_mqtt_spot(payload, receiver_countries, resolve, now):
    if len(payload) > 16384:
        raise ValueError("oversize report")
    spot = json.loads(payload.decode("utf-8"))
    if not isinstance(spot, dict):
        raise ValueError("expected a report object")
    if str(spot.get("ra")) not in receiver_countries:
        return None
    calls = []
    for key in ("rc", "sc"):
        call = spot.get(key)
        if not isinstance(call, str) or not re.fullmatch(r"[A-Za-z0-9/_-]{1,32}", call):
            raise ValueError("invalid callsign")
        calls.append(call.upper())
    receiver, transmitter = calls
    timestamp = finite_number(spot.get("t"))
    if not now - 3600 < timestamp <= now + 300:
        raise ValueError("timestamp outside retention or clock tolerance")
    snr = finite_number(spot.get("rp"))
    band = calculate_band(finite_number(spot.get("f")), is_telnet=False)
    station = resolve(transmitter)
    if band and station and station["CQZone"] and resolve(receiver):
        return station["CQZone"], band, snr, timestamp, receiver, transmitter
    return None


def login_to_server(s, login_callsign):
    """
    Handles the login process with the DX Cluster server.
    """
    deadline = time.monotonic() + 15
    prompt = b""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("DX cluster login timed out")
        s.settimeout(remaining)
        chunk = s.recv(1024)
        if not chunk:
            raise ConnectionError("DX cluster closed during login")
        prompt = (prompt + chunk.lower())[-2048:]
        if b"login:" in prompt or b"call:" in prompt:
            s.sendall((login_callsign + "\n").encode())
            s.setblocking(False)
            return


def reconnect(host, port, login_callsign, max_retries=10):
    for attempt in range(max_retries):
        try:
            sock = socket.create_connection((host, port), timeout=10)
            try:
                login_to_server(sock, login_callsign)
            except BaseException:
                sock.close()
                raise
            return sock
        except OSError:
            if attempt + 1 == max_retries:
                raise
            logging.warning("DX cluster connection failed, retrying", exc_info=True)
            time.sleep(min(60, 5 * 2 ** attempt))


class SpotBatch:
    def __init__(self, connection):
        self.connection = connection
        self.rows = []
        self.deadline = time.monotonic() + 30

    def flush(self, force=False):
        if not force and len(self.rows) < 500 and time.monotonic() < self.deadline:
            return
        # The connection context rolls back inserts too if retention or commit fails.
        while True:
            try:
                with self.connection:
                    cursor = self.connection.cursor()
                    insert_batch(cursor, self.rows)
                    delete_old_entries(cursor)
                break
            except sqlite3.OperationalError as exc:
                if getattr(exc, "sqlite_errorcode", 0) & 0xff not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                logging.warning("Database busy, retaining %d pending spots", len(self.rows))
                time.sleep(0.5)
        self.rows.clear()
        self.deadline = time.monotonic() + 30


def collect_telnet(batch, receiver_countries, resolve, host, port, login_callsign, stopped):
    sock = None
    partial = ""
    retry_at = 0
    delay = 5
    try:
        while not stopped.is_set():
            batch.flush()
            if sock is None:
                if time.monotonic() < retry_at:
                    stopped.wait(1)
                    continue
                try:
                    sock = reconnect(host, port, login_callsign, max_retries=1)
                except OSError as exc:
                    logging.warning("DX cluster connection failed: %s", exc)
                    retry_at = time.monotonic() + delay
                    delay = min(60, delay * 2)
                    continue
                delay = 5
            try:
                if not select.select([sock], [], [], 1)[0]:
                    continue
                chunk = sock.recv(4096)
                if not chunk:
                    raise ConnectionError("DX cluster closed connection")
                lines = (partial + chunk.decode("utf-8", errors="ignore")).split("\n")
                partial = lines.pop()
                if len(partial) > 16384:
                    raise ConnectionError("DX cluster line exceeds size limit")
            except OSError as exc:
                logging.warning("Reconnecting to DX cluster: %s", exc)
                sock.close()
                sock = None
                partial = ""
                retry_at = time.monotonic() + delay
                continue
            for line in lines:
                match = telnet_pattern.search(line)
                if not match:
                    continue
                receiver, frequency, transmitter, _, snr = match.groups()
                receiver = receiver.rstrip("-#").upper()
                transmitter = transmitter.upper()
                site = resolve(receiver)
                if not site or str(site["CountryCode"]) not in receiver_countries:
                    continue
                station = resolve(transmitter)
                band = calculate_band(frequency)
                if station and station["CQZone"] and band:
                    batch.rows.append((station["CQZone"], band, float(snr), time.time(),
                                       receiver, transmitter))
    finally:
        if sock:
            sock.close()


def collect_mqtt(batch, receiver_countries, resolve, host, port, stopped, tls=True):
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"copilot-{uuid.uuid4().hex}")
    if tls:
        client.tls_set()
    rejected = Counter()

    def on_connect(client, userdata, flags, rc, properties):
        if rc != 0:
            logging.warning("MQTT broker refused connection: %s", rc)
            return
        for country in receiver_countries:
            client.subscribe(f"pskr/filter/v2/+/+/+/+/+/+/+/{country}")

    def on_message(client, userdata, msg):
        try:
            row = parse_mqtt_spot(msg.payload, receiver_countries, resolve, time.time())
        except (ValueError, OverflowError, RecursionError) as exc:
            rejected[type(exc).__name__] += 1
            logging.debug("Discarded invalid MQTT report: %s", exc)
            return
        if row:
            batch.rows.append(row)

    client.on_connect = on_connect
    client.on_message = on_message
    connected = False
    delay = 1
    retry_at = 0
    report_at = time.monotonic() + 60
    try:
        while not stopped.is_set():
            batch.flush()
            now = time.monotonic()
            if now >= report_at:
                if rejected:
                    logging.warning("Rejected MQTT reports: %s", dict(rejected))
                    rejected.clear()
                report_at = now + 60
            if now < retry_at:
                stopped.wait(min(1, retry_at - now))
                continue
            try:
                if not connected:
                    rc = client.connect(host, port, keepalive=60)
                    if rc != mqtt.MQTT_ERR_SUCCESS:
                        raise ConnectionError(mqtt.error_string(rc))
                    connected = True
                rc = client.loop(timeout=1)
                if rc != mqtt.MQTT_ERR_SUCCESS:
                    raise ConnectionError(mqtt.error_string(rc))
                if client.is_connected():
                    delay = 1
            except OSError as exc:
                client.disconnect()
                connected = False
                logging.warning("MQTT connection failed, retrying in %ss: %s", delay, exc)
                retry_at = time.monotonic() + delay
                delay = min(delay * 2, 60)
    finally:
        client.disconnect()


def notify_ready():
    """Release systemd dependents after SQLite has created the schema and WAL files."""
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        if address.startswith("@"):
            address = "\0" + address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            notifier.sendto(b"READY=1", address)


def run(connection_type, receiver_countries, mqtt_host, mqtt_port, host, port, login_callsign, mqtt_tls=True):
    with open(os.environ.get("COPILOT_CTY", "cty.plist"), "rb") as source:
        resolve = callsign_resolver(plistlib.load(source))
    conn, _ = setup_database()
    batch = SpotBatch(conn)
    stopped = Event()
    def stop(signum, frame):
        stopped.set()
    original_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        notify_ready()
        if connection_type == "mqtt":
            collect_mqtt(batch, receiver_countries, resolve, mqtt_host, mqtt_port, stopped, mqtt_tls)
        else:
            collect_telnet(batch, receiver_countries, resolve, host, port, login_callsign, stopped)
    finally:
        try:
            batch.flush(force=True)
        finally:
            conn.close()
            for sig, handler in original_handlers.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    # Argument parser for command-line options
    parser = argparse.ArgumentParser(description="Connect to a DX Cluster or MQTT broker, collect spotted callsigns, and store them in an SQLite database.")
    parser.add_argument("-c", "--connection-type", choices=['telnet', 'mqtt'], default='telnet', help="Choose the connection type: telnet or mqtt")
    parser.add_argument("-r", "--receiver-countries", help="Specify the receiver country codes (ADIF codes) to track, comma-separated", required=True)
    parser.add_argument("-d", "--debug", help="Enable debug output", action='store_true')

    # Telnet-specific arguments
    parser.add_argument("-a", "--address", help="Specify hostname/address of the DX Cluster", default=os.getenv("DX_CLUSTER_HOST", "telnet.reversebeacon.net"))
    parser.add_argument("-p", "--port", help="Specify port for the DX Cluster", type=int, default=int(os.getenv("DX_CLUSTER_PORT", 7001)))
    parser.add_argument("-l", "--login-callsign", help="Specify the callsign to send during login (for telnet)", default="")

    # MQTT-specific arguments
    parser.add_argument("--mqtt-host", help="Specify hostname/address of the MQTT broker", default="mqtt.pskreporter.info")
    parser.add_argument("--mqtt-port", help="Specify port for the MQTT broker", type=int, default=None)
    parser.add_argument("--mqtt-plaintext", action="store_true", help="Use unencrypted MQTT for a local broker")

    args = parser.parse_args()

    # Set up logging configuration based on debug flag
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s [%(levelname)s] %(message)s')
    else:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    # Process receiver countries input
    receiver_countries = [code.strip() for code in args.receiver_countries.split(',')]
    logging.debug(f"Receiver countries to track: {receiver_countries}")

    # Run the main function with provided arguments
    run(args.connection_type, receiver_countries, args.mqtt_host, args.mqtt_port or (1883 if args.mqtt_plaintext else 1884),
        args.address, args.port, args.login_callsign, mqtt_tls=not args.mqtt_plaintext)
