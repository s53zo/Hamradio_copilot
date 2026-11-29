# Hamradio Copilot

A rolling view of signal-to-noise reports heard by selected amateur radio receivers. Based on an idea by Rudy, N2WQ. Reception data comes from PSK Reporter by Philip Gladstone and its MQTT feed, or from a DX Cluster over Telnet. [Live dashboard](https://azure.s53m.com/copilot/) · [MQTT feed](https://www.mqtt.pskreporter.info/)

## Run locally

The collector needs the Country Files `cty.plist` callsign dictionary in its working directory. Set `COPILOT_CTY` to use another path. The dictionary's exact-only callsigns and longest valid prefixes determine the transmitting station's CQ zone. [Country Files](https://www.country-files.com/)

Python 3.13 and the dependency versions in [requirements.txt](requirements.txt) were tested on Debian. Use the distro packages or install dependencies into a virtual environment. Start the following commands in separate terminals from the same working directory.

```sh
python3 connect.py -c mqtt -r 499,497,503,504,206,239
python3 webSNR.py -r 0.25 -o html
python3 webSNR_S53M.py -o html
python3 -m http.server 8080 --directory html
```

Open `/index.html` for all selected receivers or `/index_s53m.html` for S53M. Each grid covers 40 transmitting CQ zones and six bands. Cells show median SNR, the 25th and 75th percentiles, distinct receiver–transmitter pairs, and a smoothed trend. The default window is 15 minutes. The writer retains an hour of reports in SQLite.

- The `-r` on **connect.py** selects receiver ADIF country codes. MQTT defaults to verified TLS on port 1884. Use `--mqtt-host` and `--mqtt-port` for another broker and `--mqtt-plaintext` for a plaintext connection.
- To use Telnet, run `python3 connect.py -c telnet -l YOURCALL -r 499 --address telnet.reversebeacon.net --port 7001`. The collector reads CW, FT4, and FT8 DX lines.
- The `-r` on **webSNR.py** sets hours of observations, and `-f` sets minutes between snapshots. Use `--once` for a single refresh or `--receiver S53M --output-name s53m` for a named view. Static files are published to the output directory and working directory. Only changed assets and HTML are rewritten.
- Set `COPILOT_DB` to override the default `callsigns.db` for collection, rendering, maintenance and the slope tool.
- For S3, use `--use-s3 --s3-bucket BUCKET` and configure Boto3 credentials, for example an instance role or AWS profile. The publisher writes local assets, JSON (for the dashboard), and HTML. The bucket can also be set through `COPILOT_S3_BUCKET`.
- `analyzeSNR.py` produces the standalone legacy report with an optional `--include-solar-data` widget. Use a separate working and output directory to avoid overwriting the live dashboard. `slope.py` plots a selected zone and band's unsmoothed minute averages. `db_maintenance.py` performs optional index maintenance and VACUUM. Run scheduled maintenance as `hamradio-copilot` with `COPILOT_DB=/var/lib/hamradio-copilot/callsigns.db /usr/bin/python3 -IB /usr/local/lib/hamradio-copilot/db_maintenance.py`.

## Services

The repository ships three systemd units. They use the system Python, an unprivileged `hamradio-copilot` account, root-owned programs in `/usr/local/lib/hamradio-copilot`, private state in `/var/lib/hamradio-copilot`, and static files in `/opt/hamradio-copilot/html`. Serve that last directory with your web server. The collector writes the database and the renderers open it read-only.

On a new installation, install the system Python dependencies and run the following from the checkout with a trusted `cty.plist` present.

```sh
sudo ./deploy/install
sudo systemctl enable --now hamradio-copilot.service hamradio-copilot-web.service hamradio-copilot-web-S53M.service
```

For an existing deployment, back up the installed unit files, stop the three old services, and take a SQLite backup of the rolling database, including committed WAL records. Install the new layout, restore the database as `/var/lib/hamradio-copilot/callsigns.db` owned by `hamradio-copilot` with mode 0640, then start the units. Check both JSON files' generation times and the latest database timestamp. The installer leaves restarts and database migration to the operator. Re-run it and restart the units when deploying subsequent changes.

## Verification

```sh
python3 -m unittest discover -s tests -v
systemd-analyze verify "$PWD"/hamradio-copilot*.service
```
