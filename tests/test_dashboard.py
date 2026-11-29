import json
import os
import sqlite3
import tempfile
import time
import unittest
from argparse import Namespace
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import connect
import webSNR
from publication import ASSETS, S3Publisher


class DashboardTests(unittest.TestCase):
    def test_receiver_empty_window_replaces_old_data_and_keeps_shell(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, COPILOT_DB="callsigns.db"):
            conn, _ = connect.setup_database()
            minute = int(time.time() // 60) * 60 - 120
            with conn:
                conn.executemany("insert into callsigns values (?,?,?,?,?,?)", [
                    (5, 20, -6, minute, "S53M", "K3RWR"),
                    (5, 20, 0, minute + 60, "S53M", "K3RWR"),
                    (5, 20, 12, minute + 60, "S53M", "N4UCU"),
                    (5, 20, 70, minute, "OTHER", "K3RWR"),
                ])
            args = Namespace(range=0.25, receiver="S53M", output_name="s53m",
                             output_folder="html", debug=False)
            webSNR.run(args)
            output = Path("html")
            data_path = output / "data_s53m.json"
            shell = output / "index_s53m.html"
            stamp = shell.stat().st_mtime_ns
            data = json.loads(data_path.read_text())
            self.assertEqual(len(data["zones"]), 40)
            cell = data["zones"][4]["bands"]["20"]
            self.assertEqual([cell[k] for k in ("q1", "median", "q3", "count")], [-3, 0, 6, 2])
            self.assertEqual(cell["sparkline"], [-6, -2])
            self.assertAlmostEqual(cell["slope"], 4)
            self.assertEqual(cell["stations"], ["K3RWR", "N4UCU"])
            self.assertIsNotNone(data["last_observed_at"])
            with conn:
                conn.execute("delete from callsigns where spotter='S53M'")
            conn.close()
            webSNR.run(args)
            data = json.loads(data_path.read_text())
            self.assertIsNone(data["last_observed_at"])
            self.assertEqual(sum(c["count"] for z in data["zones"] for c in z["bands"].values()), 0)
            self.assertEqual(shell.stat().st_mtime_ns, stamp)
            self.assertIn("data_s53m.json", shell.read_text())
            self.assertEqual(json.loads(Path("data_s53m.json").read_bytes()), data)

            client = Mock()
            publisher = S3Publisher("test-bucket", client)
            for _ in range(2):
                publisher.publish(output, shell.name, data_path.name)
            keys = [call.kwargs["Key"] for call in client.put_object.call_args_list]
            self.assertEqual(keys, [*ASSETS.values(), data_path.name, shell.name, data_path.name])

    def test_failed_atomic_replace_keeps_previous_snapshot(self):
        from publication import atomic_write
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            atomic_write(path, b"original")
            with patch("publication.os.replace", side_effect=OSError), self.assertRaises(OSError):
                atomic_write(path, b"new")
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [path])
