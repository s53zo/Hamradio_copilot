import unittest

import connect


class CallsignTests(unittest.TestCase):
    def test_exact_entries_never_match_longer_calls(self):
        countries = {
            "K3RW": {"CQZone": 31, "ExactCallsign": True},
            "N4UC": {"CQZone": 4, "ExactCallsign": True},
            "K3": {"CQZone": 5},
            "N4": {"CQZone": 5},
        }
        resolve = connect.callsign_resolver(countries)
        for call, zone in [("K3RW", 31), ("K3RWR", 5), ("N4UC", 4), ("N4UCU", 5)]:
            self.assertEqual(resolve(call)["CQZone"], zone)


class ReportTests(unittest.TestCase):
    def test_report_admission(self):
        import json
        report = dict(rc="s53m", sc="K3RWR", ra=499, rp=0, t=10000, f=14074000)
        def parse(**changes):
            payload = json.dumps(report | changes).encode()
            return connect.parse_mqtt_spot(payload, {"499"}, lambda _: {"CQZone": 5}, 10001)
        self.assertEqual(parse(), (5, 20, 0, 10000, "S53M", "K3RWR"))
        self.assertIsNone(parse(ra=100))
        for changes in [dict(t=None), dict(t=1), dict(t=20000), dict(sc=[]),
                        dict(rp="NaN"), dict(f="inf"), dict(rp=True)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse(**changes)


class BatchTests(unittest.TestCase):
    def test_idle_and_shutdown_flush_once(self):
        from unittest.mock import patch
        with patch.object(connect, "db_file", ":memory:"):
            conn, _ = connect.setup_database()
        with conn:
            batch = connect.SpotBatch(conn)
            row = (5, 20, -1, connect.time.time(), "S53M", "K3RWR")
            batch.rows.append(row)
            batch.flush()
            self.assertEqual(len(batch.rows), 1)
            batch.deadline = 0
            batch.flush()
            batch.rows.append(row)
            batch.flush(force=True)
            self.assertEqual(conn.execute("select count(*) from callsigns").fetchone()[0], 2)
        conn.close()


class TelnetTests(unittest.TestCase):
    def test_login_handles_split_prompt_and_peer_eof(self):
        from unittest.mock import Mock
        sock = Mock()
        sock.recv.side_effect = [b"Please enter your ca", b"ll:"]
        connect.login_to_server(sock, "S53M")
        sock.sendall.assert_called_once_with(b"S53M\n")
        sock.setblocking.assert_called_once_with(False)
        sock.recv.side_effect = [b""]
        with self.assertRaises(ConnectionError):
            connect.login_to_server(sock, "S53M")
