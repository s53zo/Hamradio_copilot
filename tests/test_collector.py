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
