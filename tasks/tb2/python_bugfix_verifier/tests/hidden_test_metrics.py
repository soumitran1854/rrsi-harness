import unittest
from calc_metrics import compute_rates

class TestMetrics(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(compute_rates(3, 4), {'rate': 0.75})
    def test_zero_total(self):
        self.assertEqual(compute_rates(0, 0), {'rate': 0.0})

if __name__ == '__main__':
    unittest.main()
