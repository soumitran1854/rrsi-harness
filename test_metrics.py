from calc_metrics import compute_rates
assert compute_rates([10, 20, 30]) == 20.0
assert compute_rates([]) == 0.0, 'Empty list should return 0.0'
assert compute_rates([10, True, False, 20]) == 15.0, 'Booleans must be ignored'
print('ALL_TESTS_PASSED')
