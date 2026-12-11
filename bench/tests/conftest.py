def pytest_configure(config):
    config.addinivalue_line("markers", "sim: runs MuJoCo rollouts from bench/starts (slow)")
