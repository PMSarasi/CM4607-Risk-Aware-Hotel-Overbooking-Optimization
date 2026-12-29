"""Verify the local project setup before running the notebooks."""
import hashlib
import platform
import sys
from config import (
    PROJECT_NAME, MODULE_CODE, MODULE_NAME, BASE_DIR, RANDOM_SEED,
    RAW_DATA_PATH, REQUIRED_DIRECTORIES, create_project_directories,
)

EXPECTED_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"


def verify_project_setup():
    create_project_directories()
    print(f"{MODULE_CODE} - {MODULE_NAME}")
    print(PROJECT_NAME)
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Project: {BASE_DIR}")
    print(f"Random seed: {RANDOM_SEED}")
    checks = {}
    for directory in REQUIRED_DIRECTORIES:
        checks[str(directory.relative_to(BASE_DIR))] = directory.is_dir()
    checks["Raw dataset exists"] = RAW_DATA_PATH.is_file()
    if RAW_DATA_PATH.is_file():
        digest = hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest()
        checks["Raw dataset SHA-256 matches original"] = digest == EXPECTED_SHA256
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"Passed: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


def main():
    return verify_project_setup()


if __name__ == "__main__":
    raise SystemExit(main())
