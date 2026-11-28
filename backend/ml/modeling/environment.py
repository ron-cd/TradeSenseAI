import argparse

import json

import platform

import re

import subprocess

import sys

import tempfile


from pathlib import Path

from urllib.parse import urlsplit


from ml.modeling.model_config import (
    EXPECTED_PYTHON_VERSION,
    PROTECTED_PACKAGES,
    MODEL_PACKAGES,
)


# ============================================================
# Local Environment Records
# ============================================================


SETUP_DIRECTORY = (

    Path(sys.prefix)

    / "tradesense-ml-setup"

)


STATE_PATH = (

    SETUP_DIRECTORY

    / "installation_state.json"

)


LOCK_PATH = (

    SETUP_DIRECTORY

    / "requirements-ml.lock.txt"

)


REPORT_PATH = (

    SETUP_DIRECTORY

    / "pip_resolution.json"

)


FINAL_INVENTORY_PATH = (

    SETUP_DIRECTORY

    / "installed_packages.json"

)


PYPI_INDEX = "https://pypi.org/simple"


# ============================================================
# Package Name Normalization
# ============================================================


def normalize_name(name):

    return re.sub(

        r"[-_.]+",

        "-",

        name,

    ).lower()


# ============================================================
# Execute pip Using the Active Python Interpreter
# ============================================================


def run_pip(*arguments, capture=False):

    command = [

        sys.executable,

        "-m",

        "pip",

        "--isolated",

        *arguments,

    ]


    return subprocess.run(

        command,

        check=True,

        text=True,

        capture_output=capture,

        encoding="utf-8",

    )


# ============================================================
# Installed Package Inventory
# ============================================================


def installed_packages():

    result = run_pip(

        "list",

        "--format=json",

        capture=True,

    )


    packages = json.loads(

        result.stdout

    )


    inventory = {}


    for package in packages:

        name = normalize_name(

            package["name"]

        )


        if name in inventory:

            raise ValueError(

                f"Duplicate installed package: {name}"

            )


        inventory[name] = package["version"]


    return dict(

        sorted(inventory.items())

    )


# ============================================================
# Verify the Existing Preprocessing Runtime
# ============================================================


def verify_protected_environment(inventory):

    if sys.prefix == sys.base_prefix:

        raise RuntimeError(

            "Activate the project virtual environment first."

        )


    if platform.python_implementation() != "CPython":

        raise RuntimeError(

            "Expected the approved CPython environment."

        )


    actual_python = platform.python_version()


    if actual_python != EXPECTED_PYTHON_VERSION:

        raise RuntimeError(

            f"Unexpected Python version: {actual_python}"

        )


    for name, expected in PROTECTED_PACKAGES.items():

        actual = inventory.get(name)


        if actual != expected:

            raise RuntimeError(

                f"Protected package mismatch: "

                f"{name}, expected {expected}, "

                f"received {actual}"

            )


# ============================================================
# Verify the Proposed Installation Plan
# ============================================================


def extract_install_plan(report, before):

    if report.get("version") != "1":

        raise ValueError(

            "Unsupported pip installation report version."

        )


    records = report.get("install")


    if not isinstance(records, list):

        raise ValueError(

            "Invalid pip installation report."

        )


    additions = {}


    for record in records:

        metadata = record["metadata"]


        name = normalize_name(

            metadata["name"]

        )


        version = metadata["version"]


        # Never permit the resolver to replace any
        # previously installed package.

        if name in before:

            raise ValueError(

                f"Installation would replace "

                f"an existing package: {name}"

            )


        if name in additions:

            raise ValueError(

                f"Duplicate planned package: {name}"

            )


        if record.get("is_yanked", False):

            raise ValueError(

                f"Yanked release rejected: {name}"

            )


        download = record["download_info"]


        url = urlsplit(

            download["url"]

        )


        # Only allow binary wheels from the official
        # Python package distribution hosts.

        if (

            url.scheme != "https"

            or url.hostname not in {

                "files.pythonhosted.org",

                "pypi.org",

            }

            or not url.path.lower().endswith(".whl")

        ):

            raise ValueError(

                f"Unapproved package download: {name}"

            )


        digest = (

            download

            .get("archive_info", {})

            .get("hashes", {})

            .get("sha256")

        )


        if (

            not isinstance(digest, str)

            or re.fullmatch(

                r"[0-9a-fA-F]{64}",

                digest,

            ) is None

        ):

            raise ValueError(

                f"Missing wheel SHA-256: {name}"

            )


        # Versions come from pip package metadata.
        # Reject whitespace and requirement-file control characters.

        if not re.fullmatch(

            r"[A-Za-z0-9.!+_-]+",

            version,

        ):

            raise ValueError(

                f"Invalid package version: {name}"

            )


        if not re.fullmatch(

            r"[a-z0-9]+(?:-[a-z0-9]+)*",

            name,

        ):

            raise ValueError(

                "Invalid package name."

            )


        additions[name] = {

            "version": version,

            "sha256": digest.lower(),

        }


    # Verify the final proposed environment contains
    # all three exact modeling package versions.

    proposed = dict(before)


    proposed.update({

        name: record["version"]

        for name, record in additions.items()

    })


    for name, expected in MODEL_PACKAGES.items():

        if proposed.get(name) != expected:

            raise ValueError(

                f"Unapproved modeling version: {name}"

            )


    return dict(

        sorted(additions.items())

    )


# ============================================================
# Deterministic Requirements Lock Contents
# ============================================================


def lock_contents(additions):

    lines = [

        (

            f"{name}=={record['version']} "

            f"--hash=sha256:{record['sha256']}"

        )

        for name, record in sorted(additions.items())

    ]


    if not lines:

        return ""


    return "\n".join(lines) + "\n"


# ============================================================
# Expected Environment After Installation
# ============================================================


def expected_inventory(state):

    expected = dict(

        state["before"]

    )


    for name, record in state["additions"].items():

        if name in expected:

            raise ValueError(

                f"Plan replaces an existing package: {name}"

            )


        expected[name] = record["version"]


    return expected


# ============================================================
# Verify Exact Package Inventory
# ============================================================


def verify_inventory(actual, expected):

    if actual != expected:

        changed = sorted(

            name

            for name in set(actual) | set(expected)

            if actual.get(name) != expected.get(name)

        )


        raise ValueError(

            "Installed package inventory mismatch: "

            + ", ".join(changed)

        )


# ============================================================
# Read and Write JSON Records
# ============================================================


def write_json(path, value):

    with Path(path).open(

        "w",

        encoding="utf-8",

    ) as handle:

        json.dump(

            value,

            handle,

            indent=4,

            sort_keys=True,

            allow_nan=False,

        )


        handle.write("\n")


def read_json(path):

    with Path(path).open(

        encoding="utf-8"

    ) as handle:

        return json.load(handle)


# ============================================================
# Preflight Dependency Resolution
# ============================================================


def preflight():

    before = installed_packages()


    verify_protected_environment(before)


    if SETUP_DIRECTORY.exists():

        raise FileExistsError(

            "A Phase 3.1 installation record already exists. "

            "Use install or verify instead."

        )


    print("Existing preprocessing environment: PASSED")


    # Confirm the existing environment is already consistent.

    run_pip("check")


    # Protect every existing installed package.
    # Do not let pip upgrade or downgrade dependencies.

    with tempfile.TemporaryDirectory() as temporary:

        directory = Path(temporary)


        constraints_path = (

            directory / "existing_constraints.txt"

        )


        constraints_path.write_text(

            "".join(

                f"{name}=={version}\n"

                for name, version in before.items()

            ),

            encoding="utf-8",

        )


        report_path = (

            directory / "resolution.json"

        )


        requirements = [

            f"{name}=={version}"

            for name, version in MODEL_PACKAGES.items()

        ]


        print()

        print("Resolving modeling dependencies...")

        print("No packages will be installed.")

        print()


        run_pip(

            "install",

            "--dry-run",

            "--only-binary=:all:",

            "--index-url",

            PYPI_INDEX,

            "--constraint",

            str(constraints_path),

            "--report",

            str(report_path),

            *requirements,

        )


        report = read_json(report_path)


    additions = extract_install_plan(

        report,

        before,

    )


    # Verify that dry-run resolution did not modify
    # any installed package version.

    verify_inventory(

        installed_packages(),

        before,

    )


    state = {

        "python": EXPECTED_PYTHON_VERSION,

        "before": before,

        "additions": additions,

        "requested": dict(MODEL_PACKAGES),

    }


    # Persist records only after successful resolution.

    SETUP_DIRECTORY.mkdir(

        parents=True,

        exist_ok=False,

    )


    write_json(

        REPORT_PATH,

        report,

    )


    write_json(

        STATE_PATH,

        state,

    )


    LOCK_PATH.write_text(

        lock_contents(additions),

        encoding="utf-8",

    )


    print()

    print("Approved packages to add:")


    for name, record in additions.items():

        print(

            f"  {name}=={record['version']}"

        )


    if not additions:

        print("  All requested packages are already installed.")


    print()

    print(

        f"Existing packages protected: {len(before)}"

    )


    print(

        f"New packages planned: {len(additions)}"

    )


    print()

    print(f"Resolution report:\n{REPORT_PATH}")

    print(f"\nHashed requirements:\n{LOCK_PATH}")


    print()

    print("Existing package versions unchanged: PASSED")

    print("Binary wheel resolution: PASSED")

    print("Installation plan validation: PASSED")

    print()

    print("DEPENDENCY PREFLIGHT: PASSED")

    print("No packages were installed.")


# ============================================================
# Verify Saved Installation Records
# ============================================================


def load_installation_state():

    state = read_json(STATE_PATH)


    if state["python"] != EXPECTED_PYTHON_VERSION:

        raise ValueError(

            "Installation Python version mismatch."

        )


    if state["requested"] != dict(MODEL_PACKAGES):

        raise ValueError(

            "Modeling dependency configuration changed."

        )


    verified_plan = extract_install_plan(

        read_json(REPORT_PATH),

        state["before"],

    )


    if verified_plan != state["additions"]:

        raise ValueError(

            "Installation plan mismatch."

        )


    if LOCK_PATH.read_text(

        encoding="utf-8"

    ) != lock_contents(verified_plan):

        raise ValueError(

            "Requirements lock mismatch."

        )


    return state


# ============================================================
# Explicit Installation Operation
# ============================================================


def install():

    state = load_installation_state()


    before = state["before"]


    expected = expected_inventory(state)


    actual = installed_packages()


    verify_protected_environment(actual)


    if actual == expected:

        print(

            "Approved package inventory already installed."

        )


        verify()


        return


    # Abort if anything changed after preflight.

    verify_inventory(

        actual,

        before,

    )


    if state["additions"]:

        run_pip(

            "install",

            "--no-deps",

            "--require-hashes",

            "--only-binary=:all:",

            "--index-url",

            PYPI_INDEX,

            "--requirement",

            str(LOCK_PATH),

        )


    verify()


# ============================================================
# Post-Installation Verification
# ============================================================


def verify():

    state = load_installation_state()


    actual = installed_packages()


    verify_protected_environment(actual)


    verify_inventory(

        actual,

        expected_inventory(state),

    )


    run_pip("check")


    write_json(

        FINAL_INVENTORY_PATH,

        actual,

    )


    print()

    print("Approved Python and preprocessing versions: PASSED")

    print("Original package inventory preserved: PASSED")

    print("Approved modeling package versions: PASSED")

    print("Dependency consistency: PASSED")


    print()

    print("Modeling dependencies:")


    for name, version in MODEL_PACKAGES.items():

        print(

            f"  {name}=={actual[name]}"

        )


    print()

    print(

        f"Installed package inventory:\n"

        f"{FINAL_INVENTORY_PATH}"

    )


    print()

    print("MODELING ENVIRONMENT VERIFICATION: PASSED")


# ============================================================
# Command-Line Interface
# ============================================================


def main():

    parser = argparse.ArgumentParser(

        description="Protected TradeSense AI ML installation"

    )


    parser.add_argument(

        "operation",

        choices=[

            "preflight",

            "install",

            "verify",

        ],

    )


    args = parser.parse_args()


    operations = {

        "preflight": preflight,

        "install": install,

        "verify": verify,

    }


    operations[args.operation]()


if __name__ == "__main__":

    main()