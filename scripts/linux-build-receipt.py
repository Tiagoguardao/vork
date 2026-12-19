#!/usr/bin/env python3
"""Write the build receipt (footage reader and catalogue identities) from Cargo build messages."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PORTABLE_HEX = re.compile(r"[0-9a-f]{64}")
NATIVE_PROTOCOL = re.compile(r"v[1-9][0-9]*")


def compiled_metadata(messages, legacy_reader=None):
    records = []
    for line in messages:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # Build wrapper progress and Cargo's stderr may share the log.
        if (record.get("reason") == "build-script-executed"
                and record["package_id"].partition("#")[0].replace("\\", "/").endswith("/crates/vork-render")):
            env = dict(record.get("env", ()))
            reader = env.get("VORK_NATIVE_FOOTAGE_READER")
            if reader is None and legacy_reader and "vork_nvdecode" in record.get("cfgs", ()):
                reader = legacy_reader
            portable = env.get("VORK_PORTABLE_CATALOGUE")
            if portable is not None:
                if not isinstance(portable, str) or not PORTABLE_HEX.fullmatch(portable):
                    raise ValueError(f"invalid VORK_PORTABLE_CATALOGUE in build script env: {portable!r}")
                portable = f"vork-portable-catalogue-v1/{portable}/"
            protocol = env.get("VORK_NATIVE_CATALOGUE_PROTOCOL")
            if protocol is not None and (not isinstance(protocol, str) or not NATIVE_PROTOCOL.fullmatch(protocol)):
                raise ValueError(f"invalid VORK_NATIVE_CATALOGUE_PROTOCOL in build script env: {protocol!r}")
            records.append((reader, portable, protocol))
    if len(records) != 1:
        raise ValueError("expected one vork-render build-script-executed message")
    return records[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    requirement = parser.add_mutually_exclusive_group(required=True)
    requirement.add_argument("--requirements", type=Path)
    requirement.add_argument("--required-reader", help="empty if the source has no requirement")
    parser.add_argument("--legacy-nvdec", action="store_true",
                        help="accept the historical Cargo cfg record for pre-declaration commits")
    parser.add_argument("messages", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    required = (json.loads(args.requirements.read_text())["native_footage_reader"]
                if args.requirements else args.required_reader)
    if args.legacy_nvdec and (args.requirements or not required):
        parser.error("--legacy-nvdec is only for an explicit historical reader requirement")
    with args.messages.open() as messages:
        actual, portable, protocol = compiled_metadata(messages, required if args.legacy_nvdec else None)
    if required and actual != required:
        raise ValueError(f"Linux package requires {required}, Cargo built {actual or 'portable footage'}")
    checksum = hashlib.sha256()
    with args.binary.open("rb") as binary:
        for block in iter(lambda: binary.read(1024 * 1024), b""):
            checksum.update(block)
    receipt = dict(binary_sha256=checksum.hexdigest(), native_footage_reader=actual)
    if portable is not None:
        receipt["portable_catalogue"] = portable
    if protocol is not None:
        receipt["native_catalogue_protocol"] = protocol
    args.receipt.write_text(json.dumps(receipt, sort_keys=True) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
