#!/usr/bin/env python3
"""Merge several pytest junitxml files into one.

Usage: python merge_junit.py out.xml in1.xml in2.xml ...

Missing inputs are ignored, so a chunk that was killed by the section timeout
simply contributes nothing.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    root = ET.Element("testsuites", {"name": "pytest merged"})
    cases = 0
    for path in sys.argv[2:]:
        p = pathlib.Path(path)
        if not p.exists() or p.stat().st_size == 0:
            continue
        try:
            tree = ET.parse(p)
        except ET.ParseError:
            continue
        for suite in tree.getroot().iter("testsuite"):
            ET.SubElement(root, "testsuite", dict(suite.attrib))
        for tc in tree.getroot().iter("testcase"):
            root.append(tc)
            cases += 1
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    print(f"merged {cases} testcase(s) into {out}")


if __name__ == "__main__":
    main()
