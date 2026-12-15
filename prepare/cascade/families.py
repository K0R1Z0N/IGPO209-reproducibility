"""Attack-family mapping for CICIoT2023.

Leave-one-FAMILY-out is the zero-day surrogate: excluding a single variant
(e.g. DDoS-SYN) while its siblings stay in training is not a credible
"unseen" attack, so we always exclude a whole family.
"""
from __future__ import annotations

import re

BENIGN = "Benign"

# Order matters: first matching pattern wins.
_CICIOT2023_RULES: list[tuple[str, str]] = [
    (r"^benign", BENIGN),
    (r"^ddos", "DDoS"),
    (r"^dos", "DoS"),
    (r"^mirai", "Mirai"),
    (r"^recon|vulnerabilityscan", "Recon"),
    (r"spoof", "Spoofing"),
    (r"bruteforce", "BruteForce"),
    (r"browserhijack|backdoor|xss|upload|sqlinjection|commandinjection", "Web"),
]


def ciciot2023_family(label: str) -> str:
    """Map a raw CICIoT2023 label (e.g. 'DDoS-SYN_Flood') to its family."""
    key = re.sub(r"[\s_\-]", "", str(label)).lower()
    for pattern, family in _CICIOT2023_RULES:
        if re.search(pattern.replace("-", "").replace("_", ""), key):
            return family
    raise ValueError(f"Unknown CICIoT2023 label: {label!r} - add it to families.py")


FAMILY_MAPPERS = {"ciciot2023": ciciot2023_family}
