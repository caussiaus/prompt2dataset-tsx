"""Round 1: Format normalization for golden alignment.
Maps extraction output formats to golden.jsonl expected formats.
Non-destructive post-processing — original values preserved in evidence."""
import re

# ── Flag normalization ──
FLAG_MAP = {
    "yes": "1", "y": "1", "true": "1", "1": "1",
    "no": "0", "n": "0", "false": "0", "none": "0", "": "0",
    "exploring": "3", "partial": "3", "in progress": "3",
}

def normalize_flag(value: str) -> str:
    """Map any flag value to golden format: 1, 0, or 3."""
    if value is None:
        return "0"
    v = str(value).strip().lower()
    # Check exact matches first
    if v in FLAG_MAP:
        return FLAG_MAP[v]
    # Check partial matches
    for key, mapped in FLAG_MAP.items():
        if key in v:
            return mapped
    return "0"  # Default safe

# ── Verification status normalization ──
VERIFICATION_MAP = {
    "limited assurance": "limited",
    "limited": "limited",
    "reasonable assurance": "reasonable",
    "reasonable": "reasonable",
    "none": "none",
    "no verification": "none",
    "not verified": "none",
}

def normalize_verification(value: str) -> str:
    """Map verification status to golden format."""
    if value is None:
        return "none"
    v = str(value).strip().lower()
    for key, mapped in VERIFICATION_MAP.items():
        if key in v:
            return mapped
    return v  # Pass through if unrecognized

# ── Numeric normalization ──
def normalize_numeric(value: str) -> str:
    """Clean numeric values: strip commas, units, whitespace. Return integer string."""
    if value is None:
        return ""
    v = str(value).strip()
    # Remove commas
    v = v.replace(",", "")
    # Strip common units
    v = re.sub(r"(?i)\s*(tco2e|tco₂e|mtco2e|ktco2e|tonnes?|tons?)\s*$", "", v)
    # Remove any remaining non-numeric except decimal point
    v = re.sub(r"[^\d.]", "", v)
    # Return as integer if possible
    try:
        return str(int(float(v)))
    except (ValueError, OverflowError):
        return v

# ── Field-specific normalizer ──
NORMALIZERS = {
    # Flag fields → 1/0/3
    "esg_report_flag": normalize_flag,
    "tcfd_reference_flag": normalize_flag,
    "sasb_reference_flag": normalize_flag,
    "gri_reference_flag": normalize_flag,
    "governance_incentives_flag": normalize_flag,
    "use_of_eacs_flag": normalize_flag,
    "tnfd_reference_flag": normalize_flag,
    "ifrs_reference_flag": normalize_flag,
    "use_of_carbon_credits_flag": normalize_flag,
    "sbti_held": normalize_flag,
    # Numeric fields → clean integers
    "scope_1_tco2e": normalize_numeric,
    "scope_2_location_tco2e": normalize_numeric,
    "scope_2_market_tco2e": normalize_numeric,
    "scope_3_tco2e": normalize_numeric,
    # Special string fields
    "emissions_verification_status": normalize_verification,
}

def normalize_field(field_id: str, value: str) -> str:
    """Apply field-specific normalization to extracted value."""
    if field_id in NORMALIZERS:
        return NORMALIZERS[field_id](value)
    return str(value).strip() if value else ""

# Export the module
__all__ = ["normalize_field", "normalize_flag", "normalize_numeric", "normalize_verification"]
