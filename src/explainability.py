"""Explainable natural-language change narratives grounded strictly in computed metrics."""

from __future__ import annotations


def explain_change_cluster(
    cluster_id: int,
    lon: float,
    lat: float,
    area_ha: float,
    ndvi_before: float,
    ndvi_after: float,
    ndmi_before: float | None,
    ndmi_after: float | None,
    nbr_before: float | None,
    nbr_after: float | None,
    confidence: float,
) -> str:
    """Generate a factual, non-fabricated explanation for a detected deforestation hotspot."""
    d_ndvi = ndvi_after - ndvi_before
    parts = [
        f"Hotspot #{cluster_id} at ({lat:.4f}°, {lon:.4f}°) covers {area_ha:.2f} ha "
        f"with {confidence * 100:.1f}% detection confidence.",
        f"Mean NDVI dropped from {ndvi_before:.3f} to {ndvi_after:.3f} (ΔNDVI = {d_ndvi:+.3f}).",
    ]

    drivers: list[str] = []
    if nbr_before is not None and nbr_after is not None:
        d_nbr = nbr_after - nbr_before
        parts.append(f"Mean NBR shifted from {nbr_before:.3f} to {nbr_after:.3f} (ΔNBR = {d_nbr:+.3f}).")
        if d_nbr <= -0.20:
            drivers.append("severe burn/fire scar signature (strong negative ΔNBR)")

    if ndmi_before is not None and ndmi_after is not None:
        d_ndmi = ndmi_after - ndmi_before
        parts.append(f"Canopy moisture NDMI changed from {ndmi_before:.3f} to {ndmi_after:.3f} (ΔNDMI = {d_ndmi:+.3f}).")
        if d_ndmi <= -0.12:
            drivers.append("pronounced canopy moisture loss consistent with structural clearing")

    if not drivers:
        drivers.append("canopy greenness decline exceeding multi-temporal threshold")

    parts.append(f"Probable physical indicators: {', '.join(drivers)}.")

    if area_ha >= 10.0:
        parts.append("Recommended action: Priority field/high-res verification for large-scale clearing or land-use conversion.")
    else:
        parts.append("Recommended action: Inspect high-resolution imagery to distinguish smallholder clearing or selective logging from temporary disturbance.")

    return " ".join(parts)
