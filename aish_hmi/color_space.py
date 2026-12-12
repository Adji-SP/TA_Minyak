"""Color transforms used by the workbook and historical ANN ensemble."""
import numpy as np

CLASS_NAMES = {0: "Kuning Pucat", 1: "Kuning Kecoklatan"}
RGB = ("R", "G", "B")
LINEAR_CHROMA = ("r_linear", "g_linear", "b_linear")
REFERENCE_LAB = ("L_reference", "a_reference", "b_reference")
HSV_HS = ("hue_srgb", "saturation_srgb")
FEATURE_SETS = {
    "rgb": RGB,
    "normalized_rgb": LINEAR_CHROMA,
    "lab": REFERENCE_LAB,
    "ab": REFERENCE_LAB[1:],
    "rgb_lab": RGB + REFERENCE_LAB,
    "chroma_hs": LINEAR_CHROMA + HSV_HS,
}
XYZ_FROM_LINEAR_RGB = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
D65 = np.array([95.047, 100.0, 108.883])


def research_features(rgb):
    """Transform rounded mean sRGB rows, with HSV on a 0–1 scale."""
    rgb = np.atleast_2d(np.asarray(rgb, dtype=np.float64))
    if rgb.ndim != 2 or rgb.shape[1] != 3 or not np.isfinite(rgb).all() or ((rgb < 0) | (rgb > 255)).any():
        raise ValueError("Expected finite R, G, B in [0, 255]")
    s = np.rint(rgb) / 255
    linear = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    total = linear.sum(axis=1, keepdims=True)
    chroma = np.divide(linear, total, out=np.zeros_like(linear), where=total > 0)
    xyz = (linear @ XYZ_FROM_LINEAR_RGB.T) * 100 / D65
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    fx, fy, fz = f.T
    lab = np.column_stack((116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)))
    red, green, blue = s.T
    high = s.max(axis=1)
    span = np.ptp(s, axis=1)
    safe_span = np.where(span > 0, span, 1)
    hue = np.select(
        [high == red, high == green],
        [(green - blue) / safe_span, 2 + (blue - red) / safe_span],
        default=4 + (red - green) / safe_span,
    )
    hue = np.where(span > 0, (hue / 6) % 1, 0)
    saturation = np.divide(span, high, out=np.zeros_like(high), where=high > 0)
    return dict(zip(RGB + LINEAR_CHROMA + REFERENCE_LAB + HSV_HS,
                    np.column_stack((np.rint(rgb), chroma, lab, hue, saturation)).T))
