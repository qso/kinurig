"""Compare registered RGBA paint, including transparent edges, on its native pixel grid."""

from PIL import Image, ImageChops


def matte_errors(original, rebuilt):
    if original.size != rebuilt.size:
        raise ValueError("拆分复核的画布尺寸不一致")
    old_alpha, new_alpha = original.getchannel("A"), rebuilt.getchannel("A")
    alpha_error = ImageChops.difference(old_alpha, new_alpha)
    error = Image.new("L", original.size)
    for background in (0, 255):
        before = Image.new("RGB", original.size, (background,) * 3)
        after = before.copy()
        before.paste(original, mask=old_alpha)
        after.paste(rebuilt, mask=new_alpha)
        for channel in ImageChops.difference(before, after).split():
            error = ImageChops.lighter(error, channel)
    return error, alpha_error


def compare_paint(original, rebuilt, focus=None):
    error, alpha_error = matte_errors(original, rebuilt)
    if focus is None:
        focus = ImageChops.lighter(original.getchannel("A"), rebuilt.getchannel("A"))
    # Include any accidental changes outside the cut as well as all lifted pixels.
    mask = ImageChops.lighter(focus, ImageChops.lighter(error, alpha_error)).point(
        lambda x: 255 if x else 0
    )
    counts = error.histogram(mask)
    n = sum(counts)
    return {
        "pixels": n,
        "max_rgb_error": error.getextrema()[1],
        "max_alpha_error": alpha_error.getextrema()[1],
        "mean_rgb_error": sum(i * count for i, count in enumerate(counts)) / n if n else 0.0,
        "pixels_over_2": sum(counts[3:]),
        "pixels_over_20": sum(counts[21:]),
    }
