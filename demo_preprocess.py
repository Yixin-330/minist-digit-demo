"""Upload preprocessing, preserving the image's original foreground polarity."""
import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 16_000_000


class ImageInputError(ValueError):
    pass


def preprocess_upload(image):
    if image.width * image.height > MAX_PIXELS:
        raise ImageInputError('图片尺寸过大，请缩小到 1600 万像素以内。')
    if min(image.size) < 3:
        raise ImageInputError('图片尺寸过小，请上传清晰的单个数字。')
    image = ImageOps.exif_transpose(image)
    size = image.size
    rgba = image.convert('RGBA')
    alpha = np.asarray(rgba.getchannel('A'))
    transparency = bool((alpha < 255).any())
    if transparency:
        visible = np.asarray(rgba.convert('L'))[alpha > 32]
        if not visible.size:
            raise ImageInputError('图片完全透明，请上传包含数字的图片。')
        # Choose a contrasting canvas for transparent foregrounds.
        bg = 0 if np.median(visible) > 127 else 255
        backdrop = Image.new('RGBA', rgba.size, (bg, bg, bg, 255))
        backdrop.alpha_composite(rgba)
        gray = backdrop.convert('L')
    else:
        gray = rgba.convert('L')
    if gray.size != (28, 28):
        gray.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]])
    bg = float(np.median(border))
    contrast = np.abs(pixels - bg)
    threshold = max(20., float(contrast.max()) * .15)
    mask = contrast > threshold
    if np.ptp(pixels) < 20 or mask.sum() < 5:
        raise ImageInputError('未检测到清晰笔画，请上传背景简洁、对比清晰的单个数字。')
    if gray.size == (28, 28):
        result = gray.copy()
        mode = 'standard_28'
        steps = '标准 28×28 输入：保留灰度像素和底色，直接标准化。'
        if transparency:
            steps = '透明背景合成后为 28×28：保留合成后的底色，直接标准化。'
    else:
        ys, xs = np.where(mask)
        crop = gray.crop((int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1))
        scale = 20 / max(crop.size)
        crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))), Image.Resampling.LANCZOS)
        fill = int(round(bg))
        result = Image.new('L', (28, 28), fill)
        result.paste(crop, ((28-crop.width)//2, (28-crop.height)//2))
        weights = np.abs(np.asarray(result, dtype=np.float32) - fill)
        yy, xx = np.mgrid[:28, :28]
        mass = float(weights.sum())
        if mass <= 0:
            raise ImageInputError('缩放后未检测到数字，请换一张更清晰的图片。')
        dx = int(round(13.5 - float((weights*xx).sum())/mass))
        dy = int(round(13.5 - float((weights*yy).sum())/mass))
        shifted = Image.new('L', (28, 28), fill)
        shifted.paste(result, (dx, dy))
        result = shifted
        mode = 'fit_digit'
        steps = '灰度化 → 笔画区域裁剪 → 等比缩放至 20×20 范围 → 28×28 居中；保留原底色。'
    return result, dict(mode=mode, description=steps, source_width=size[0], source_height=size[1],
                        background='浅色' if bg > 127 else '深色', transparency_composited=transparency)
