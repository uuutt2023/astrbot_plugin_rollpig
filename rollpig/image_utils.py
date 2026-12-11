"""透明通道安全的图片处理工具。

资源目录里的小猪图多为透明背景 PNG，且透明区域的 RGB 残值不统一
（部分存黑、部分存白）。Pillow 的若干默认行为会丢掉原始 alpha 通道，
从而把透明背景渲染成实心黑色：

- ``Image.putalpha(mask)`` 直接覆盖 alpha 通道，透明区域被换成遮罩的
  不透明黑底；
- ``RGBA.convert("L")`` 忽略 alpha，只按 RGB 算亮度，透明区域会参与计算，
  导致「灰色剪影」退化成方块或整只猪消失。

这里把「载入 / 缩放 / 圆形裁剪 / 剪影」统一收敛到一组工具函数，
所有渲染器共用，保证透明通道的处理方式一致。
"""

from __future__ import annotations

from PIL import Image, ImageChops, ImageDraw, ImageOps

#: 头像底色：透明背景的小猪图合成到不透明底色上，避免露出黑色残值。
AVATAR_BACKDROP = (255, 255, 255)

#: 灰色剪影的主色，与图鉴未解锁格子（浅暖灰）形成层次。
SILHOUETTE_COLOR = (170, 162, 158)


def load_rgba(path) -> Image.Image:
    """载入图片并统一转成 RGBA。

    调色板图（模式 P）的 tRNS 透明信息在转换为 RGBA 后才进入 alpha 通道。
    """
    with Image.open(path) as source:
        return source.convert("RGBA")


def flatten_on_backdrop(image: Image.Image, backdrop=AVATAR_BACKDROP) -> Image.Image:
    """把 RGBA 图合成到不透明底色上，返回 RGB。

    透明区域不再保留原始 RGB 残值，后续任何合成都不会渗出黑色。
    """
    base = Image.new("RGBA", image.size, (*backdrop, 255))
    return Image.alpha_composite(base, image.convert("RGBA")).convert("RGB")


def fit_square(image: Image.Image, size: int) -> Image.Image:
    """等比缩放并居中裁剪为正方形，保持原有 alpha 通道。"""
    return ImageOps.fit(
        image.convert("RGBA"),
        (size, size),
        method=Image.Resampling.LANCZOS,
    )


def circle_avatar(
    image: Image.Image, size: int, backdrop=AVATAR_BACKDROP
) -> Image.Image:
    """生成圆形头像（RGBA）。

    先合成到不透明底色，再套椭圆遮罩：透明背景的小猪图会显示为
    「浅色圆底 + 小猪」，而不是「黑底 + 小猪」。
    """
    flat = flatten_on_backdrop(image, backdrop)
    square = ImageOps.fit(
        flat, (size, size), method=Image.Resampling.LANCZOS
    ).convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    square.putalpha(mask)
    return square


def silhouette(
    image: Image.Image,
    color=SILHOUETTE_COLOR,
    opacity: float = 0.6,
) -> Image.Image:
    """由原始 alpha 通道生成灰色剪影。

    形状完全由 alpha 决定（透明背景不会被算进剪影），亮度只用于保留小猪
    自身的明暗层次；全黑的小猪也能看出轮廓，不会整只消失。
    """
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    gray = rgba.convert("L")
    # 亮度映射到 0.45~1.0 的权重，再整体乘以不透明度。
    weight = gray.point(
        lambda value: int((0.45 + 0.55 * value / 255) * opacity * 255)
    )
    shape = ImageChops.multiply(alpha, weight)
    result = Image.new("RGBA", rgba.size, (*color, 255))
    result.putalpha(shape)
    return result
