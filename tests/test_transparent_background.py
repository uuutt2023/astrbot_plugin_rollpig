"""透明背景小猪图的回归测试。

背景：资源目录里的小猪图多为透明背景 PNG，且透明区域的 RGB 残值不统一
（部分存黑、部分存白）。渲染时若丢掉原始 alpha 通道，会出现两类问题：

1. 排行榜把头像裁成圆形时用 ``putalpha`` 覆盖 alpha 通道，透明背景被换成
   遮罩的不透明值 —— 透明区域 RGB 残值为黑，于是变成「黑底圆盘」；
2. 图鉴灰色剪影用 ``convert("L")`` 算亮度，转换忽略 alpha，透明区域参与
   计算 —— 剪影退化成方块，或整只猪（纯黑）直接消失。

这些测试针对**渲染结果**断言，修复前必然失败、修复后通过。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageOps

from rollpig.atlas_renderer import AtlasRenderer
from rollpig.rank_renderer import RankRenderer
from rollpig.ranking import RankBoard
from rollpig.repository import PigRepository
from rollpig.text import FontLibrary, TextMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent
RESOURCE_DIR = REPO_ROOT / "resource"
IMAGE_DIR = RESOURCE_DIR / "image"

logger = logging.getLogger("test")

# 透明面积超过一半、且透明区域 RGB 残值为黑 —— 最容易暴露问题的图。
DARK_BACKED_PIGS = ["clean-pig.png", "alien-pig.png", "big-lazy-pig.png"]

# 纯黑小猪：旧剪影算法会让它整只消失（亮度为 0 -> alpha 为 0）。
BLACK_PIG = "black-pig.png"


@pytest.fixture(scope="module")
def repository() -> PigRepository:
    return PigRepository(RESOURCE_DIR / "pig.json", IMAGE_DIR, logger=logger)


@pytest.fixture(scope="module")
def fonts() -> FontLibrary:
    return FontLibrary(RESOURCE_DIR / "font", logger=logger)


def _legacy_circle_avatar(image: Image.Image, size: int) -> Image.Image:
    """修复前的排行榜头像实现：putalpha 覆盖 alpha 通道。

    保留在测试里，用于证明新实现确实修掉了该缺陷。
    """
    fitted = ImageOps.fit(image.convert("RGBA"), (size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    fitted.putalpha(mask)
    return fitted


def _pure_black_count(image: Image.Image) -> int:
    """统计纯黑像素数量。"""
    return sum(
        1
        for y in range(image.height)
        for x in range(image.width)
        if sum(image.convert("RGB").getpixel((x, y))) < 30
    )


@pytest.mark.parametrize("name", DARK_BACKED_PIGS)
def test_legacy_impl_reproduces_black_disc(name: str) -> None:
    """确认测试样本确实能复现黑底（回归测试的前提）。"""
    with Image.open(IMAGE_DIR / name) as source:
        legacy = _legacy_circle_avatar(source.convert("RGBA"), 116)
    # 合成到白底后，原本透明的位置应变成纯黑
    canvas = Image.new("RGB", legacy.size, (255, 255, 255))
    canvas.paste(legacy, (0, 0), mask=legacy.getchannel("A"))
    assert _pure_black_count(canvas) > 200, "样本无法复现黑底，测试前提失效"


def _black_in_transparent_area(avatar: Image.Image, source_alpha: Image.Image) -> int:
    """统计「源图透明、合成后却发黑」的像素数。

    小猪身上本身可能有纯黑的五官（眼睛、描边），那属于正常画作；
    只有原本透明的位置变黑，才是透明通道被破坏的证据。
    """
    canvas = Image.new("RGB", avatar.size, (255, 255, 255))
    canvas.paste(avatar, (0, 0), mask=avatar.getchannel("A"))
    rendered = canvas.load()
    original = source_alpha.load()
    count = 0
    for y in range(avatar.height):
        for x in range(avatar.width):
            if original[x, y] == 0 and sum(rendered[x, y]) < 30:
                count += 1
    return count


@pytest.mark.parametrize("name", DARK_BACKED_PIGS)
def test_rank_circle_avatar_has_no_black_disc(name: str) -> None:
    """排行榜圆形头像：透明背景不得渲染成黑色圆盘。"""
    from rollpig.image_utils import circle_avatar

    with Image.open(IMAGE_DIR / name) as source:
        rgba = source.convert("RGBA")
        avatar = circle_avatar(rgba, 116)
        source_alpha = rgba.resize(avatar.size, Image.LANCZOS).getchannel("A")

    black = _black_in_transparent_area(avatar, source_alpha)
    assert black == 0, f"透明背景被渲染成黑色圆底（{black} 个黑像素）"


def test_rank_renderer_output_has_no_black_disc(repository, fonts) -> None:
    """排行榜成图：冠军头像区域不应出现黑色圆盘。"""
    renderer = RankRenderer(
        repository=repository,
        fonts=fonts,
        metrics=TextMetrics(),
        logger=logger,
    )

    class _Entry:
        def __init__(self, pig_id: str, nickname: str) -> None:
            self.user_id = "10001"
            self.nickname = nickname
            self.species = 1
            self.representative_pig_id = pig_id
            self.avatar_path = ""

    board = RankBoard(
        [_Entry("clean-pig", "甲"), _Entry("alien-pig", "乙")],
        "全体排行",
    )
    path = renderer.render(board)
    assert path is not None

    canvas = Image.open(path).convert("RGB")
    # 冠军头像：cx=360, size=148, cy=262 -> x 286..434, y 188..336
    region = canvas.crop((286, 188, 435, 337))
    assert _pure_black_count(region) < 100, "排行榜冠军头像出现黑色圆盘"


def test_silhouette_keeps_black_pig_visible(repository) -> None:
    """灰色剪影：纯黑小猪也要看出轮廓，不能整只消失。"""
    renderer = AtlasRenderer(
        repository=repository,
        fonts=FontLibrary(RESOURCE_DIR / "font", logger=logger),
        metrics=TextMetrics(),
        logger=logger,
    )
    pig_id = BLACK_PIG.removesuffix(".png")
    icon = renderer._icon(pig_id, silhouette=True)
    assert icon is not None, "剪影图标加载失败"

    # 剪影覆盖面积应接近小猪本身的实体面积；旧算法按亮度算 alpha，
    # 纯黑小猪的躯干会整片消失（覆盖率只有一半左右）。
    with Image.open(IMAGE_DIR / BLACK_PIG) as source:
        body = source.convert("RGBA").getchannel("A")
    # 图标会被缩略到 160px，实体面积需按同一尺寸统计
    body = body.resize(icon.size, Image.LANCZOS)
    body_pixels = sum(body.histogram()[1:])

    alpha = icon.getchannel("A")
    covered = sum(alpha.histogram()[1:])
    ratio = covered / body_pixels if body_pixels else 0.0
    assert ratio > 0.85, f"纯黑小猪的剪影覆盖不足（{ratio:.2f}），躯干已消失"


@pytest.mark.parametrize("name", DARK_BACKED_PIGS)
def test_silhouette_shape_does_not_fill_square(name: str) -> None:
    """灰色剪影：形状取自 alpha 通道，不应退化成整块方片。"""
    from rollpig.image_utils import silhouette

    with Image.open(IMAGE_DIR / name) as source:
        result = silhouette(source.convert("RGBA"))

    alpha = result.getchannel("A")
    total = alpha.width * alpha.height
    covered = sum(alpha.histogram()[1:])
    ratio = covered / total

    assert ratio < 0.9, "剪影覆盖了整张图，透明背景被算进了形状"
    assert ratio > 0.05, "剪影几乎不可见，形状判定失败"
