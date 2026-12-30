"""生成两道图片题的图片：uv run python -m evaluation.v1.make_images

用 Windows 自带的微软雅黑，图片已经提交，一般不用重新生成。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FILES = Path(__file__).parent / "files"
INK, RED = (30, 30, 30), (200, 40, 40)
GOODS = [("笔记本", "12.50 × 3", False), ("无线鼠标", "89.00 × 1", False), ("台灯", "156.00 × 1", True), ("数据线", "19.90 × 2", False)]


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("msyh.ttc", size)


def number() -> Image.Image:
    image = Image.new("RGB", (480, 240), "white")
    ImageDraw.Draw(image).text((240, 120), "7391", fill=INK, font=font(120), anchor="mm")
    return image


def receipt() -> Image.Image:
    image = Image.new("RGB", (640, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.text((320, 55), "青禾文具店", fill=INK, font=font(38), anchor="mm")
    draw.text((50, 110), "商品", fill=INK, font=font(24))
    draw.text((590, 110), "单价 × 数量", fill=INK, font=font(24), anchor="ra")
    draw.line((50, 155, 590, 155), fill=INK, width=2)
    for row, (name, price, returned) in enumerate(GOODS):
        y = 175 + row * 65
        draw.text((50, y), name, fill=INK, font=font(30))
        draw.text((590, y), price, fill=INK, font=font(30), anchor="ra")
        if returned:
            draw.line((45, y + 22, 595, y + 22), fill=RED, width=4)
            draw.text((130, y + 25), "已退货", fill=RED, font=font(22))
    draw.line((50, 445, 590, 445), fill=INK, width=2)
    draw.text((50, 465), "满减优惠", fill=INK, font=font(30))
    draw.text((590, 465), "−20.00", fill=INK, font=font(30), anchor="ra")
    draw.text((320, 560), "谢谢惠顾", fill=INK, font=font(24), anchor="mm")
    return image


if __name__ == "__main__":
    number().save(FILES / "s05.png")
    receipt().save(FILES / "b15.png")
