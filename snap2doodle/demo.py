"""4단계 데모: 사진 → CLIP 제로샷 범주 인식 → 조건부 생성 모델 낙서 → 다이어리용 투명 PNG.

CLIP(openai/clip-vit-base-patch32)은 학습하지 않고 그대로 씁니다. 345개 범주 이름을
"a photo of a {범주}" 문장으로 만들어 텍스트 임베딩을 미리 계산해 두고, 사진 임베딩과의
코사인 유사도로 가장 가까운 범주를 고릅니다 (Radford et al., 2021; 수업 13장 DALL·E 2).
"""

from __future__ import annotations

import colorsys
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

CLIP_MODEL = "openai/clip-vit-base-patch32"
PROMPT = "a photo of a {}"

# 다이어리에 자주 쓸 만한 범주. CLIP이 엉뚱한 범주를 고를 때 후보를 좁히는 모드에 씁니다 (계획서 리스크 표).
DIARY_CATEGORIES = [
    "apple", "banana", "birthday cake", "bicycle", "book", "bread", "butterfly", "cake", "camera",
    "car", "cat", "cloud", "coffee cup", "cookie", "cup", "dog", "donut", "duck", "fish", "flower",
    "hamburger", "hat", "headphones", "house", "ice cream", "laptop", "leaf", "lightning", "moon",
    "mountain", "mug", "pizza", "rabbit", "rain", "rainbow", "sandwich", "sheep", "shoe", "smiley face",
    "snowflake", "star", "strawberry", "sun", "t-shirt", "teddy-bear", "tree", "umbrella", "watermelon",
    "wine glass", "airplane",
]


def _embedding(out) -> torch.Tensor:
    """get_text_features/get_image_features 결과를 임베딩 텐서로 꺼냅니다.

    transformers 4.x는 텐서를 바로 돌려주고, 5.x는 투영된 임베딩을 pooler_output에 담은
    출력 객체를 돌려줍니다. Colab에 깔린 버전과 상관없이 동작하게 둘 다 받습니다.
    """
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class ClipCategorizer:
    """사진을 Quick, Draw! 범주로 분류하는 CLIP 제로샷 분류기."""

    def __init__(self, categories: Sequence[str], device: str, model_name: str = CLIP_MODEL,
                 prompt: str = PROMPT):
        from transformers import CLIPModel, CLIPProcessor

        self.categories = list(categories)
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        texts = [prompt.format(c) for c in self.categories]
        with torch.no_grad():
            tok = self.processor(text=texts, return_tensors="pt", padding=True).to(device)
            t = _embedding(self.model.get_text_features(**tok))
        self.text_emb = F.normalize(t, dim=-1)
        self.logit_scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5,
                candidates: Sequence[str] | None = None) -> list[tuple[str, float]]:
        """[(범주, 확률), ...] 상위 top_k개. candidates를 주면 그 범주들 안에서만 고릅니다."""
        px = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        img = F.normalize(_embedding(self.model.get_image_features(**px)), dim=-1)
        logits = self.logit_scale * img @ self.text_emb.T
        if candidates is not None:
            mask = torch.full_like(logits, float("-inf"))
            idx = [self.categories.index(c) for c in candidates if c in self.categories]
            mask[:, idx] = 0
            logits = logits + mask
        probs = logits.softmax(-1)[0]
        p, i = probs.topk(min(top_k, len(self.categories)))
        return [(self.categories[j], float(q)) for q, j in zip(p.tolist(), i.tolist())]


def dominant_color(image: Image.Image, min_saturation: float = 0.25) -> tuple[int, int, int]:
    """사진의 대표색 하나. 채도가 있는 색 중 가장 많은 색을 고르고, 없으면 짙은 회색."""
    small = image.convert("RGB").resize((64, 64))
    pal = small.quantize(colors=8, method=Image.Quantize.MEDIANCUT)
    palette = pal.getpalette()[: 8 * 3]
    counts = sorted(pal.getcolors(), reverse=True)  # [(개수, 팔레트 번호)]
    for _, k in counts:
        r, g, b = palette[k * 3: k * 3 + 3]
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        if s >= min_saturation and 0.15 < l < 0.85:
            # 선이 잘 보이도록 밝기를 조금 낮춥니다.
            r2, g2, b2 = colorsys.hls_to_rgb(h, min(l, 0.45), max(s, 0.5))
            return int(r2 * 255), int(g2 * 255), int(b2 * 255)
    return (40, 40, 40)


def doodle_to_png(doodle: np.ndarray | torch.Tensor, size: int = 112, threshold: float = 0.5,
                  color: tuple[int, int, int] = (30, 30, 30), blur: float = 1.0) -> Image.Image:
    """28×28 낙서(획 1, 배경 0)를 다이어리용 투명 배경 RGBA 이미지로 만듭니다.

    키우기(쌍선형) → 살짝 흐리게 → 임계값으로 선을 또렷하게 → 선에만 색을 입히고 배경은 투명.
    """
    if isinstance(doodle, torch.Tensor):
        doodle = doodle.detach().cpu().numpy()
    a = np.asarray(doodle, dtype=np.float32).squeeze()
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.BILINEAR)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    alpha = (np.asarray(img, dtype=np.float32) / 255 >= threshold).astype(np.uint8) * 255
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def checkerboard_preview(png: Image.Image, cell: int = 8) -> Image.Image:
    """투명 PNG가 어떻게 보이는지 확인용으로 체크무늬 배경 위에 합성합니다."""
    w, h = png.size
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // cell) + (xx // cell)) % 2 == 0, 255, 225).astype(np.uint8)
    bg = Image.fromarray(np.stack([board] * 3, -1), mode="RGB").convert("RGBA")
    return Image.alpha_composite(bg, png)


# ---------------------------------------------------------------------------
# CLIP 정확도 평가용 사진: 위키미디어 공용(Wikimedia Commons)의 자유 라이선스 사진
# ---------------------------------------------------------------------------

# Quick, Draw! 범주 → 사진을 가져올 Commons 분류(앞에서부터 시도). 품질 검증된 사진 분류를 먼저 씁니다.
COMMONS_CATEGORIES = {
    "cat": ["Quality images of cats", "Cats"],
    "dog": ["Quality images of dogs", "Dogs"],
    "apple": ["Red apples", "Apples"],
    "coffee cup": ["Cups of coffee", "Coffee cups"],
    "umbrella": ["Open umbrellas", "Umbrellas"],
    "flower": ["Quality images of flowers", "Flowers"],
    "car": ["Quality images of automobiles", "Automobiles"],
    "house": ["Quality images of houses", "Houses"],
    "pizza": ["Pizza Margherita", "Pizza"],
    "bicycle": ["Quality images of bicycles", "Bicycles"],
}

# 재사용·재배포가 자유로운 라이선스만 받습니다 (출처 표기는 sources.csv에 남깁니다).
FREE_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd")

_COMMONS_API = "https://commons.wikimedia.org/w/api.php"
_USER_AGENT = "snap2doodle-course-project/0.1 (educational script)"


def _http_get(url: str, retries: int = 5, wait: float = 10.0) -> bytes:
    """요청이 너무 많다는 응답(429)이면 점점 길게 기다렸다가 다시 시도합니다."""
    import time
    import urllib.error
    import urllib.request

    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == retries - 1:
                raise
            time.sleep(wait * (i + 1))
    raise RuntimeError("unreachable")


def commons_candidates(commons_category: str, limit: int = 50, width: int = 640) -> list[dict]:
    """Commons 분류 하나에 들어 있는 자유 라이선스 JPEG 사진 목록 (제목, 축소판 주소, 라이선스, 원본 페이지)."""
    import json
    import urllib.parse

    params = {
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": "Category:" + commons_category, "gcmtype": "file", "gcmlimit": limit,
        "prop": "imageinfo", "iiprop": "url|extmetadata|mime", "iiurlwidth": width,
    }
    data = json.loads(_http_get(_COMMONS_API + "?" + urllib.parse.urlencode(params)))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("title", ""))
    out = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if info.get("mime") != "image/jpeg" or not lic.lower().startswith(FREE_LICENSES):
            continue
        out.append({"title": p["title"], "url": info.get("thumburl") or info["url"], "license": lic,
                    "page": info.get("descriptionurl", ""),
                    "artist": meta.get("Artist", {}).get("value", "")})
    return out


def fetch_commons_photos(root, per_class: int = 5, mapping: dict | None = None, pause: float = 1.0,
                         log=print) -> int:
    """root/<범주>/ 폴더마다 사진이 per_class장이 되도록 Commons에서 받아 채웁니다.

    이미 그만큼 있는 폴더는 건너뛰므로 여러 번 실행해도 됩니다. 받은 사진의 출처와 라이선스는
    root/sources.csv에 한 줄씩 남깁니다 (보고서 출처 표기용). 새로 받은 장수를 돌려줍니다.
    """
    import csv
    import html
    import re
    import time
    from pathlib import Path

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    mapping = mapping or COMMONS_CATEGORIES
    src_file = root / "sources.csv"
    new_file = not src_file.exists()
    added = 0
    with open(src_file, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["file", "category", "title", "license", "artist", "page"])
        for cat, commons_cats in mapping.items():
            d = root / cat
            d.mkdir(exist_ok=True)
            have = [f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
            n = len(have)
            for cc in commons_cats:
                if n >= per_class:
                    break
                try:
                    cands = commons_candidates(cc)
                except Exception as e:  # 분류 이름이 없거나 네트워크 문제
                    log(f"  {cat}: '{cc}' 목록을 못 받음 ({e})")
                    continue
                for c in cands:
                    if n >= per_class:
                        break
                    fname = f"{cat.replace(' ', '_')}_commons_{n + 1}.jpg"
                    try:
                        (d / fname).write_bytes(_http_get(c["url"]))
                    except Exception as e:
                        log(f"  {cat}: {c['title']} 받기 실패 ({e})")
                        continue
                    artist = re.sub(r"<[^>]+>", "", html.unescape(c["artist"])).strip()
                    w.writerow([f"{cat}/{fname}", cat, c["title"], c["license"], artist, c["page"]])
                    n += 1
                    added += 1
                    time.sleep(pause)
            log(f"{cat}: {n}장")
    return added
