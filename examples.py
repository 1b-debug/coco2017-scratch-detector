"""Select and render small-object cases from two sets of COCO predictions."""

from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont, ImageOps


DISPLAY_SCORE = 0.25
MATCH_IOU = 0.50
PER_GROUP = 3


def box_iou(a, b):
    """Intersection over union of two top-left x/y/width/height boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    return intersection / (aw * ah + bw * bh - intersection)


def draw_target(draw, corners):
    left, top, right, bottom = map(round, corners)
    color = "#58d9ff"
    for x in range(left, right + 1, 8):
        for y in (top, bottom):
            draw.line((x, y, min(x + 3, right), y), fill=color, width=2)
    for y in range(top, bottom + 1, 8):
        for x in (left, right):
            draw.line((x, y, x, min(y + 3, bottom)), fill=color, width=2)


def draw_comparison(image, target, candidates, sizes, category, destination):
    original_width, original_height = image.size
    image.thumbnail((620, 480))
    width, height = image.size
    canvas = Image.new("RGB", (width * 2 + 24, height + 82), "#18242d")
    layout = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    caption_font = ImageFont.load_default(size=14)
    layout.text((8, 7), f"{category} | COCO image {target['image_id']}", fill="white", font=font)

    for column, size in enumerate(sizes):
        panel = image.copy()
        draw = ImageDraw.Draw(panel)
        ranked = sorted(candidates[column], key=lambda item: (
            box_iou(target["bbox"], item["bbox"]) >= MATCH_IOU, item["score"],
        ), reverse=True)
        for item in ranked[:8]:
            x, y, w, h = item["bbox"]
            draw.rectangle(
                (x * width / original_width, y * height / original_height,
                 (x + w) * width / original_width, (y + h) * height / original_height),
                outline="#ffbb66", width=2,
            )
        x, y, w, h = target["bbox"]
        draw_target(draw,
            (x * width / original_width, y * height / original_height,
             (x + w) * width / original_width, (y + h) * height / original_height),
        )
        offset = 8 + column * (width + 8)
        canvas.paste(panel, (offset, 52))
        hit = ranked and box_iou(target["bbox"], ranked[0]["bbox"]) >= MATCH_IOU
        status = "matched" if hit else "missed"
        label = f'{size} x {size}' if isinstance(size, int) else size
        layout.text((offset, 30), f"{label}   {status}", fill="white", font=font)

    layout.text((8, height + 58), "Blue dashed: ground truth | Orange: predicted box",
                fill="white", font=caption_font)
    canvas.save(destination, quality=90)


def export_examples(coco, image_ids, image_dir, predictions, sizes, output,
                    category_ids=None, include_matches=False, small_only=True):
    output.mkdir(parents=True, exist_ok=True)
    by_image_category = {size: defaultdict(list) for size in sizes}
    for size, records in predictions.items():
        for item in records:
            if item["score"] >= DISPLAY_SCORE:
                by_image_category[size][item["image_id"], item["category_id"]].append(item)

    groups = {(False, True): "recovered", (True, False): "lost", (False, False): "missed"}
    if include_matches:
        groups[True, True] = "matched"
    saved = {group: [] for group in groups.values()}
    for image_id in image_ids:
        for target in sorted(coco.imgToAnns[image_id], key=lambda ann: ann["id"]):
            if target["iscrowd"] or target["area"] <= 0 or min(target["bbox"][2:]) <= 0:
                continue
            if small_only and target["area"] >= 32**2:
                continue
            if category_ids is not None and target["category_id"] not in category_ids:
                continue
            key = image_id, target["category_id"]
            candidates = [by_image_category[size].get(key, []) for size in sizes]
            matches = tuple(any(box_iou(target["bbox"], item["bbox"]) >= MATCH_IOU for item in items)
                            for items in candidates)
            group = groups.get(matches)
            if group is None or len(saved[group]) >= PER_GROUP:
                continue
            category = coco.cats[target["category_id"]]["name"]
            metadata = coco.imgs[image_id]
            filename = f"{group}_{len(saved[group]) + 1:02}.jpg"
            with Image.open(image_dir / metadata["file_name"]) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                if image.size != (metadata["width"], metadata["height"]):
                    image = original.convert("RGB")
                draw_comparison(image, target, candidates, sizes, category, output / filename)
            saved[group].append({
                "file": filename, "image_id": image_id, "annotation_id": target["id"],
                "category": category, "image_source": metadata.get("flickr_url"),
                "image_license_id": metadata["license"],
            })
            break
        if all(len(items) >= PER_GROUP for items in saved.values()):
            break
    return saved
