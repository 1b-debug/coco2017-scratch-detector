"""Reconstruct the paired seed contrasts from the 4,500-image receipts."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results/paired"


def render(scores: dict) -> str:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 245" role="img">',
        "<title>Small-object AP change with an extra stride-4 head</title>",
        '<rect width="760" height="245" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="17" fill="#16374b">',
        '<text x="30" y="34" font-size="21" font-weight="bold">Small-object AP · stride 4 added to TinyDet</text>',
        '<text x="30" y="61">12,000 training images / 4,500 evaluation images / change in AP points</text>',
        '<path d="M470 78V214" stroke="#8098a4"/>',
    ]
    for i, seed in enumerate((17, 29, 43)):
        base, extra = [scores[f"{name}-12000-s{seed}"] for name in ("tiny", "small")]
        if base["ids"] != extra["ids"] or extra["images"] != 4500:
            raise ValueError("unpaired evaluation")
        delta = 100 * (extra["scores"]["AP_small"] - base["scores"]["AP_small"])
        end = 470 + delta * 700
        y = 98 + 46 * i
        color = "#ac4c26" if delta < 0 else "#00746c"
        svg.extend(
            [
                f'<text x="30" y="{y + 6}">Seed {seed}</text>',
                f'<rect x="{min(end, 470):.2f}" y="{y - 10}" width="{abs(end - 470):.2f}" height="20" fill="{color}"/>',
                f'<text x="720" y="{y + 6}" text-anchor="end">{delta:+.3f}</text>',
            ]
        )
    return "\n".join(
        [*svg, '<text x="470" y="234" text-anchor="middle">0</text>', "</g></svg>", ""]
    )


if __name__ == "__main__":
    receipts = json.loads((OUT / "receipts.json").read_bytes())
    (OUT / "small.svg").write_bytes(render(receipts["evaluation"]["receipts"]).encode())
