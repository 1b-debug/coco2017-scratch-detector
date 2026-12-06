"""Render paired detection cases with original COCO box geometry."""

from html import escape


CASE_TITLES = {'recovered': '未匹配 → 匹配', 'regressed': '匹配 → 未匹配',
               'missed_by_both': '两套模型仍然漏检'}
POLICIES = (('uniform', 'A · 均匀采样'), ('small', 'B · 小目标重采样'))


def text(x, y, value, size=15, color='#223543', strong=False):
    weight = 700 if strong else 400
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}">{escape(str(value))}</text>')


def prediction(model):
    if model['match']:
        return model['match'], '#18755e'
    if model['same_class'] and model['same_class']['iou'] >= .15:
        return model['same_class'], '#b75e16'
    if model['other_class'] and model['other_class']['iou'] >= .30:
        return model['other_class'], '#b75e16'
    return None, '#b75e16'


def viewport(case, width, height):
    boxes = [case['ground_truth_bbox']]
    boxes += [candidate['bbox'] for model in case['models'].values()
              if (candidate := prediction(model)[0]) is not None]
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    extent_x = max(box[0] + box[2] for box in boxes) - left
    extent_y = max(box[1] + box[3] for box in boxes) - top
    scale = .72 * min(width / extent_x, height / extent_y)
    return left - (width / scale - extent_x) / 2, top - (height / scale - extent_y) / 2, scale


def box(rectangle, origin, x, y, color, dashed=False):
    left, top, scale = origin
    bx, by, width, height = rectangle
    pattern = ' stroke-dasharray="6 4"' if dashed else ''
    return (f'<rect x="{x + (bx-left)*scale:.2f}" y="{y + (by-top)*scale:.2f}" '
            f'width="{width*scale:.2f}" height="{height*scale:.2f}" '
            f'fill="none" stroke="{color}" stroke-width="2.5"{pattern}/>')


def render_cases(report, path):
    protocol = report['protocol']
    seed = str(protocol['seed'])
    paired = report['paired_deltas'][seed]['evaluation']
    cases = report['cases']['examples']
    split = report['cases'].get('split_label', 'COCO 固定评估集')
    if not cases:
        raise ValueError('The diagnostic report contains no documented cases')
    width, panel_width, panel_height = 1080, 332, 122
    height = 153 + 202 * len(cases)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'font-family="system-ui, Microsoft YaHei, sans-serif"><title>COCO 小目标采样对照</title>'
        '<desc>配对显示真值和两种采样的预测框。只绘制 COCO 框坐标。</desc>',
        f'<rect width="{width}" height="{height}" fill="#f0f5f7"/>',
        text(24, 38, '一张图的两种采样结果', 28, strong=True),
        text(24, 65, f'{split} · 种子 {seed} · 仅绘制标注和模型几何'),
        text(24, 92, f'该种子 B−A · 小目标 AP {100*paired["AP_small"]:+.2f} 点 · '
                      f'整体 AP {100*paired["AP"]:+.2f} 点', 17, color='#18755e', strong=True),
    ]
    for row, (kind, case) in enumerate(cases.items()):
        start = 112 + row * 202
        parts.append(text(24, start + 17, f'{CASE_TITLES[kind]} · 图像 {case["image_id"]} · '
                                        f'真值 {case["category"]} · 面积 {case["area"]:.0f} px²', 16, strong=True))
        crop = viewport(case, panel_width, panel_height)
        panels = [('真值', None), *((name, case['models'][key]) for key, name in POLICIES)]
        for column, (title, model) in enumerate(panels):
            x, y = 24 + column * 349, start + 49
            parts.append(text(x, y - 9, title, 14, strong=True))
            parts.append(f'<rect x="{x}" y="{y}" width="{panel_width}" height="{panel_height}" rx="4" '
                         'fill="white" stroke="#c7d6df"/>')
            parts.append(box(case['ground_truth_bbox'], crop, x, y, '#637986', dashed=model is not None))
            if model is None:
                details = 'COCO 原始标注框'
            else:
                candidate, ink = prediction(model)
                if candidate:
                    parts.append(box(candidate['bbox'], crop, x, y, ink))
                    label = '匹配' if model['match'] else '未匹配候选'
                    category = candidate.get('category', case['category'])
                    details = f'{label} · {category} · 分数 {candidate["score"]:.3f} · IoU {candidate["iou"]:.3f}'
                else:
                    details = '没有足够重叠的保留候选'
            parts.append(text(x, y + panel_height + 17, details, 12.5))
    parts.extend((text(24, height - 13, '灰色虚线为真值 · 绿色为匹配 · 橙色为未匹配候选 · 图像经过坐标裁剪', 12),
                  '</svg>'))
    path.write_text('\n'.join(parts) + '\n', encoding='utf-8', newline='\n')
