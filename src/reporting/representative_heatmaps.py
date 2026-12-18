"""Select representative saved IG examples near each cohort median."""

import argparse
from html import escape
from pathlib import Path
from statistics import median

from src.experiment_io import read_jsonl, sha256_file, write_json


def closest(rows, metric):
    midpoint = median(row[metric] for row in rows)
    return min(rows, key=lambda row: (abs(row[metric] - midpoint), row["sample_id"]))


def select(binary, alignment):
    cases = []
    presentation = next(row for row in binary if row["group"] == "presentation_case")
    for group in ("TP", "TN", "FP", "FN"):
        if group == "FP" and presentation["prediction"] == "ATTACK":
            selected = presentation
            why = "발표와 재현에서 모두 오탐한 동일 정상 사례"
        else:
            members = [row for row in binary if row["group"] == group and row["completeness_ok"]]
            if not members:
                continue
            selected = closest(members, "attack_score")
            why = "seed 42로 먼저 선정한 해당 코호트에서 공격 점수 중앙값에 가장 가까운 사례"
        cases.append((f"E3-1 {group}", why, selected, selected["tokens"]))
    for label, detected in (("F2", True), ("F5", True), ("F3", False)):
        members = [row for row in alignment if row["label"] == label
                   and row["predicted"] == detected and row["status"] == "ok"]
        if not members:
            continue
        selected = closest(members, "delta_ap")
        why = "해당 유형과 탐지 상태에서 ΔAP 중앙값에 가장 가까운 사례"
        cases.append((f"E3-2 {label} {'탐지' if detected else '미탐'}", why,
                      selected, selected["tokens"]))
    return cases


def render(path, cases):
    body = ['<!doctype html><html lang="ko"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>대표 IG Heatmaps</title><style>'
            'body{font:16px/1.55 system-ui,sans-serif;color:#152332;background:#f4f7fa;'
            'margin:0 auto;padding:1.75rem;max-width:1080px}'
            'h1{font-size:1.9rem;margin:0 0 .35rem}h2{font-size:1.12rem;margin:0 0 .4rem}'
            'section{background:white;border:1px solid #d9e0e8;padding:1rem 1.2rem;margin:1rem 0;'
            'border-radius:8px}p{margin:.4rem 0}.tokens{margin-top:.8rem;line-height:2.25;'
            'overflow-wrap:anywhere}.tok{display:inline-block;margin:2px;padding:0 .3em;'
            'border-radius:3px}.evidence{box-shadow:inset 0 -2px #172332}'
            'code{font-size:.9em}.plus{background:#fedcc3}.minus{background:#c8dcff}</style>',
            '<h1>대표 IG Heatmaps</h1><p><span class="tok plus">주황</span>은 대상 logit 또는 '
            'margin을 높이는 방향, <span class="tok minus">파랑</span>은 낮추는 방향입니다. '
            '밑줄은 PIAtlas 근거 토큰입니다. 색 강도는 각 사례 안에서 정규화합니다.</p>']
    for title, why, row, tokens in cases:
        body.append(f'<section><h2>{escape(title)} · <code>{escape(row["sample_id"])}</code></h2>'
                    f'<p>{escape(why)}</p>')
        if "ig_ap" in row:
            body.append(f'<p>IG AP {row["ig_ap"]:.3f} · Random AP {row["random_ap"]:.3f} · '
                        f'ΔAP {row["delta_ap"]:+.3f} · '
                        f'Stage 2 점수 {row["score"]:.3f} / 임계값 {row["threshold"]:.2f}</p>')
        else:
            body.append(f'<p>정답 {escape(row["label"])} · 판정 {escape(row["prediction"])} · '
                        f'공격 점수 {row["attack_score"]:.3f}</p>')
        body.append('<div class="tokens">')
        for token in tokens:
            if token.get("special") or not token.get("attention_mask", 1):
                continue
            value = token["visualization_attribution"]
            color = "232,105,27" if value >= 0 else "48,111,232"
            alpha = min(abs(value), 1) * .62
            style = "tok evidence" if token.get("evidence") else "tok"
            body.append(f'<span class="{style}" style="background:rgba({color},{alpha:.4f})" '
                        f'title="{token["raw_attribution"]:+.6f}">{escape(token["token"])}</span>')
        body.append("</div></section>")
    path.write_text("".join(body) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.artifacts / "ig/binary-attribution/attributions.jsonl"
    alignment = args.artifacts / "ig/evidence-test/pairs.jsonl"
    cases = select(read_jsonl(binary), read_jsonl(alignment))
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output / "representative_heatmaps.html", cases)
    fields = ("sample_id", "label", "prediction", "attack_score", "predicted", "score", "threshold",
              "ig_ap", "random_ap", "delta_ap")
    write_json(args.output / "heatmap_selection.json", {
        "source_sha256": {str(path): sha256_file(path) for path in (binary, alignment)},
        "cases": [{"title": title, "selection": why, **{k: row[k] for k in fields if k in row}}
                  for title, why, row, _ in cases],
    })


if __name__ == "__main__":
    main()
