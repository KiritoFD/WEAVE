"""Canonical 750-task comparisons at measured content brackets.

Interpolation is exploratory, uses the same 150 source clusters, and never
extrapolates or substitutes an independent test set.
"""
from __future__ import annotations
import math

METRICS = ("dino_c", "dino_s", "target_top1", "lpips")

def normalize_rows(rows):
    result = []
    for item in rows:
        row = dict(item)
        row["target_top1"] = row.get("target_top1", row.get("top1"))
        if any(not isinstance(row.get(k), (int,float)) or not math.isfinite(row[k]) for k in METRICS):
            raise ValueError("missing/nonfinite formal quality metric")
        result.append(row)
    return result

def mean(rows, key, *, cross=True):
    subset = [row for row in rows if row["is_cross"]] if cross else rows
    return sum(float(row[key]) for row in subset) / len(subset)

def interpolate(points, target, *, cross=True):
    ordered = sorted((mean(normalize_rows(rows), "dino_c", cross=cross), label, normalize_rows(rows))
                     for label,rows in points.items())
    for content,label,rows in ordered:
        if abs(content-target) < 1e-9: return rows, {"levels":[label],"weights":[1.]}
    for (ca,la,a),(cb,lb,b) in zip(ordered,ordered[1:]):
        if ca <= target <= cb and cb-ca > 1e-9:
            weight = (target-ca)/(cb-ca)
            bmap = {row["task_id"]:row for row in b}
            if set(bmap) != {row["task_id"] for row in a}: raise ValueError("strengths have mismatched task IDs")
            rows = []
            for row in a:
                other = bmap[row["task_id"]]
                if any(row[k] != other[k] for k in ("src_stem","is_cross")): raise ValueError("task source/labels changed")
                mixed = dict(row)
                mixed.update({key:(1-weight)*row[key]+weight*other[key] for key in METRICS})
                rows.append(mixed)
            return rows, {"levels":[la,lb],"weights":[1-weight,weight]}
    return None, None

def compare_points(base, candidate, core, *, n_boot=2000):
    from src.eval.metrics import _SourceBootstrap
    def paired_ci(a, b, *, cross_only, seed):
        # Interpolated rows carry fractional task success indicators. Use the
        # shared source bootstrap directly rather than re-enriching image
        # score vectors as if these were separately measured images.
        selected = [row for row in a if row["is_cross"]] if cross_only else a
        reference = {row["task_id"]: row for row in b}
        bootstrap = _SourceBootstrap([row["src_stem"] for row in selected], n_boot=n_boot, seed=seed)
        return {key: bootstrap.confidence_interval([row[key]-reference[row["task_id"]][key]
                  for row in selected]) for key in METRICS}
    targets = (.72,.61) if core == "P" else (.78,.72)
    out = {"scope":"exploratory matched-C; full test750; paired 150-source bootstrap",
           "targets":{},"score":-math.inf,"supported":False}
    scores=[]
    for target in targets:
        a,ab = interpolate(base,target)
        b,bb = interpolate(candidate,target)
        if a is None or b is None:
            out["targets"][str(target)]={"status":"OUTSIDE_MEASURED_BRACKET"}; continue
        amap={row["task_id"]:row for row in a}
        if set(amap)!={row["task_id"] for row in b}: raise ValueError("candidate/baseline IDs differ")
        for row in b:
            if any(row[k]!=amap[row["task_id"]][k] for k in ("src_stem","is_cross")):
                raise ValueError("candidate/baseline source or label mismatch")
        cross_ci=paired_ci(b,a,cross_only=True,seed=20261129)
        same_ci=paired_ci([r for r in b if not r["is_cross"]], [r for r in a if not r["is_cross"]],
                         cross_only=False,seed=20261130)
        # Negative LPIPS delta is an improvement. A positive lower CI bound is
        # evidence of regression; the original draft inverted that direction.
        regressed=(cross_ci["lpips"]["ci95"][0]>0 or same_ci["dino_c"]["ci95"][1]<0 or
                   same_ci["target_top1"]["ci95"][1]<0 or same_ci["lpips"]["ci95"][0]>0)
        gains=[key for key in ("dino_s","target_top1") if cross_ci[key]["ci95"][0]>0]
        score=cross_ci["dino_s"]["mean"]/.005+cross_ci["target_top1"]["mean"]/.03
        if regressed: score-=10
        scores.append(score)
        out["supported"] |= bool(gains and not regressed)
        out["targets"][str(target)]={"status":"COMPARED","base_bracket":ab,"candidate_bracket":bb,
            "cross600":cross_ci,"same150":same_ci,"supported_gains":gains,"guard_regressed":regressed,"score":score}
    if scores: out["score"]=sum(scores)/len(scores)
    return out
