import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0
def calculate_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    if mask1.shape != mask2.shape:
        return 0.0
    mask1_bool = mask1.astype(bool)
    mask2_bool = mask2.astype(bool)
    if not mask1_bool.any() or not mask2_bool.any():
        return 0.0
    intersection = np.logical_and(mask1_bool, mask2_bool).sum()
    union = np.logical_or(mask1_bool, mask2_bool).sum()
    return intersection / union if union > 0 else 0
def calculate_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return ap
def calculate_box_metrics(predictions: List[List[Dict]], ground_truths: List[List[Dict]], class_names: List[str], iou_threshold: float = 0.5) -> Dict:
    class_results = defaultdict(lambda: {'predictions': [], 'ground_truths': []})
    for preds, gts in zip(predictions, ground_truths):
        for pred in preds:
            class_results[pred['class']]['predictions'].append(pred)
        for gt in gts:
            class_results[gt['class']]['ground_truths'].append(gt)
    per_class_metrics = {}
    all_aps = []
    for class_name in class_names:
        preds = class_results[class_name]['predictions']
        gts = class_results[class_name]['ground_truths']
        if not gts and not preds:
            per_class_metrics[class_name] = {'precision': 0.0, 'recall': 0.0, 'AP': 0.0, 'tp': 0, 'fp': 0, 'fn': 0}
            continue
        if not preds:
            per_class_metrics[class_name] = {'precision': 0.0, 'recall': 0.0, 'AP': 0.0, 'tp': 0, 'fp': 0, 'fn': len(gts)}
            continue
        preds = sorted(preds, key=lambda x: x.get('confidence', 1.0), reverse=True)
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        matched_gt = set()
        for i, pred in enumerate(preds):
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gts):
                if gt_idx in matched_gt:
                    continue
                iou = calculate_iou(np.array(pred['bbox']), np.array(gt['bbox']))
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_iou >= iou_threshold:
                tp[i] = 1
                matched_gt.add(best_gt_idx)
            else:
                fp[i] = 1
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
        recalls = tp_cumsum / (len(gts) + 1e-10)
        ap = calculate_ap(recalls, precisions)
        all_aps.append(ap)
        final_precision = precisions[-1] if len(precisions) > 0 else 0.0
        final_recall = recalls[-1] if len(recalls) > 0 else 0.0
        per_class_metrics[class_name] = {'precision': float(final_precision), 'recall': float(final_recall), 'AP': float(ap), 'tp': int(tp.sum()), 'fp': int(fp.sum()), 'fn': len(gts) - int(tp.sum())}
    total_tp = sum(m['tp'] for m in per_class_metrics.values())
    total_fp = sum(m['fp'] for m in per_class_metrics.values())
    total_fn = sum(m['fn'] for m in per_class_metrics.values())
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    mAP = np.mean(all_aps) if all_aps else 0.0
    return {'precision': float(overall_precision), 'recall': float(overall_recall), 'mAP50': float(mAP), 'per_class': per_class_metrics}
def calculate_mask_metrics(predictions: List[List[Dict]], ground_truths: List[List[Dict]], class_names: List[str], iou_threshold: float = 0.5) -> Dict:
    print(f"[Metrics] 开始计算Mask指标,类别数: {len(class_names)}")
    per_class_metrics = {}
    all_aps = []
    for class_idx, class_name in enumerate(class_names):
        print(f"[Metrics] 处理类别 {class_idx+1}/{len(class_names)}: {class_name}")
        all_preds = []
        all_gts = []
        for img_idx, (preds, gts) in enumerate(zip(predictions, ground_truths)):
            for pred in preds:
                if pred['class'] == class_name:
                    all_preds.append({'mask': pred['mask'].flatten() if hasattr(pred['mask'], 'flatten') else np.array(pred['mask']).flatten(), 'confidence': pred.get('confidence', 1.0), 'img_idx': img_idx})
            for gt in gts:
                if gt['class'] == class_name:
                    all_gts.append({'mask': gt['mask'].flatten() if hasattr(gt['mask'], 'flatten') else np.array(gt['mask']).flatten(), 'img_idx': img_idx})
        print(f"[Metrics]   预测数: {len(all_preds)}, 真值数: {len(all_gts)}")
        if not all_gts and not all_preds:
            per_class_metrics[class_name] = {'precision': 0.0, 'recall': 0.0, 'AP': 0.0, 'tp': 0, 'fp': 0, 'fn': 0}
            continue
        if not all_preds:
            per_class_metrics[class_name] = {'precision': 0.0, 'recall': 0.0, 'AP': 0.0, 'tp': 0, 'fp': 0, 'fn': len(all_gts)}
            continue
        all_preds = sorted(all_preds, key=lambda x: x['confidence'], reverse=True)
        tp = np.zeros(len(all_preds))
        fp = np.zeros(len(all_preds))
        matched_gt = set()
        for i, pred in enumerate(all_preds):
            if (i + 1) % 500 == 0:
                print(f"[Metrics]     处理 {i+1}/{len(all_preds)}")
            pred_img_idx = pred['img_idx']
            img_gts = [(j, gt) for j, gt in enumerate(all_gts) if gt['img_idx'] == pred_img_idx and j not in matched_gt]
            if not img_gts:
                fp[i] = 1
                continue
            best_iou = 0
            best_gt_idx = -1
            pred_mask = pred['mask'].astype(bool)
            for gt_idx, gt in img_gts:
                gt_mask = gt['mask'].astype(bool)
                intersection = np.logical_and(pred_mask, gt_mask).sum()
                union = np.logical_or(pred_mask, gt_mask).sum()
                iou = intersection / (union + 1e-7)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_iou >= iou_threshold:
                tp[i] = 1
                matched_gt.add(best_gt_idx)
            else:
                fp[i] = 1
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
        recalls = tp_cumsum / (len(all_gts) + 1e-10)
        ap = calculate_ap(recalls, precisions)
        all_aps.append(ap)
        final_precision = precisions[-1] if len(precisions) > 0 else 0.0
        final_recall = recalls[-1] if len(recalls) > 0 else 0.0
        per_class_metrics[class_name] = {'precision': float(final_precision), 'recall': float(final_recall), 'AP': float(ap), 'tp': int(tp.sum()), 'fp': int(fp.sum()), 'fn': len(all_gts) - int(tp.sum())}
        print(f"[Metrics]   {class_name}: P={final_precision:.3f}, R={final_recall:.3f}, AP={ap:.3f}")
    total_tp = sum(m['tp'] for m in per_class_metrics.values())
    total_fp = sum(m['fp'] for m in per_class_metrics.values())
    total_fn = sum(m['fn'] for m in per_class_metrics.values())
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    mAP = np.mean(all_aps) if all_aps else 0.0
    print(f"[Metrics] 完成! P={overall_precision:.3f}, R={overall_recall:.3f}, mAP50={mAP:.3f}")
    return {'precision': float(overall_precision), 'recall': float(overall_recall), 'mAP50': float(mAP), 'per_class': per_class_metrics}

