from __future__ import annotations
import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import cv2

Line = Tuple[int, int, int, int]  # (x_bottom, y_bottom, x_top, y_top)


def ensure_dir(p: str) -> None:
    if p:
        os.makedirs(p, exist_ok=True)


def imwrite_debug(path: str, img: np.ndarray) -> None:
    ok = cv2.imwrite(path, img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def normalize_angle_deg(angle: float) -> float:
    # 将角度规范到 [-90, 90]
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return angle


def region_of_interest(img: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    mask = np.zeros_like(img)
    if img.ndim == 2:
        cv2.fillPoly(mask, vertices, 255)
    else:
        cv2.fillPoly(mask, vertices, (255,) * img.shape[2])
    return cv2.bitwise_and(img, mask)


def lane_color_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # white: low saturation, high value
    lower_white = np.array([0, 0, 200], dtype=np.uint8)
    upper_white = np.array([180, 30, 255], dtype=np.uint8)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    # yellow: hue ~ 15-35
    lower_yellow = np.array([15, 80, 80], dtype=np.uint8)
    upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    return cv2.bitwise_or(mask_white, mask_yellow)


def compute_x_at_y(x1: float, y1: float, x2: float, y2: float, y_ref: float) -> Optional[float]:
    if y2 == y1:
        return None
    return x1 + (y_ref - y1) * (x2 - x1) / (y2 - y1)


@dataclass
class Cluster:
    x_mean: float
    angle_mean: float
    w_sum: float
    total_length: float
    xs: List[float]
    ys: List[float]
    ws: List[float]

    def add_segment(self, x1: float, y1: float, x2: float, y2: float,
                    x_ref: float, angle_deg: float, length: float) -> None:
        w0 = self.w_sum
        w1 = w0 + length
        self.x_mean = (self.x_mean * w0 + x_ref * length) / w1
        self.angle_mean = (self.angle_mean * w0 + angle_deg * length) / w1
        self.w_sum = w1
        self.total_length += length
        # 存储端点用于加权拟合
        self.xs.extend([x1, x2])
        self.ys.extend([y1, y2])
        self.ws.extend([length, length])


def cluster_segments(
    segments: List[Tuple[float, float, float, float, float, float, float]],
    x_thresh: float,
    angle_thresh: float,
) -> List[Cluster]:
    """
    segments: (x1, y1, x2, y2, x_ref, angle_deg, length)
    """
    clusters: List[Cluster] = []
    segments_sorted = sorted(segments, key=lambda s: s[4])  # sort by x_ref

    for x1, y1, x2, y2, x_ref, ang, length in segments_sorted:
        best_idx: Optional[int] = None
        best_score: Optional[float] = None

        for i, c in enumerate(clusters):
            dx = abs(x_ref - c.x_mean)
            da = abs(ang - c.angle_mean)
            if dx < x_thresh and da < angle_thresh:
                score = dx / max(x_thresh, 1e-6) + da / max(angle_thresh, 1e-6)
                if best_score is None or score < best_score:
                    best_score = score
                    best_idx = i

        if best_idx is None:
            clusters.append(
                Cluster(
                    x_mean=x_ref,
                    angle_mean=ang,
                    w_sum=length,
                    total_length=length,
                    xs=[x1, x2],
                    ys=[y1, y2],
                    ws=[length, length],
                )
            )
        else:
            clusters[best_idx].add_segment(x1, y1, x2, y2, x_ref, ang, length)

    # merge very-close neighbor clusters
    clusters.sort(key=lambda c: c.x_mean)
    merged: List[Cluster] = []
    for c in clusters:
        if not merged:
            merged.append(c)
            continue
        last = merged[-1]
        if abs(c.x_mean - last.x_mean) < x_thresh * 0.6 and abs(c.angle_mean - last.angle_mean) < angle_thresh * 0.6:
            w0 = last.w_sum
            w1 = w0 + c.w_sum
            last.x_mean = (last.x_mean * w0 + c.x_mean * c.w_sum) / w1
            last.angle_mean = (last.angle_mean * w0 + c.angle_mean * c.w_sum) / w1
            last.w_sum = w1
            last.total_length += c.total_length
            last.xs.extend(c.xs)
            last.ys.extend(c.ys)
            last.ws.extend(c.ws)
        else:
            merged.append(c)

    return merged


def fit_cluster_to_line(cluster: Cluster, y_top: int, y_bottom: int, img_w: int) -> Optional[Line]:
    """Fit x = m*y + c and return endpoints."""
    ys = np.asarray(cluster.ys, dtype=np.float32)
    xs = np.asarray(cluster.xs, dtype=np.float32)
    ws = np.asarray(cluster.ws, dtype=np.float32)

    if xs.size < 2:
        return None

    try:
        m, c = np.polyfit(ys, xs, 1, w=ws)
    except Exception:
        return None

    x_bottom = int(m * y_bottom + c)
    x_top = int(m * y_top + c)

    x_bottom = int(np.clip(x_bottom, 0, img_w - 1))
    x_top = int(np.clip(x_top, 0, img_w - 1))
    return (x_bottom, y_bottom, x_top, y_top)


def draw_lines_on_image(img_bgr: np.ndarray, lines: List[Line], thickness: int = 6) -> np.ndarray:
    """Overlay fitted lines on original image."""
    out = img_bgr.copy()
    for (x_b, y_b, x_t, y_t) in lines:
        cv2.line(out, (x_b, y_b), (x_t, y_t), (0, 0, 255), thickness)
    return out


def draw_segments(img_bgr: np.ndarray, segments: List[Tuple[float, float, float, float, float, float, float]],
                  color=(0, 255, 0), thickness: int = 2, max_draw: int = 500) -> np.ndarray:
    out = img_bgr.copy()
    n = min(len(segments), max_draw)
    for i in range(n):
        x1, y1, x2, y2, _, _, _ = segments[i]
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out


def draw_roi_polygon(img_bgr: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    out = img_bgr.copy()
    pts = vertices.reshape(-1, 2)
    cv2.polylines(out, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
    return out


def detect_lane_lines_hough(
    img_bgr: np.ndarray,
    use_color_mask: bool = True,
    roi_top_ratio: float = 0.60,
    roi_top_margin: float = 0.15,
    roi_bottom_margin: float = 0.05,
    canny_low: int = 50,
    canny_high: int = 150,
    hough_threshold: int = 60,
    min_line_length: Optional[int] = None,
    max_line_gap: Optional[int] = None,
    min_abs_angle_deg: float = 20.0,
    x_cluster_thresh_ratio: float = 0.05,
    angle_cluster_thresh_deg: float = 10.0,
    min_cluster_total_len_ratio: float = 0.15,
    # debug
    debug: bool = False,
    debug_dir: str = "",
    debug_max_segs: int = 500,
) -> Tuple[List[Line], dict]:
    """
    返回: (fitted_lines, debug_info)
    debug_info里放一些中间变量(不大)便于你后续打印/保存。
    """
    h, w = img_bgr.shape[:2]
    ensure_dir(debug_dir)

    if min_line_length is None:
        min_line_length = int(min(h, w) * 0.05)
    if max_line_gap is None:
        max_line_gap = int(min(h, w) * 0.10)

    debug_info = {}

    # 1) preprocess: gray -> blur -> canny
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, canny_low, canny_high)

    if debug and debug_dir:
        imwrite_debug(os.path.join(debug_dir, "01_gray.png"), gray)
        imwrite_debug(os.path.join(debug_dir, "02_blur.png"), blur)
        imwrite_debug(os.path.join(debug_dir, "03_edges.png"), edges)

    # 2) optional color mask
    mask = None
    edges_masked = edges
    if use_color_mask:
        mask = lane_color_mask_bgr(img_bgr)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=1)
        edges_masked = cv2.bitwise_and(edges, mask)

        if debug and debug_dir:
            imwrite_debug(os.path.join(debug_dir, "04_lane_mask.png"), mask)
            imwrite_debug(os.path.join(debug_dir, "05_edges_masked.png"), edges_masked)

    # 3) ROI
    y_top = int(h * roi_top_ratio)
    vertices = np.array([[
        (int(w * roi_bottom_margin), h - 1),
        (int(w * roi_top_margin), y_top),
        (int(w * (1 - roi_top_margin)), y_top),
        (int(w * (1 - roi_bottom_margin)), h - 1),
    ]], dtype=np.int32)

    edges_roi = region_of_interest(edges_masked, vertices)

    if debug and debug_dir:
        imwrite_debug(os.path.join(debug_dir, "06_edges_roi.png"), edges_roi)
        imwrite_debug(os.path.join(debug_dir, "06b_roi_on_image.png"), draw_roi_polygon(img_bgr, vertices))

    # 4) HoughLinesP
    lines_p = cv2.HoughLinesP(
        edges_roi,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if lines_p is None:
        debug_info["reason"] = "no_hough_lines"
        return [], debug_info

    # 5) build segments + filter
    y_ref = float(h - 1)
    segments: List[Tuple[float, float, float, float, float, float, float]] = []
    raw_count = int(lines_p.shape[0])

    for (x1, y1, x2, y2) in lines_p[:, 0, :]:
        x1f, y1f, x2f, y2f = float(x1), float(y1), float(x2), float(y2)

        # 长度过滤：太短的线段噪声多
        length = float(np.hypot(x2f - x1f, y2f - y1f))
        if length < max(5.0, 0.25 * min_line_length):
            continue

        angle = float(np.degrees(np.arctan2(y2f - y1f, x2f - x1f)))
        angle = normalize_angle_deg(angle)
        if abs(angle) < min_abs_angle_deg:
            continue

        x_ref = compute_x_at_y(x1f, y1f, x2f, y2f, y_ref)
        if x_ref is None or (not np.isfinite(x_ref)):
            continue

        segments.append((x1f, y1f, x2f, y2f, float(x_ref), angle, length))

    if debug:
        debug_info["hough_raw_count"] = raw_count
        debug_info["segments_after_filter"] = len(segments)

    if not segments:
        debug_info["reason"] = "no_segments_after_filter"
        return [], debug_info

    if debug and debug_dir:
        # Hough原始线段(过滤后)
        imwrite_debug(
            os.path.join(debug_dir, "07_segments_filtered.png"),
            draw_segments(img_bgr, segments, color=(0, 255, 0), thickness=2, max_draw=debug_max_segs),
        )

    # 6) cluster => multiple lane lines
    x_thresh = max(20.0, w * x_cluster_thresh_ratio)
    clusters = cluster_segments(segments, x_thresh=x_thresh, angle_thresh=angle_cluster_thresh_deg)

    if debug:
        debug_info["cluster_count"] = len(clusters)

    # 7) fit each cluster
    y_bottom = h - 1
    min_total_len = h * min_cluster_total_len_ratio

    fitted: List[Line] = []
    kept_clusters = 0
    for c in clusters:
        if c.total_length < min_total_len:
            continue
        line = fit_cluster_to_line(c, y_top=y_top, y_bottom=y_bottom, img_w=w)
        if line is not None:
            fitted.append(line)
            kept_clusters += 1

    fitted.sort(key=lambda ln: ln[0])  # left -> right

    if debug:
        debug_info["kept_clusters"] = kept_clusters
        debug_info["fitted_lines"] = len(fitted)

    if debug and debug_dir:
        # 8) 聚类线段可视化（每个cluster用不同颜色：简单起见，用随机色）
        rng = np.random.default_rng(123)
        cluster_vis = img_bgr.copy()
        for idx, c in enumerate(clusters):
            color = tuple(int(x) for x in rng.integers(0, 255, size=3))
            # 从c.xs/c.ys恢复成线段对(每两个点一段)
            xs = c.xs
            ys = c.ys
            for i in range(0, len(xs), 2):
                if i + 1 >= len(xs):
                    break
                cv2.line(cluster_vis,
                         (int(xs[i]), int(ys[i])),
                         (int(xs[i+1]), int(ys[i+1])),
                         color, 2)

        imwrite_debug(os.path.join(debug_dir, "08_clusters.png"), cluster_vis)

        # 9) 拟合结果叠加
        imwrite_debug(os.path.join(debug_dir, "09_fitted_lines.png"), draw_lines_on_image(img_bgr, fitted, thickness=6))

    return fitted, debug_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-lane detection using Hough Transform")
    parser.add_argument("--image", required=True, help="输入图像路径")
    parser.add_argument("--out", default="road_result.jpg", help="输出可视化图像路径")
    parser.add_argument("--no-color", action="store_true", help="关闭白/黄车道线颜色掩膜")

    # ROI tuning
    parser.add_argument("--roi-top", type=float, default=0.65, help="ROI 顶部 y 比例")
    parser.add_argument("--roi-top-margin", type=float, default=0.12, help="ROI 顶部左右边距比例")
    parser.add_argument("--roi-bottom-margin", type=float, default=0.05, help="ROI 底部左右边距比例")

    # edge/hough tuning
    parser.add_argument("--canny-low", type=int, default=80)
    parser.add_argument("--canny-high", type=int, default=160)
    parser.add_argument("--hough-th", type=int, default=40)
    parser.add_argument("--min-line-len", type=int, default=50, help="minLineLength (<=0 表示自动)")
    parser.add_argument("--max-line-gap", type=int, default=50, help="maxLineGap (<=0 表示自动)")

    # debug
    parser.add_argument("--debug", action="store_true", help="输出中间处理结果")
    parser.add_argument("--debug-dir", default="debug_out", help="中间处理结果输出目录")
    parser.add_argument("--debug-max-segs", type=int, default=500, help="最多绘制多少条线段避免太慢/太糊")

    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"无法读取图像：{args.image}")

    min_line_len = None if args.min_line_len <= 0 else int(args.min_line_len)
    max_line_gap = None if args.max_line_gap <= 0 else int(args.max_line_gap)

    lines, dbg = detect_lane_lines_hough(
        img,
        use_color_mask=not args.no_color,
        roi_top_ratio=float(args.roi_top),
        roi_top_margin=float(args.roi_top_margin),
        roi_bottom_margin=float(args.roi_bottom_margin),
        canny_low=int(args.canny_low),
        canny_high=int(args.canny_high),
        hough_threshold=int(args.hough_th),
        min_line_length=min_line_len,
        max_line_gap=max_line_gap,
        debug=bool(args.debug),
        debug_dir=str(args.debug_dir) if args.debug else "",
        debug_max_segs=int(args.debug_max_segs),
    )

    result = []
    for i, (x_b, y_b, x_t, y_t) in enumerate(lines):
        result.append({
            "id": i,
            "x_bottom": int(x_b), "y_bottom": int(y_b),
            "x_top": int(x_t), "y_top": int(y_t),
        })

    print("Detected lane lines (pixel coords):")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.debug:
        print("Debug info:")
        print(json.dumps(dbg, ensure_ascii=False, indent=2))
        print(f"Saved intermediate images -> {args.debug_dir}")

    vis = draw_lines_on_image(img, lines)
    cv2.imwrite(args.out, vis)
    print(f"Saved visualization -> {args.out}")


if __name__ == "__main__":
    main()