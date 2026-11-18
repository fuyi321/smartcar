"""Build and replay the archived ring diagnostic version from the repository root."""
import csv
import ctypes
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path.cwd()
ROUND = Path(__file__).resolve().parent.name
OUT = ROOT / "output" / ROUND
INPUT = ROOT / "input/附加图像（圆环、障碍物、十字路口）/附加图像"

EXPORTS = r"""
extern "C" {
__declspec(dllexport) void run_frame(const uint8_t *pixels, int threshold) {
    memcpy(g_VideoImageData, pixels, sizeof(g_VideoImageData));
    binary_threshold = static_cast<uint8_t>(threshold);
    Search();
    calcTurningCenter();
}
__declspec(dllexport) int count_points(int k) {
    return k == 0 ? edge_num_l : k == 1 ? edge_num_r : k == 2 ? mid_point_num : k < 5 ? raw_edge_count : prefit_edge_count;
}
__declspec(dllexport) int point_coord(int k, int i, int col) {
    const ImagePoint *pts = k == 0 ? edge_l : k == 1 ? edge_r : k == 2 ? mid_points :
                            k == 3 ? raw_edge_l : k == 4 ? raw_edge_r : k == 5 ? prefit_edge_l : prefit_edge_r;
    return col ? pts[i].y : pts[i].x;
}
__declspec(dllexport) int metric(int k) {
    const int values[] = {turning_center, target_detected, zebra_detected, target_report_candidate, target_report_seen,
                          target_near_candidate, target_repair_applied, target_path_reused,
                          branch_path_rebuilt, static_cast<int>(target_gate_rejections), outer_edge_repairs, far_branch_cutoff, ring_obstacle_rejections,
                          obstacle_candidate_side, obstacle_candidate_lower, obstacle_candidate_upper,
                          obstacle_sweep_first, obstacle_sweep_last,
                          turning_center_unfiltered, turning_center_filter_input};
    return values[k];
}
__declspec(dllexport) const char *fit_source() { return path_fit_source; }
}
"""


def main():
    sys.path.insert(0, os.environ["SC_DEPS"])
    import cv2
    import numpy as np

    frames = [INPUT / f"{number}.jpg" for number in range(720, 838)]
    if not all(frame.is_file() for frame in frames):
        raise SystemExit("Expected images 720–837 under the archived input directory.")

    source = (ROOT / "image.cpp").read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    handoff = Path(__file__).with_name("测试与交接说明.md").read_text(encoding="utf-8")
    if sha not in handoff:
        raise SystemExit(f"image.cpp SHA-256 differs from the archived version: {sha}")

    header = (ROOT / "image.h").read_text(encoding="utf-8")
    board = (ROOT / "include/board_config.h").read_text(encoding="utf-8")
    constants = re.findall(r"^#define (?:MAX_\w+|TURNING_CALC_HEIGHT|IMAGE_CENTER_X)\s+\d+", header + "\n" + board, re.M)
    typedef = re.search(r"typedef struct \{.*?\} ImagePoint;", header, re.S).group()
    algorithm, separator, _ = source.decode("utf-8").partition("void Image_DrawOverlay(void)")
    if not separator:
        raise SystemExit("Could not find the end of the standalone image algorithm.")
    algorithm = re.sub(r"^(?:#include |static cv::Mat )[^\n]*\n", "", algorithm, flags=re.M)
    driver = ("#include <stdint.h>\n#include <string.h>\n#include <math.h>\n#include <stdlib.h>\n"
              "#define IMAGE_RING_DIAGNOSTICS\n" + "\n".join(constants) + "\n" + typedef + "\n" +
              algorithm + EXPORTS)

    OUT.mkdir()
    (OUT / "image.cpp").write_bytes(source)
    binary = OUT / "algorithm.dll"
    generated = OUT / "test_driver.cpp"
    generated.write_bytes(driver.encode("utf-8"))
    zig = ROOT / "tools/.test_runtime/ziglang/zig.exe"
    subprocess.run([str(zig), "c++", "-shared", "-O2", "-std=c++17", str(generated),
                    "-o", str(binary)], check=True)
    lib = ctypes.CDLL(str(binary))
    lib.run_frame.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
    lib.run_frame.restype = None
    lib.fit_source.restype = ctypes.c_char_p

    with (OUT / "results.csv").open("w", encoding="utf-8-sig", newline="") as summary, (
        OUT / "edge_trace.csv"
    ).open("w", encoding="utf-8-sig", newline="") as edges:
        result, trace = csv.writer(summary), csv.writer(edges)
        result.writerow(["input", "status", "otsu", "left_points", "right_points", "mid_points",
                         "raw_rows", "prefit_rows", "turning_center", "target", "zebra", "report_candidate", "report_seen",
                         "near_candidate", "repair_applied", "path_reused", "branch_rebuilt",
                         "gate_rejections", "outer_edge_repairs", "far_branch_cutoff", "ring_obstacle_rejections", "obstacle_side", "obstacle_lower", "obstacle_upper", "sweep_first", "sweep_last", "center_unfiltered", "center_filter_input", "fit_source"])
        trace.writerow(["input", "stage", "row_from_bottom", "left_col", "right_col"])
        for frame in frames:
            gray = cv2.imdecode(np.fromfile(frame, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                result.writerow([frame.name, "read_failed"])
                continue
            height, width = gray.shape
            if (width, height) != (160, 97):
                interpolation = cv2.INTER_AREA if width > 160 or height > 97 else cv2.INTER_LINEAR
                gray = cv2.resize(gray, (160, 97), interpolation=interpolation)
            threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            pixels = np.ascontiguousarray(gray[::-1])
            lib.run_frame(pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), int(threshold))
            counts = [lib.count_points(kind) for kind in (0, 1, 2, 3, 5)]
            fit = lib.fit_source().decode()
            for stage, kind, count in (("raw", 3, counts[3]), ("prefit", 5, counts[4])):
                for i in range(count):
                    trace.writerow([frame.name, stage, lib.point_coord(kind, i, 0),
                                    lib.point_coord(kind, i, 1), lib.point_coord(kind + 1, i, 1)])
            if fit == "obstacle":
                for i in range(min(counts[0], counts[1])):
                    trace.writerow([frame.name, "obstacle_final", lib.point_coord(0, i, 0),
                                    lib.point_coord(0, i, 1), lib.point_coord(1, i, 1)])
            overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for kind, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                for i in range(counts[kind]):
                    col = lib.point_coord(kind, i, 1)
                    row = 96 - lib.point_coord(kind, i, 0)
                    cv2.circle(overlay, (col, row), 1, color, -1)
            metrics = [lib.metric(i) for i in range(20)]
            if metrics[1]:
                cv2.circle(overlay, (12, 12), 8, (0, 255, 0), 2)
            ok, encoded = cv2.imencode(".jpg", overlay)
            if ok:
                encoded.tofile(OUT / frame.name)
            result.writerow([frame.name, "ok" if ok else "write_failed", int(threshold),
                             *counts, *metrics, fit])
    print(f"{len(frames)} inputs, image.cpp {sha}")
    print(OUT)


if __name__ == "__main__":
    main()
