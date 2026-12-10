#include "image.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <opencv2/imgproc.hpp>
#include "board_config.h"
#include "camera_driver.h"

uint8_t g_VideoImageData[MAX_VIDEO_LINE][MAX_VIDEO_POINT]; // 灰度图像数组
uint8_t binary_threshold = 130; // OTSU 阈值


int edge_num_l = 0; // 左边沿点数
ImagePoint edge_l[MAX_EDGE_POINT_NUM]; // 左边沿点数组
int edge_num_r = 0; // 右边沿点数
ImagePoint edge_r[MAX_EDGE_POINT_NUM]; // 右边沿点数组
int mid_point_num = 0; // 中线点数
ImagePoint mid_points[MAX_MID_POINT_NUM]; // 中线点数组

int turning_center = IMAGE_CENTER_X; // 转向中心，默认在图像正中间
static int image_path_heading = 0;
static int image_path_curvature = 0;
static int image_path_confidence = 0;
static float image_straight_center = -1.0f;
static float image_straight_slope = 0.0f;
static int image_small_curve = 0;
static bool image_use_lane_geometry = false;
static bool image_special_path = false;
static bool image_obstacle_path = false;
static bool image_obstacle_ahead = false;
static int image_obstacle_near_side = 0;
static int image_near_left_edge = -1;
static int image_near_right_edge = -1;
struct ObstacleCorridor {
    int avoid_side = 0;
    int entry_row = -1;
    int center = -1;
    int face_room_pct = -1;
};
static ObstacleCorridor image_obstacle_corridor;
static int image_near_lost_frames = 0;
static int image_reacquire_frames = -1;
static int image_reacquire_center = IMAGE_CENTER_X;

static cv::Mat g_raw_frame; // 摄像头原始 BGR 图像
static cv::Mat g_gray_frame; // 灰度图
static cv::Mat g_binary_frame; // OTSU 二值化图像
static cv::Mat g_overlay_frame; // 带算法标注的调试图

// 为了代码简短的重命名宏定义
#define IMG                 g_VideoImageData        // 灰度图像数组
#define IMG_H               MAX_VIDEO_LINE          // 图像高度
#define IMG_W               MAX_VIDEO_POINT         // 图像宽度
#define MAX_WB_NUM          MAX_WHITE_BLOCK_NUM     // 每行最大白块数量
#define TURN_HEIGHT         TURNING_CALC_HEIGHT     // 转向中心计算高度

// 实用宏定义函数
#define IS_WHITE(x, y)      (IMG[(x)][(y)] > binary_threshold)
#ifndef MIN
#define MIN(a, b)           ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b)           ((a) > (b) ? (a) : (b))
#endif

/**
 * @brief 图像处理初始化，清空上一轮的遗留变量
 */
static void variable_init(void)
{
    edge_num_l = 0;
    edge_num_r = 0;
    mid_point_num = 0;
}

static void search_curve_mid(void); // 弯道优化模块
static bool search_scurve_straight_mid(void); // 普通连续弯道（S 弯）直穿走廊直线拟合
static bool search_near_exit(int far_cutoff);
static bool search_near_mid(void);  // 单边缺失时，按直道参考半宽补偿
static bool search_crossroad_mid(void); // 十字路口补线模块
static int search_median(int a, int b, int c);
static bool search_near_valid = false;
static bool search_obstacle_mid(void);
static bool search_obstacle_approach(void);
static int obstacle_free_edge_at_near_row(const ImagePoint *other, int count, int outward);

enum TargetMaskBits : uint8_t {
    TARGET_REPORT = 1, TARGET_REPAIR = 2, TARGET_BRAKE = 4, TARGET_NO_BRAKE = 8
};
static uint8_t target_mask[IMG_H][IMG_W]; // 识别和控制共用存储，各自使用独立位
enum TargetGate {
    TARGET_GATE_FAR = 1, TARGET_GATE_FAR_WHITE = 2, TARGET_GATE_NEAR_WHITE = 4,
    TARGET_GATE_OVERLAP = 8, TARGET_GATE_NO_BREAK = 16, TARGET_GATE_NO_GAIN = 32
};
#ifdef IMAGE_RING_DIAGNOSTICS
static unsigned target_gate_rejections;
static bool target_report_candidate;
static bool target_report_seen;
static int raw_edge_count;
static ImagePoint raw_edge_l[IMG_H], raw_edge_r[IMG_H];
static const char *path_fit_source;
static int outer_edge_repairs;
static int ring_obstacle_rejections;
static int obstacle_candidate_side;
static int obstacle_candidate_lower, obstacle_candidate_upper;
static int obstacle_sweep_first, obstacle_sweep_last;
static int turning_center_unfiltered, turning_center_filter_input;
static int far_branch_cutoff;
static int prefit_edge_count;
static ImagePoint prefit_edge_l[IMG_H], prefit_edge_r[IMG_H];
static bool scurve_straight_applied;
static float scurve_line_y0;
static float scurve_line_slope;
static float scurve_margin_ratio;
#endif

static bool reject_target_repair(TargetGate reason)
{
#ifdef IMAGE_RING_DIAGNOSTICS
    target_gate_rejections |= reason;
#else
    (void)reason;
#endif
    return false;
}
static bool target_detected = false;
static int target_center_row = -1;
static int target_approach_row = -1;
static int target_preview_last_row = -1, target_preview_last_col = -1;
static int target_preview_last_width = 0;
static bool target_repair_applied = false;
static bool target_near_candidate = false;
static bool target_path_reused = false;
static bool branch_path_rebuilt = false;
static const int TARGET_MIN_NEAR_ROWS = TURN_HEIGHT / 2;
static ImagePoint target_previous_near[TURN_HEIGHT + 1];
static int target_previous_count = 0;
static unsigned target_reuse_frames = 0;
static uint8_t element_white[IMG_H][IMG_W];
static uint8_t zebra_mask[IMG_H][IMG_W];
static bool zebra_detected = false;
static int zebra_nearest_row = -1;
// Only the reporting flag is debounced; geometry masks always use this frame.
static unsigned target_confirm_frames = 0;
static const unsigned TARGET_CONFIRM_FRAMES = 3;
static unsigned target_brake_confirm_frames = 0;
static const unsigned TARGET_BRAKE_CONFIRM_FRAMES = 2;

// 全图 OTSU 保留赛道边界；局部均值阈值单独保留浅色靶环的纹理。
static void prepare_element_binary(void)
{
    static int sum[IMG_H + 1][IMG_W + 1];
    memset(sum, 0, sizeof(sum));
    for(int r = 0; r < IMG_H; r++)
        for(int c = 0; c < IMG_W; c++)
            sum[r+1][c+1] = IMG[r][c] + sum[r][c+1] + sum[r+1][c] - sum[r][c];
    for(int r = 0; r < IMG_H; r++)
        for(int c = 0; c < IMG_W; c++)
        {
            int top = MAX(0, r-5), bottom = MIN(IMG_H, r+6);
            int left = MAX(0, c-5), right = MIN(IMG_W, c+6);
            int area = (bottom-top)*(right-left);
            int total = sum[bottom][right]-sum[top][right]-sum[bottom][left]+sum[top][left];
            element_white[r][c] = IMG[r][c] > binary_threshold &&
                                  (int(IMG[r][c]) + 4)*area >= total;
        }
}

// 靶环的黑色部分在赛道几何计算中视作白色，避免后续弯道补线再次截断。
#undef IS_WHITE
#define IS_WHITE(x, y) (IMG[(x)][(y)] > binary_threshold || (target_mask[(x)][(y)] & TARGET_REPAIR) || zebra_mask[(x)][(y)])

static int target_flood(int row, int col, bool white, uint8_t seen[IMG_H][IMG_W],
                        int *queue, bool &touches_border, bool raw = false)
{
    int head = 0, count = 1;
    queue[0] = row * IMG_W + col;
    seen[row][col] = 1;
    touches_border = false;
    while(head < count)
    {
        int pos = queue[head++], x = pos / IMG_W, y = pos % IMG_W;
        if(x == 0 || x == IMG_H - 1 || y == 0 || y == IMG_W - 1)
            touches_border = true;
        for(int dx = -1; dx <= 1; dx++)
            for(int dy = -1; dy <= 1; dy++)
            {
                int nx = x + dx, ny = y + dy;
                if(nx < 0 || nx >= IMG_H || ny < 0 || ny >= IMG_W || seen[nx][ny]) continue;
                if((raw ? IMG[nx][ny] > binary_threshold : bool(element_white[nx][ny])) != white) continue;
                seen[nx][ny] = 1;
                queue[count++] = nx * IMG_W + ny;
            }
    }
    return count;
}

// 从内部白块出发，沿指定方向验证完整的“白 -> 黑 -> 白”。
static int target_ray(int row, int col, int dx, int dy)
{
    while(row >= 0 && row < IMG_H && col >= 0 && col < IMG_W &&
          element_white[row][col]) { row += dx; col += dy; }
    if(row < 0 || row >= IMG_H || col < 0 || col >= IMG_W) return -1;
    int black = row * IMG_W + col;
    while(row >= 0 && row < IMG_H && col >= 0 && col < IMG_W &&
          !element_white[row][col]) { row += dx; col += dy; }
    return row >= 0 && row < IMG_H && col >= 0 && col < IMG_W ? black : -1;
}

struct TargetRaySpan
{
    int black_row;
    int black_col;
    int outer_row;
    int outer_col;
    int black_length;
};

// 圆环黑线受反光、磨损或二值化影响时可能断开，不能只依赖黑色连通域。
// 这里记录从中心白区出发的一条“白 -> 黑 -> 外侧白”完整射线。
static bool target_ray_span(int row, int col, int dx, int dy, TargetRaySpan &span)
{
    while(row >= 0 && row < IMG_H && col >= 0 && col < IMG_W &&
          element_white[row][col])
    {
        row += dx;
        col += dy;
    }
    if(row < 0 || row >= IMG_H || col < 0 || col >= IMG_W)
    {
        return false;
    }

    span.black_row = row;
    span.black_col = col;
    span.black_length = 0;
    while(row >= 0 && row < IMG_H && col >= 0 && col < IMG_W &&
          !element_white[row][col])
    {
        span.black_length++;
        row += dx;
        col += dy;
    }
    if(row < 0 || row >= IMG_H || col < 0 || col >= IMG_W)
    {
        return false;
    }

    span.outer_row = row;
    span.outer_col = col;
    return span.black_length > 0;
}

// 制动候选至少有三个象限呈现离轴的白-黑-白弧带。矩形角、交叉线和
// 条纹可以通过四条轴向射线，但通常不满足这个判据；允许圆环缺一段弧。
static bool target_has_diagonal_arcs(int top, int bottom, int left, int right, bool local_threshold = false)
{
    const auto sample = [=](int row_sign, int col_sign, int fraction) {
        const int row = (10 * (top + bottom) + row_sign * (bottom - top) * fraction + 10) / 20;
        const int col = (10 * (left + right) + col_sign * (right - left) * fraction + 10) / 20;
        return row * IMG_W + col;
    };
    int supported = 0;
    for(int row_sign = -1; row_sign <= 1; row_sign += 2)
        for(int col_sign = -1; col_sign <= 1; col_sign += 2)
        {
            const int inner = sample(row_sign, col_sign, 4);
            const int outer = sample(row_sign, col_sign, 9);
            if(!element_white[inner / IMG_W][inner % IMG_W] ||
               !element_white[outer / IMG_W][outer % IMG_W]) continue;
            for(int fraction = 6; fraction <= 8; fraction++)
            {
                const int pos = sample(row_sign, col_sign, fraction);
                const int row = pos / IMG_W;
                const int col = pos % IMG_W;
                const bool dark = local_threshold ? !element_white[row][col] :
                                                     IMG[row][col] <= binary_threshold;
                if(dark && !zebra_mask[row][col])
                {
                    supported++;
                    break;
                }
            }
        }
    return supported >= 3;
}

// 远处小环的斜向采样点可能取整到同一个像素。圆弧在角点留白，
// 并沿相邻的水平或竖直侧延伸。按像素检查四个象限，至少三个有弧段。
static bool target_has_small_preview_arcs(const TargetRaySpan &near_ray,
                                         const TargetRaySpan &far_ray,
                                         int outer_left, int outer_right,
                                         int inner_left, int inner_right)
{
    const int center_row_twice = near_ray.black_row + far_ray.black_row;
    const int center_col_twice = inner_left + inner_right;
    int supported = 0;
    for(int row_side = -1; row_side <= 1; row_side += 2)
        for(int col_side = -1; col_side <= 1; col_side += 2)
        {
            const int row = row_side < 0 ? near_ray.outer_row + 1 : far_ray.outer_row - 1;
            const int col = col_side < 0 ? outer_left + 1 : outer_right - 1;
            if(!element_white[row][col]) continue;

            bool has_arc = false;
            for(int c = col - col_side; col_side * (2 * c - center_col_twice) > 0; c -= col_side)
                has_arc |= !element_white[row][c] && !zebra_mask[row][c];
            for(int r = row - row_side; row_side * (2 * r - center_row_twice) > 0; r -= row_side)
                has_arc |= !element_white[r][col] && !zebra_mask[r][col];
            if(has_arc) supported++;
        }
    return supported >= 3;
}

static void record_target_preview(int row, int col, int width)
{
    const int forward_rows = target_preview_last_row - row;
    // 图传回放中远环一帧可前移 17 行。仅在向车头移动且环宽增加时放宽配对。
    const bool approaching = target_preview_last_row >= 48 && forward_rows > 9 &&
                             forward_rows <= 18 && width > target_preview_last_width;
    if(row >= 0 && target_preview_last_row >= 0 && abs(col - target_preview_last_col) <= 10 &&
       (abs(forward_rows) <= 9 || approaching)) target_approach_row = row;
    target_preview_last_row = row;
    target_preview_last_col = col;
    target_preview_last_width = width;
}

// 远环预览只负责提前限速，停车仍由独立的制动候选确认。
static void find_target_approach(void)
{
    const int last = MIN(76, MIN(edge_num_l, edge_num_r) - 7);
    if(zebra_detected || zebra_nearest_row >= 0 || image_obstacle_path)
    {
        record_target_preview(-1, -1, 0);
        return;
    }
    int small_row = -1, small_col = -1, small_candidate_width = 0;
    for(int row = 24; row < last; row++)
    {
        const int near = row - 6, far = row + 6;
        const int left = MAX(edge_l[near].y, edge_l[far].y) + 2;
        const int right = MIN(edge_r[near].y, edge_r[far].y) - 2;
        const int lane_width = edge_r[row].y - edge_l[row].y;
        if(right - left < 10 || lane_width < 18 ||
           abs(edge_l[near].y + edge_r[near].y - edge_l[far].y - edge_r[far].y) > 16)
            continue;

        // 同一连续白块里的像素共用左右黑带和外侧白点，每行只向右扫描一次。
        const uint8_t *white = element_white[row];
        int pos = left;
        while(pos <= right && !white[pos]) pos++;
        int previous_white_end = left - 1;
        while(pos <= right)
        {
            const int inner_left = pos;
            while(pos <= right && white[pos]) pos++;
            const int inner_right = pos - 1;
            while(pos <= right && !white[pos]) pos++;
            const int outer_left = previous_white_end;
            const int outer_right = pos;
            previous_white_end = inner_right;

            const int aperture = inner_right - inner_left + 1;
            const int width = outer_right - outer_left;
            const bool small_width = width <= 18;
            if(outer_left < left || outer_right > right || aperture < 2 ||
               (!small_width && ((row & 1) || aperture < 3)) ||
               width < 5 || width > 29 || width * 10 < lane_width || width * 5 > 2 * lane_width ||
               MAX(inner_left - outer_left - 1, outer_right - inner_right - 1) * 3 > width)
                continue;

            const int inset = aperture >= 3 ? 1 : 0;
            const int first = MAX(left + 3, inner_left + inset);
            const int end = MIN(right - 3, inner_right - inset);
            for(int col = first; col <= end; col++)
            {
                if(zebra_mask[row][col] || col - (inner_left - 1) > 12 ||
                   abs(inner_left + inner_right - 2 * col) > MAX(2, width / 4))
                    continue;

                TargetRaySpan n, f;
                if(!target_ray_span(row, col, -1, 0, n) || !target_ray_span(row, col, 1, 0, f))
                    continue;
                const int height = f.outer_row - n.outer_row;
                const bool small = small_width && height <= 11;
                if((!small && ((row & 1) || aperture < 3)) ||
                   height < 4 || height > 20 || width > 4 * height || height > 2 * width ||
                   MAX(n.black_length, f.black_length) * 2 >= height ||
                   abs(n.black_row + f.black_row - 2 * row) > MAX(2, height / 3) ||
                   zebra_mask[n.black_row][col] || zebra_mask[f.black_row][col])
                    continue;

                if((row & 1) == 0 && aperture >= 3 &&
                   target_has_diagonal_arcs(n.outer_row, f.outer_row, outer_left, outer_right, true))
                {
                    record_target_preview(row, col, width);
                    return;
                }
                if(!small || small_row >= 0) continue;

                // 小轮廓容易由赛道纹理凑出。四个方向均应有可见的亮暗落差。
                const int center = IMG[row][col];
                const int min_contrast = 8;
                if(MIN(center, IMG[row][outer_left]) - IMG[row][inner_left - 1] < min_contrast ||
                   MIN(center, IMG[row][outer_right]) - IMG[row][inner_right + 1] < min_contrast ||
                   MIN(center, IMG[n.outer_row][col]) - IMG[n.black_row][col] < min_contrast ||
                   MIN(center, IMG[f.outer_row][col]) - IMG[f.black_row][col] < min_contrast)
                    continue;
                if(!target_has_diagonal_arcs(n.outer_row, f.outer_row, outer_left, outer_right, true) &&
                   !target_has_small_preview_arcs(n, f, outer_left, outer_right, inner_left, inner_right))
                    continue;
                small_row = row;
                small_col = col;
                small_candidate_width = width;
            }
        }
    }
    record_target_preview(small_row, small_col, small_candidate_width);
}

// 用黑色环带自身的中心和协方差消除椭圆的旋转及宽高比例。
// 归一化后，椭圆像素到中心的距离接近；矩形尖角和杂散黑块偏离较大。
static bool target_is_elliptic_band(const int *pixels, int count)
{
    double sum_row = 0.0, sum_col = 0.0;
    double sum_rr = 0.0, sum_cc = 0.0, sum_rc = 0.0;
    for(int i = 0; i < count; i++)
    {
        const int row = pixels[i] / IMG_W;
        const int col = pixels[i] % IMG_W;
        sum_row += row;
        sum_col += col;
        sum_rr += row * row;
        sum_cc += col * col;
        sum_rc += row * col;
    }
    const double center_row = sum_row / count;
    const double center_col = sum_col / count;
    const double rr = sum_rr / count - center_row * center_row;
    const double cc = sum_cc / count - center_col * center_col;
    const double rc = sum_rc / count - center_row * center_col;
    const double determinant = rr * cc - rc * rc;
    if(rr <= 0.0 || determinant <= 0.0) return false;

    const double row_scale = 1.0 / sqrt(rr);
    const double col_scale = sqrt(rr / determinant);
    const double skew = rc / rr;
    double squared_error = 0.0;
    double corner_x = 0.0, corner_y = 0.0;
    for(int i = 0; i < count; i++)
    {
        const double row = pixels[i] / IMG_W - center_row;
        const double col = pixels[i] % IMG_W - center_col;
        const double x = row * row_scale;
        const double y = (col - skew * row) * col_scale;
        const double xx = x * x, yy = y * y;
        const double radius_squared = xx + yy;
        const double radial_error = radius_squared - 2.0;
        squared_error += radial_error * radial_error;
        if(radius_squared <= 0.001) continue;
        // 四个角会形成每 90 度重复的半径误差，斜着出现的矩形也能过滤。
        const double weight = radial_error / (radius_squared * radius_squared);
        corner_x += weight * (xx * xx - 6.0 * xx * yy + yy * yy);
        corner_y += weight * (4.0 * x * y * (xx - yy));
    }
    const double corner_limit = count * 0.10;
    return squared_error <= count * 0.36 &&
        corner_x * corner_x + corner_y * corner_y <= corner_limit * corner_limit;
}

// 赛道归属只用第一遍搜线，以及候选上下方的原始白带。
static bool target_can_repair(int first, int last, int left, int right)
{
    int center = (left + right) / 2;
    if(first >= TURN_HEIGHT || last + 1 >= IMG_H)
        return reject_target_repair(TARGET_GATE_FAR);

    int far = last + 1;
    while(far < IMG_H && far <= last + 3 && IMG[far][center] <= binary_threshold) far++;
    if(far >= IMG_H || far > last + 3) return reject_target_repair(TARGET_GATE_FAR_WHITE);

    int far_left = center;
    int far_right = center;
    while(far_left > 0 && IMG[far][far_left - 1] > binary_threshold) far_left--;
    while(far_right + 1 < IMG_W && IMG[far][far_right + 1] > binary_threshold) far_right++;
    if(far_left >= left || far_right <= right) return reject_target_repair(TARGET_GATE_FAR_WHITE);

    // 贴底时没有下方完整白带，要求底行至少有一侧原始白带与上方通道重合。
    int near_row = first > 0 ? MIN(first - 1, edge_num_l - 1) : 0;
    if(near_row < 0 || (first > 0 && first - near_row > 3)) return reject_target_repair(TARGET_GATE_NEAR_WHITE);
    if(first == 0)
    {
        bool left_flank = left - 1 >= far_left && IMG[0][left - 1] > binary_threshold;
        bool right_flank = right + 1 <= far_right && IMG[0][right + 1] > binary_threshold;
        if(!left_flank && !right_flank) return reject_target_repair(TARGET_GATE_NEAR_WHITE);
    }
    else if(left <= edge_l[near_row].y || right >= edge_r[near_row].y)
    {
        return reject_target_repair(TARGET_GATE_NEAR_WHITE);
    }

    // 只填影响白带连续性或宽度的候选。
    // 远端通道需要与近端主通道有足够的横向重合，避免接上邻侧白区。
    if(edge_num_l > 0)
    {
        int overlap = MIN(far_right, edge_r[near_row].y) - MAX(far_left, edge_l[near_row].y) + 1;
        int near_width = edge_r[near_row].y - edge_l[near_row].y + 1;
        if(overlap < MAX(3, near_width / 2)) return reject_target_repair(TARGET_GATE_OVERLAP);
    }
    for(int row = first; row <= last; row++)
    {
        if(row < edge_num_l && edge_l[row].y < left && edge_r[row].y > right) continue;
        target_near_candidate = true;
        return true;
    }
    return reject_target_repair(TARGET_GATE_NO_BREAK);
}

/**
 * @brief 圆环备用补线：允许环形黑线存在小断口，但四个方向都必须满足白黑白结构。
 * @note 只把椭圆外框内的非白像素加入掩膜，避免把圆环旁边的赛道外黑区填白。
 */
static bool search_target_ray_fallback(TargetMaskBits use, bool report_found = false)
{
    // 每隔两个像素检查一个可能的圆心，不再依赖“内部白块必须完全封闭”。
    // 圆环有反光缺口、内部白区与赛道连通时，原来的白块中心会偏离圆心；
    // 稀疏扫描仍能在圆环内部找到同时满足四方向白黑白结构的点。
    int limit = use == TARGET_REPORT ? IMG_H - 2 : MIN(IMG_H - 2, TURN_HEIGHT + IMG_H * 2 / 5);
    for(int row = 2; row < limit; row += 2)
        for(int center_col = 2; center_col < IMG_W - 2; center_col += 2)
        {
            if(!element_white[row][center_col])
            {
                continue;
            }

            // 圆心附近应以白色为主，排除刚好位于细小反光点上的候选。
            int core_white = 0;
            for(int dr = -2; dr <= 2; dr++)
                for(int dc = -2; dc <= 2; dc++)
                    if(element_white[row + dr][center_col + dc]) core_white++;
            if(core_white < 18)
            {
                continue;
            }

            TargetRaySpan ray_l, ray_r, ray_near = {}, ray_far;
            if(!target_ray_span(row, center_col, 0, -1, ray_l) ||
               !target_ray_span(row, center_col, 0, 1, ray_r) ||
               !target_ray_span(row, center_col, 1, 0, ray_far))
            {
                continue;
            }

            bool clipped_bottom = !target_ray_span(row, center_col, -1, 0, ray_near);
            if(clipped_bottom &&
               (use == TARGET_REPORT || row >= TURN_HEIGHT / 2 || ray_near.black_length == 0))
                continue;

            int inner_left = center_col - ray_l.black_col;
            int inner_right = ray_r.black_col - center_col;
            int inner_near = row - ray_near.black_row;
            int inner_far = ray_far.black_row - row;
            if(inner_left < 2 || inner_right < 2 || inner_near < 2 || inner_far < 2 ||
               MAX(inner_left, inner_right) > 3 * MIN(inner_left, inner_right) + 2 ||
               MAX(inner_near, inner_far) > 3 * MIN(inner_near, inner_far) + 2)
            {
                continue;
            }

            int left = ray_l.outer_col;
            int right = ray_r.outer_col;
            int near_row = clipped_bottom ? 0 : ray_near.outer_row;
            int far_row = ray_far.outer_row;
            int width = right - left + 1;
            int height = far_row - near_row + 1;
            if(width < 8 || height < 6 || width > IMG_W * 3 / 8 || height > IMG_H * 2 / 5 ||
               width > 3 * height || height > 3 * width)
            {
                continue;
            }

            // 黑线不能厚到接近半径，否则更像障碍块或赛道外区域。
            int max_stroke = MAX(MAX(ray_l.black_length, ray_r.black_length),
                                 MAX(ray_near.black_length, ray_far.black_length));
            if(max_stroke * 3 >= MIN(width, height) * 2)
            {
                continue;
            }

            int first = clipped_bottom ? 0 : near_row + 1;
            if(use == TARGET_REPAIR && !target_can_repair(first, far_row - 1, left + 1, right - 1)) continue;
            int center_x2 = near_row + far_row;
            int center_y2 = left + right;
            long long width2 = (long long)width * width;
            long long height2 = (long long)height * height;
            const auto in_ellipse = [=](int r, int c) {
                long long nx = 2LL * c - center_y2;
                long long ny = 2LL * r - center_x2;
                return nx * nx * height2 + ny * ny * width2 <= width2 * height2;
            };
            // 射线补救用于断环。已经判定为非制动候选的连通块不再被它升级。
            const bool touches_rejected_shape =
                (target_mask[ray_l.black_row][ray_l.black_col] & TARGET_NO_BRAKE) ||
                (target_mask[ray_r.black_row][ray_r.black_col] & TARGET_NO_BRAKE) ||
                (target_mask[ray_near.black_row][ray_near.black_col] & TARGET_NO_BRAKE) ||
                (target_mask[ray_far.black_row][ray_far.black_col] & TARGET_NO_BRAKE);
            const bool arc_support = use == TARGET_REPORT && !touches_rejected_shape &&
                target_has_diagonal_arcs(near_row, far_row, left, right);
            if(use == TARGET_REPORT && report_found && !arc_support) continue;
            const auto is_mask_pixel = [=](int r, int c) {
                return in_ellipse(r, c) &&
                    (use == TARGET_REPORT ? !element_white[r][c] : IMG[r][c] <= binary_threshold);
            };
            int masked = 0;
            int stripe_pixels = 0;
            for(int r = near_row; r <= far_row; r++)
                for(int c = left; c <= right; c++)
                {
                    if(is_mask_pixel(r, c))
                    {
                        masked++;
                        if(zebra_mask[r][c]) stripe_pixels++;
                    }
                }

            if(masked < (use == TARGET_REPORT ? 8 : 1)) continue;
            const bool brake_candidate = arc_support && stripe_pixels * 4 < masked;
            if(use == TARGET_REPORT && report_found && !brake_candidate) continue;
            for(int r = near_row; r <= far_row; r++)
                for(int c = left; c <= right; c++)
                    if(is_mask_pixel(r, c))
                    {
                        target_mask[r][c] |= use;
                        if(brake_candidate && !zebra_mask[r][c]) target_mask[r][c] |= TARGET_BRAKE;
                    }
            if(use == TARGET_REPAIR || brake_candidate) return true;
            // 本帧已有可补线的候选时，继续搜索真正能触发制动的圆环。
            report_found = true;
        }
    return report_found;
}

/**
 * @brief 靶环识别补线：检测赛道内的黑白黑三层圆环结构，并将黑色环带写入掩膜。
 * @note 黑色环带在赛道几何计算中视作白色，避免后续补线在环带处截断；
 *       通过左右、上下四个方向的"白—黑—白"射线验证环结构，
 *       下侧环带缺失时允许贴底，但不触碰上、左、右边界以免误判。
 */
static bool search_target_mask(void)
{
    static uint8_t black_seen[IMG_H][IMG_W];
    static int queue[IMG_H * IMG_W];
    bool report_mask_present = false;
    bool brake_mask_present = false;
    for(int row = 0; row < IMG_H; row++)
        for(int col = 1; col < IMG_W - 1; col++)
        {
            if(!element_white[row][col] || element_white[row][col-1]) continue;
            int end = col;
            while(end+1 < IMG_W && element_white[row][end+1]) end++;
            int x = row, y = (col+end)/2;
            col = end;
            if(end >= IMG_W-1 || end-y < 1) continue;
            // 左右均穿过黑环回到外部白块，即本行局部为三个白块。
            int rays[4] = {target_ray(x, y, 0, -1), target_ray(x, y, 0, 1),
                           target_ray(x, y, -1, 0), target_ray(x, y, 1, 0)};
            // 左右方向必须完整（保证是横向的环，而非竖条/横线）。
            if(rays[0] < 0 || rays[1] < 0) continue;
            // 上下方向至少一个成功（保证是环，而非贯穿左右的纯横黑条）。
            // 下边（靠近车头一侧）丢失时不再整体放弃，避免黑边被当作赛道边界。
            if(rays[2] < 0 && rays[3] < 0) continue;
            int width = rays[1]%IMG_W-rays[0]%IMG_W;
            if(width < 6) continue;  // 黑环宽度下限，过窄视为噪声

            memset(black_seen, 0, sizeof(black_seen));
            bool border;
            // Fill actual OTSU-black pixels, not local-threshold texture halos.
            if(IMG[rays[0]/IMG_W][rays[0]%IMG_W] > binary_threshold) continue;
            int count = target_flood(rays[0]/IMG_W, rays[0]%IMG_W, false, black_seen, queue, border, true);
            if(count > IMG_H*IMG_W/12) continue;  // 黑区面积上限，排除大块黑色区域

            // 用黑区包围盒计算宽高，避免依赖可能丢失的纵向射线。
            int min_r = IMG_H, max_r = -1, min_c = IMG_W, max_c = -1;
            int stripe_pixels = 0;
            for(int i = 0; i < count; i++)
            {
                int rr = queue[i] / IMG_W, cc = queue[i] % IMG_W;
                if(rr < min_r) min_r = rr;
                if(rr > max_r) max_r = rr;
                if(cc < min_c) min_c = cc;
                if(cc > max_c) max_c = cc;
                if(zebra_mask[rr][cc]) stripe_pixels++;
            }
            int bwidth = max_c - min_c;
            int bheight = max_r - min_r;
            // 黑区包围盒宽高比约束，排除细长条
            if(bwidth < 6 || bheight < 4 || bwidth > bheight*6 || bheight > bwidth*3) continue;

            // A complete ring needs both vertical rays. Only bottom-clipped
            // rings may lack the near-side ray (row zero is nearest the car).
            if(rays[3] < 0 || (rays[2] < 0 && min_r != 0)) continue;

            // 环闭合性：左右黑点必须在黑区内；上下黑点只校验成功的那一个。
            if(!black_seen[rays[0]/IMG_W][rays[0]%IMG_W] ||
               !black_seen[rays[1]/IMG_W][rays[1]%IMG_W]) continue;
            if((rays[2] >= 0 && !black_seen[rays[2]/IMG_W][rays[2]%IMG_W]) ||
               (rays[3] >= 0 && !black_seen[rays[3]/IMG_W][rays[3]%IMG_W])) continue;

            // 边界处理：允许下环带贴底（下边丢失），但不得触碰上/左/右边界，
            // 以排除黑环带与赛道外侧黑色区域连通的误判。
            if(border)
            {
                if(min_r != 0 || max_r == IMG_H-1 || min_c == 0 || max_c == IMG_W-1)
                    continue;
            }

            const bool brake_candidate = rays[2] >= 0 && stripe_pixels * 4 < count &&
                target_is_elliptic_band(queue, count);
            brake_mask_present |= brake_candidate;
            uint8_t use = TARGET_REPORT;
            if(!brake_candidate) use |= TARGET_NO_BRAKE;
            report_mask_present = true;
            if(target_can_repair(min_r, max_r, min_c, max_c))
            {
                use |= TARGET_REPAIR;
                target_repair_applied = true;
            }
            for(int i = 0; i < count; i++)
            {
                const int r = queue[i] / IMG_W;
                const int c = queue[i] % IMG_W;
                target_mask[r][c] |= use;
                if(brake_candidate && !zebra_mask[r][c]) target_mask[r][c] |= TARGET_BRAKE;
            }
        }

    if(!brake_mask_present)
        report_mask_present = search_target_ray_fallback(TARGET_REPORT, report_mask_present);
    // 白块误接到横臂时点数也可能很多，备用补线按候选几何逐个检查。
    if(!target_repair_applied) target_repair_applied = search_target_ray_fallback(TARGET_REPAIR);
    return report_mask_present;
}

// Repeated black stripes must be bounded by substantial white runs.
// No full-row fill: every component must stay within the observed stripe band.
static void search_zebra_mask(void)
{
    static uint8_t seen[IMG_H][IMG_W];
    static int queue[IMG_H * IMG_W];
    int first[IMG_H], last[IMG_H], max_gap[IMG_H];
    bool candidate[IMG_H] = {};
    memset(zebra_mask, 0, sizeof(zebra_mask));
    memset(seen, 0, sizeof(seen));
    zebra_detected = false;
    zebra_nearest_row = -1;
    const int min_white = 2;
    const int gap_limit = MAX(4, IMG_W / 12);
    for(int row = 0; row < IMG_H; row++)
    {
        int previous_end = -1, gaps = 0, low = IMG_W, high = 0, begin = 0;
        for(int col = 0; col < IMG_W; )
        {
            if(IMG[row][col] <= binary_threshold) { col++; continue; }
            int left = col;
            while(col < IMG_W && IMG[row][col] > binary_threshold) col++;
            if(col - left < min_white) continue;
            int gap = left - previous_end - 1;
            if(previous_end >= 0 && gap >= 1 && gap <= gap_limit)
            {
                if(gaps == 0) begin = previous_end + 1;
                gaps++;
                low = MIN(low, gap); high = MAX(high, gap);
                // Four white runs / three comparable black stripes suffice.
                if(gaps >= 3 && high <= 3 * low && left - begin >= IMG_W / 8)
                {
                    candidate[row] = true;
                    first[row] = begin; last[row] = left - 1;
                    max_gap[row] = high;
                }
            }
            else { gaps = 0; low = IMG_W; high = 0; }
            previous_end = col - 1;
        }
    }
    // 至少三行应观察到位置接近的条纹带。脏赛道上的孤立黑白纹理往往只
    // 能满足一两行，不能据此触发终点停车。
    bool supported_row[IMG_H] = {};
    int supported_row_count = 0;
    for(int row = 0; row < IMG_H; row++)
    {
        if(!candidate[row]) continue;
        int neighbour_count = 0;
        for(int r = MAX(0, row - 2); r <= MIN(IMG_H - 1, row + 2); r++)
        {
            if(r != row && candidate[r] &&
               abs(first[r] - first[row]) <= 3 &&
               abs(last[r] - last[row]) <= 3)
            {
                neighbour_count++;
            }
        }
        if(neighbour_count >= 2)
        {
            supported_row[row] = true;
            supported_row_count++;
        }
    }
    if(supported_row_count < 3)
    {
        return;
    }

    for(int row = 0; row < IMG_H; row++)
    {
        if(!supported_row[row]) continue;
        for(int col = first[row]; col <= last[row]; col++)
        {
            if(IMG[row][col] > binary_threshold || seen[row][col]) continue;
            bool border;
            int count = target_flood(row, col, false, seen, queue, border, true);
            int min_r = IMG_H, max_r = -1, min_c = IMG_W, max_c = -1;
            for(int i = 0; i < count; i++)
            {
                int r = queue[i] / IMG_W, c = queue[i] % IMG_W;
                min_r = MIN(min_r, r); max_r = MAX(max_r, r);
                min_c = MIN(min_c, c); max_c = MAX(max_c, c);
            }
            // Permit stripes entering the bottom of the image, never the sides
            // or horizon. Reject components connected to the outside of the track.
            if(max_r == IMG_H - 1 || min_c == 0 || max_c == IMG_W - 1 ||
               (border && min_r != 0) || count < 4 ||
               count > IMG_H * IMG_W / 12 ||
               min_c < first[row] - 3 || max_c > last[row] + 3 ||
               max_c - min_c + 1 > 2 * max_gap[row] + 4) continue;
            for(int i = 0; i < count; i++)
                zebra_mask[queue[i] / IMG_W][queue[i] % IMG_W] = 1;
        }
    }
}

// 从底部追踪连续白块。靶环补线通过门槛后才进行第二次搜索。
static void search_lane_edges(uint8_t target_bits)
{
    edge_num_l = edge_num_r = 0;
    int line = 0;

    // 逐行向上搜索
    for(line = 0; line < IMG_H && edge_num_l < MAX_EDGE_POINT_NUM && edge_num_r < MAX_EDGE_POINT_NUM; line++)
    {
        // 遍历本行，寻找本行所有的白块（连续的白色像素）
        int white_block_num = 0; // 本行白块数
        static int wb_start[MAX_WB_NUM] = {}; // 本行白块(们)的左侧起点
        static int wb_end[MAX_WB_NUM] = {}; // 本行白块(们)的右侧终点
        
        // 从左到右遍历，计算本行白块数，并填充起点和终点数组
        // 外层循环：找白块起点
        for(int i = 0; i < IMG_W && white_block_num < MAX_WB_NUM; )
        {
            // 如果是白色，说明找到起点
            if(IMG[line][i] > binary_threshold || zebra_mask[line][i] ||
               (target_mask[line][i] & target_bits))
            {
                wb_start[white_block_num] = i;

                // 内层循环：找白块终点
                do 
                {
                    i++;
                }
                while(i < IMG_W &&
                      (IMG[line][i] > binary_threshold || zebra_mask[line][i] ||
                       (target_mask[line][i] & target_bits)));
                
                // 跳出内层循环时，i 已经指向黑色像素或右边界外，它的左侧才是白块终点
                wb_end[white_block_num] = i - 1;
                white_block_num++;
            }
            else
            {
                i++;
            }
        }

        // 单独处理第一行，这一行选择的白块是后续找联通白块的基础
        if(line == 0)
        {
            int base_block = 0; // 第一行白块下标
            if(white_block_num == 0)
            {
                // 如果第一行没有白块，则可以判定为出界
                return;
            }
            // 找最长的白块作为第一行白块
            int wb_width = wb_end[0] - wb_start[0]; // 最长白块宽度
            for(int i = 1; i < white_block_num; i++)
            {
                int temp = wb_end[i] - wb_start[i]; // 当前白块宽度
                if(temp > wb_width)
                {
                    wb_width = temp;
                    base_block = i;
                }
            }

            // 给第一行白块赋值
            edge_l[0].x = line;
            edge_l[0].y = wb_start[base_block];
            edge_num_l = 1;

            edge_r[0].x = line;
            edge_r[0].y = wb_end[base_block];
            edge_num_r = 1;
        }
        else
        {
            // 如果这一行没有白块，可能已经到头了，结束搜线
            if(white_block_num == 0)
            {
                break;
            }

            /*
            选择这一行白块的方法：由于图像白色区域是联通的，所以选择与上一行已选白块（边沿之间的部分）重叠覆盖的白块
            */

            int cover_length = 0; // 覆盖部分长度
            int cover_num = 0; // 覆盖白块段数
            static int cover_wb[MAX_WB_NUM] = {}; // 覆盖白块下标数组
            // 遍历当前行的白块，统计与上一行有覆盖的
            for(int i = 0; i < white_block_num; i++)
            {
                // 计算这一段白块的覆盖长度
                cover_length = MIN(wb_end[i], edge_r[edge_num_r - 1].y) - MAX(wb_start[i], edge_l[edge_num_l - 1].y) + 1;
                // 如果存在覆盖，则保存这段白块的下标
                if(cover_length > 0)
                {
                    cover_wb[cover_num] = i;
                    cover_num++;
                }
            }
            // 情况一：只有一个重叠白块，那这一行的边沿就用它
            if(cover_num == 1)
            {
                edge_l[edge_num_l].x = line;
                edge_l[edge_num_l].y = wb_start[cover_wb[0]];
                edge_num_l++;
                edge_r[edge_num_r].x = line;
                edge_r[edge_num_r].y = wb_end[cover_wb[0]];
                edge_num_r++;
            }
            // 情况二：没有重叠白块，说明已经找到头了，结束搜线
            else if(cover_num == 0)
            {
                break;
            }
            // 情况三：有多段重叠白块，需要取舍
            else
            {
                // 选择与上一行中点最近的重叠白块，避免总是偏向最左侧。
                int previous_mid = edge_l[edge_num_l - 1].y + edge_r[edge_num_r - 1].y;
                for(int i = 1; i < cover_num; i++)
                {
                    int current = cover_wb[i];
                    int selected = cover_wb[0];
                    if(abs(wb_start[current] + wb_end[current] - previous_mid) <
                       abs(wb_start[selected] + wb_end[selected] - previous_mid))
                    {
                        cover_wb[0] = current;
                    }
                }
                edge_l[edge_num_l].x = line;
                edge_l[edge_num_l].y = wb_start[cover_wb[0]];
                edge_num_l++;
                edge_r[edge_num_r].x = line;
                edge_r[edge_num_r].y = wb_end[cover_wb[0]];
                edge_num_r++;
            }
        }
    }
    
}

// 单侧横向外扩需要持续两行。只约束远端，放过贴环后恢复外沿的近场跳变。
static int search_far_branch_start(void)
{
    for(int row = TURN_HEIGHT + 1; row + 1 < edge_num_l; row++)
    {
        int anchor = row - 4;
        int width = edge_r[anchor].y - edge_l[anchor].y;
        if(width < 12) continue;

        int left = edge_l[anchor].y - edge_l[row].y;
        int right = edge_r[row].y - edge_r[anchor].y;
        int wide = MAX(18, width * 2 / 3);
        int drift = MAX(10, width / 2);
        if((left >= wide && abs(right) <= drift &&
            edge_l[anchor].y - edge_l[row + 1].y >= wide) ||
           (right >= wide && abs(left) <= drift &&
            edge_r[row + 1].y - edge_r[anchor].y >= wide))
            return row - 1;
    }
    return IMG_H;
}

// 整段使用同一个双边参考，把正常道宽投影到贴环段的可信对侧边界。
static int search_target_outer_edges(void)
{
    const int reference_span = 4;
    const int max_extension = TURN_HEIGHT / 2;
    const int near_count = MIN(edge_num_l, TURN_HEIGHT + 1);
    int first_ring = near_count;
    int last_ring = -1;
    for(int row = 0; row < near_count; row++)
    {
        int left = MAX(0, edge_l[row].y - IMG_W / 3);
        int right = MIN(IMG_W - 1, edge_r[row].y + IMG_W / 3);
        for(int col = left; col <= right; col++)
            if(target_mask[row][col] & TARGET_REPORT)
            {
                first_ring = MIN(first_ring, row);
                last_ring = row;
                break;
            }
    }
    if(last_ring < 0) return 0;

    for(int ref = last_ring + 1; ref + reference_span < near_count &&
        ref <= last_ring + 5; ref++)
    {
        int end = ref + reference_span;
        int width = edge_r[ref].y - edge_l[ref].y;
        int end_width = edge_r[end].y - edge_l[end].y;
        int taper = end_width - width;
        if(width < IMG_W / 4 || taper < -2 * reference_span || taper > 0) continue;

        bool stable = true;
        for(int row = ref; row <= end; row++)
        {
            int dl = (edge_l[end].y - edge_l[ref].y) * (row - ref) / reference_span;
            int dr = (edge_r[end].y - edge_r[ref].y) * (row - ref) / reference_span;
            if(abs(edge_l[row].y - edge_l[ref].y - dl) > 3 ||
               abs(edge_r[row].y - edge_r[ref].y - dr) > 3)
                stable = false;
        }
        if(!stable || ref - MAX(0, first_ring - 2) > max_extension) continue;

        for(int side = 0; side < 2; side++)
        {
            ImagePoint *edge = side == 0 ? edge_l : edge_r;
            const ImagePoint *other = side == 0 ? edge_r : edge_l;
            int direction = side == 0 ? -1 : 1;
            int repaired[TURN_HEIGHT + 1];
            int begin = ref;
            int supported = 0;
            int changed = 0;
            for(int row = ref - 1; row >= MAX(0, ref - max_extension); row--)
            {
                int projected_other = other[ref].y +
                    (other[end].y - other[ref].y) * (row - ref) / reference_span;
                if(abs(other[row].y - projected_other) > 6) break;

                int projected_width = width + taper * (row - ref) / reference_span;
                int expected = other[row].y + direction * projected_width;
                int missing = direction * (expected - edge[row].y);
                if(missing < -8 || expected < 2 || expected >= IMG_W - 2) break;

                int outer = edge[row].y;
                bool observed_outer = false;
                if(missing >= 8)
                {
                    outer = expected;
                    for(int offset = 0; offset <= 6; offset++)
                    {
                        int low = expected - offset, high = expected + offset;
                        if(low > 0 && low < IMG_W - 1 &&
                           IMG[row][low] > binary_threshold &&
                           IMG[row][low + direction] <= binary_threshold)
                        {
                            outer = low;
                            observed_outer = true;
                            break;
                        }
                        if(high > 0 && high < IMG_W - 1 &&
                           IMG[row][high] > binary_threshold &&
                           IMG[row][high + direction] <= binary_threshold)
                        {
                            outer = high;
                            observed_outer = true;
                            break;
                        }
                    }
                }
                int next = row + 1 == ref ? edge[ref].y : repaired[row + 1];
                if(abs(outer - next) > 8) break;
                repaired[row] = outer;
                if(outer != edge[row].y) changed++;
                if(observed_outer) supported++;
                begin = row;
            }

            // 仅提交整段连续结果，防止几行局部补丁产生新的宽度台阶。
            if(begin > first_ring || ref - begin < 3 || changed < 3 ||
               supported * 2 < changed)
                continue;

            int applied = 0;
            for(int row = begin; row < ref; row++)
            {
                if(edge[row].y == repaired[row]) continue;
                edge[row].y = repaired[row];
                applied++;
            }
            return applied;
        }
    }
    return 0;
}

static bool search_branch_mid(void)
{
    const int span = 3;
    for(int row = 2 * span; row + span - 1 < mid_point_num; row++)
    {
        int anchor = row - span;
        int width = edge_r[anchor].y - edge_l[anchor].y;
        int older_width = edge_r[anchor - span].y - edge_l[anchor - span].y;
        if(width < 12 || abs(width - older_width) > MAX(4, width / 6)) continue;

        int left = edge_l[anchor].y - edge_l[row].y;
        int right = edge_r[row].y - edge_r[anchor].y;
        int expansion = MAX(8, width / 3);
        int tolerance = MAX(3, width / 10);
        bool left_branch = left >= expansion && abs(right) <= tolerance;
        bool right_branch = right >= expansion && abs(left) <= tolerance;
        if(!left_branch && !right_branch) continue;

        // 确认横向扩张持续存在，再用对侧连续边界和分叉前道宽重建。
        int confirm = row + span - 1;
        int moved = left_branch ? edge_l[anchor].y - edge_l[confirm].y
                                : edge_r[confirm].y - edge_r[anchor].y;
        int stable = left_branch ? edge_r[confirm].y - edge_r[anchor].y
                                 : edge_l[confirm].y - edge_l[anchor].y;
        if(moved < expansion || abs(stable) > tolerance) continue;

        int count = anchor + 1;
        const ImagePoint *edge = left_branch ? edge_r : edge_l;
        for(; count < mid_point_num; count++)
        {
            int shift = abs(edge[count].y - edge[count - 1].y);
            if(shift > tolerance) break;
            int col = edge[count].y + (left_branch ? -width / 2 : width / 2);
            if(col <= edge_l[count].y || col >= edge_r[count].y ||
               abs(col - mid_points[count - 1].y) > tolerance || !IS_WHITE(count, col))
                break;
            mid_points[count].y = col;
        }
        mid_point_num = count;
        return true;
    }
    return false;
}

static void finish_target_near_path(bool allow_reuse)
{
    int count = 0;
    while(count < mid_point_num && mid_points[count].x <= TURN_HEIGHT) count++;

    if(allow_reuse && target_near_candidate && count < TARGET_MIN_NEAR_ROWS &&
       target_previous_count >= TARGET_MIN_NEAR_ROWS && target_reuse_frames < 2 &&
       (count == 0 || abs(mid_points[0].y - target_previous_near[0].y) <= 8))
    {
        memcpy(mid_points, target_previous_near, target_previous_count * sizeof(ImagePoint));
        mid_point_num = target_previous_count;
        target_reuse_frames++;
        target_path_reused = true;
        return;
    }

    // 只记连续、从车头起始的近段。本帧回退路径永远不会写入缓存。
    target_previous_count = 0;
    target_reuse_frames = 0;
    if(count < TARGET_MIN_NEAR_ROWS || mid_points[0].x > 2) return;
    for(int i = 1; i < count; i++)
        if(mid_points[i].x - mid_points[i - 1].x > 2 ||
           abs(mid_points[i].y - mid_points[i - 1].y) > 6)
            return;
    count = MIN(count, TURN_HEIGHT + 1);
    memcpy(target_previous_near, mid_points, count * sizeof(ImagePoint));
    target_previous_count = count;
}

/**
 * @brief 图像处理主函数。
 */
void Search()
{
    variable_init();
    image_use_lane_geometry = false;
    image_special_path = false;
    image_obstacle_path = false;
    image_obstacle_ahead = false;
    image_obstacle_near_side = 0;
    image_obstacle_corridor = {};
    search_near_valid = false;
    target_detected = target_repair_applied = target_near_candidate = false;
    target_center_row = -1;
    target_approach_row = -1;
    target_path_reused = branch_path_rebuilt = false;
    memset(target_mask, 0, sizeof(target_mask));
    prepare_element_binary();
    search_zebra_mask();
    search_lane_edges(0);
    // Read physical edges before any element can replace them with fitted points.
    image_near_left_edge = obstacle_free_edge_at_near_row(edge_l, edge_num_l, 1);
    image_near_right_edge = obstacle_free_edge_at_near_row(edge_r, edge_num_r, -1);
    int far_cutoff = search_far_branch_start();
#ifdef IMAGE_RING_DIAGNOSTICS
    target_gate_rejections = 0;
    raw_edge_count = edge_num_l;
    memcpy(raw_edge_l, edge_l, raw_edge_count * sizeof(ImagePoint));
    memcpy(raw_edge_r, edge_r, raw_edge_count * sizeof(ImagePoint));
#endif
    bool report_mask_present = search_target_mask();
    int raw_count = MIN(edge_num_l, TURN_HEIGHT + 1);
    int raw_width[TURN_HEIGHT + 1];
    if(target_repair_applied)
        for(int row = 0; row < raw_count; row++)
            raw_width[row] = edge_r[row].y - edge_l[row].y;

    if(report_mask_present)
    {
        // 用基线白块规则确认标志，之后重搜控制用边线。
        search_lane_edges(TARGET_REPORT);
        int first = -1;
        for(int row = 0; row <= edge_num_l; row++)
        {
            bool ring_row = false;
            if(row < edge_num_l)
            {
                for(int col = edge_l[row].y; col <= edge_r[row].y; col++)
                {
                    const uint8_t mask = target_mask[row][col];
                    if(mask & TARGET_REPORT) target_detected = true;
                    if(mask & TARGET_BRAKE)
                    {
                        ring_row = true;
                        break;
                    }
                }
            }
            if(ring_row)
            {
                if(first < 0) first = row;
            }
            else if(first >= 0)
            {
                if(row - first >= 3)
                {
                    target_center_row = (first + row - 1) / 2;
                    break;
                }
                first = -1;
            }
        }
        search_lane_edges(target_repair_applied ? TARGET_REPAIR : 0);
    }
    else if(target_repair_applied)
    {
        search_lane_edges(TARGET_REPAIR);
    }
#ifdef IMAGE_RING_DIAGNOSTICS
    target_report_candidate = report_mask_present;
    target_report_seen = target_detected;
#endif
    if(target_repair_applied)
    {
        int count = MIN(edge_num_l, TURN_HEIGHT + 1);
        bool improved = false;
        for(int row = 0; row < count; row++)
        {
            if(row < raw_count && edge_r[row].y - edge_l[row].y <= raw_width[row]) continue;
            for(int col = edge_l[row].y; col <= edge_r[row].y; col++)
                if(target_mask[row][col] & TARGET_REPAIR) improved = true;
            if(improved) break;
        }
        if(count < raw_count || !improved)
        {
            target_repair_applied = reject_target_repair(TARGET_GATE_NO_GAIN);
            for(int row = 0; row < IMG_H; row++)
                for(int col = 0; col < IMG_W; col++)
                    target_mask[row][col] &= ~TARGET_REPAIR;
            search_lane_edges(0);
        }
    }

    // 补线掩膜沿用原规则。终点识别另外要求赛道内有成组条纹，
    // 且条纹带在连续三行均占据足够宽度。
    int stripe_rows = 0;
    for(int i = 0; i < MIN(edge_num_l, edge_num_r); i++)
    {
        const int row = edge_l[i].x;
        const int left = edge_l[i].y;
        const int right = edge_r[i].y;
        const int width = right - left + 1;
        int stripes = 0, first = right, last = left, pixels = 0;
        bool inside_stripe = false;
        for(int col = left; col <= right; col++)
        {
            if(!zebra_mask[row][col])
            {
                inside_stripe = false;
                continue;
            }
            zebra_detected = true;
            if(!inside_stripe) stripes++;
            inside_stripe = true;
            first = MIN(first, col);
            last = col;
            pixels++;
        }
        if(width >= 18 && stripes >= 3 &&
           (last - first + 1) * 100 >= width * 45 && pixels * 100 >= width * 12)
        {
            stripe_rows++;
            if(stripe_rows == 3 && zebra_nearest_row < 0) zebra_nearest_row = row - 2;
        }
        else
        {
            stripe_rows = 0;
        }
    }

    if(target_detected)
        target_confirm_frames = MIN(target_confirm_frames + 1, TARGET_CONFIRM_FRAMES);
    else
        target_confirm_frames = 0;
    target_detected = target_confirm_frames >= TARGET_CONFIRM_FRAMES;
    if(target_center_row >= 0)
        target_brake_confirm_frames = MIN(target_brake_confirm_frames + 1, TARGET_BRAKE_CONFIRM_FRAMES);
    else
        target_brake_confirm_frames = 0;

    int outer_repairs = target_detected ? search_target_outer_edges() : 0;
    if(outer_repairs > 0) target_repair_applied = true;
    far_cutoff = MIN(far_cutoff, search_far_branch_start());
#ifdef IMAGE_RING_DIAGNOSTICS
    outer_edge_repairs = outer_repairs;
    ring_obstacle_rejections = 0;
    obstacle_candidate_side = obstacle_candidate_lower = obstacle_candidate_upper = -1;
    obstacle_sweep_first = obstacle_sweep_last = -1;
    far_branch_cutoff = far_cutoff == IMG_H ? -1 : far_cutoff;
    prefit_edge_count = edge_num_l;
    memcpy(prefit_edge_l, edge_l, prefit_edge_count * sizeof(ImagePoint));
    memcpy(prefit_edge_r, edge_r, prefit_edge_count * sizeof(ImagePoint));
#endif

    // 赛道中线计算
    // 先按原方法计算中线；没有确认弯道时，保留该结果。

    mid_point_num = MIN(edge_num_l, MAX_MID_POINT_NUM);
    for(int i = 0; i < mid_point_num; i++)
    {
        mid_points[i].x = edge_l[i].x;
        mid_points[i].y = (edge_l[i].y + edge_r[i].y) / 2;
    }
    bool obstacle_path = zebra_nearest_row < 0 && !zebra_detected && search_obstacle_mid();
    bool crossroad_path = !obstacle_path && search_crossroad_mid();
    bool special_path = obstacle_path || crossroad_path;
    image_special_path = special_path || target_detected || zebra_nearest_row >= 0;
    image_obstacle_path = obstacle_path && !target_detected && zebra_nearest_row < 0;
    if(!image_obstacle_path)
    {
        image_obstacle_near_side = 0;
        image_obstacle_corridor = {};
    }
    image_obstacle_ahead = image_obstacle_path ||
        (!image_special_path && !zebra_detected && search_obstacle_approach());
    if(!special_path && far_cutoff < mid_point_num) mid_point_num = far_cutoff;
    // 普通连续弯道（S 弯）直穿走廊优先于近端单边出口裁切，避免宽近场贴边把可直穿 S 弯截断；
    // 仍严格排除障碍、十字、靶环、斑马线及中近段横臂截断。
    bool scurve_straight = false;
#ifdef IMAGE_RING_DIAGNOSTICS
    scurve_straight_applied = false;
    scurve_line_y0 = -1.0f;
    scurve_line_slope = 0.0f;
    scurve_margin_ratio = 0.0f;
#endif
    if(!image_special_path && !target_repair_applied && !zebra_detected &&
       outer_repairs == 0 && far_cutoff >= 80)
    {
        scurve_straight = search_scurve_straight_mid();
    }
    // 已确认靶环时，近端的宽度恢复交给环区修复；远场仍使用独立截断。
    const bool near_exit = !scurve_straight && !image_special_path && !target_repair_applied &&
                           !zebra_detected && search_near_exit(far_cutoff);
    search_near_valid = near_exit;
    branch_path_rebuilt = !scurve_straight && !near_exit && !special_path &&
                          !target_detected && search_branch_mid();
#ifdef IMAGE_RING_DIAGNOSTICS
    if(scurve_straight) scurve_straight_applied = true;
    path_fit_source = obstacle_path ? "obstacle" : crossroad_path ? "crossroad" :
                      scurve_straight ? "scurve_straight" :
                      near_exit ? "near_exit" : branch_path_rebuilt ? "branch" : "row_mid";
#endif
    if(!scurve_straight && !near_exit && !special_path && !branch_path_rebuilt)
    {
        // 整段修复已经建立连续的双边通道，直接使用其逐行中点。
        if(outer_repairs == 0) search_near_valid = search_near_mid();
#ifdef IMAGE_RING_DIAGNOSTICS
        if(search_near_valid) path_fit_source = "near";
#endif
        if(far_cutoff == IMG_H && outer_repairs == 0)
        {
            search_curve_mid();
        }
        else
        {
            // 按列延伸会重新进入已被排除的横向白区。
            int count = 0;
            while(count < mid_point_num && mid_points[count].x < far_cutoff) count++;
            mid_point_num = count;
#ifdef IMAGE_RING_DIAGNOSTICS
            path_fit_source = outer_repairs > 0 ? "ring_outer_span" :
                              search_near_valid ? "near_far_cutoff" : "row_far_cutoff";
#endif
        }
    }
    finish_target_near_path(!scurve_straight && !near_exit && !special_path && !zebra_detected && !branch_path_rebuilt && far_cutoff == IMG_H);
    image_use_lane_geometry = !special_path && !branch_path_rebuilt &&
        (scurve_straight || far_cutoff == IMG_H) && !target_detected && !target_repair_applied &&
        !target_path_reused && !zebra_detected;
    if(!special_path && !branch_path_rebuilt) find_target_approach();
    else target_preview_last_row = target_preview_last_col = -1;
#ifdef IMAGE_RING_DIAGNOSTICS
    if(target_path_reused) path_fit_source = "history";
#endif
}

/**
 * @brief 障碍块补线：在直道对侧边界平直的前提下，检测单侧边沿的局部内凹缺口并重构中线。
 * @note 以一侧边沿向外的台阶作为障碍块外沿，沿内角平滑过渡绕过障碍，
 *       校验白色区域连通性后输出新边界与中线。
 */
// 初步发现单侧连续收窄，只通知控制器减速，仍由几何校验决定是否补线。
static bool search_obstacle_approach(void)
{
    const int count = MIN(MIN(edge_num_l, edge_num_r), 79);
    for(int side = 0; side < 2; side++)
    {
        const ImagePoint *edge = side == 0 ? edge_l : edge_r;
        const ImagePoint *other = side == 0 ? edge_r : edge_l;
        const int inward = side == 0 ? 1 : -1;
        for(int row = 9; row + 5 < count; row++)
        {
            const int before = row - 5;
            if(edge_l[before].y <= 0 || edge_r[before].y >= IMG_W - 1 ||
               edge_r[row].y - edge_l[row].y < 12 ||
               inward * (edge[row].y - edge[before].y) < 7 ||
               inward * (edge[row + 3].y - edge[before].y) < 6 ||
               abs(other[row + 3].y - other[before].y) > 4) continue;
            const int end = MIN(count - 1, row + 22);
            for(int j = row + 4; j <= end; j++)
            {
                if(abs(other[j].y - other[before].y) > MAX(5, (j - before) / 3)) break;
                if(inward * (edge[j].y - edge[before].y) <= 3) return true;
            }
        }
    }
    return false;
}

static int obstacle_face_room_at_row(const ImagePoint &face, const ImagePoint &other,
                                    int row, int outward)
{
    const int width = outward * (face.y - other.y);
    if(face.x != row || other.x != row || width < 8 ||
       face.y <= 0 || face.y >= IMG_W - 1 || other.y <= 0 || other.y >= IMG_W - 1 ||
       IMG[row][other.y - outward] > binary_threshold) return -1;

    const int left = MIN(face.y, other.y), right = MAX(face.y, other.y);
    for(int col = left; col <= right; col++)
        if(IMG[row][col] <= binary_threshold || zebra_mask[row][col] || target_mask[row][col])
            return -1;

    const int room = 100 * outward * (face.y - IMAGE_CENTER_X) / width;
    return MAX(0, MIN(100, room));
}

static int supported_obstacle_center(const ImagePoint *edge, const ImagePoint *other,
                                     const ImagePoint *middle, int lower, int upper, int landing,
                                     float slope, int outward, int &face_room_pct)
{
    face_room_pct = -1;
    int sum = 0, rows = 0, min_room = 100;
    const int end_margin = upper - lower >= 6 ? 1 : 0;
    for(int row = lower + end_margin; row <= upper - end_margin; row++)
    {
        // 只看原赛道内、贴着内凹边沿的黑面。正常赛道外部的黑区不算障碍。
        const int edge_col = edge[row].y;
        const float normal = edge[landing].y + slope * (row - landing);
        bool dark_face = outward * (normal - edge_col) >= 4.0f;
        for(int offset = 1; dark_face && offset <= 3; offset++)
        {
            const int col = edge_col + outward * offset;
            dark_face = col >= 0 && col < IMG_W && IMG[row][col] <= binary_threshold &&
                        !zebra_mask[row][col] &&
                        !(target_mask[row][col] & (TARGET_REPORT | TARGET_REPAIR | TARGET_BRAKE));
        }
        if(dark_face && abs(middle[row].y - edge_col) >= 6)
        {
            sum += middle[row].y;
            const int room = obstacle_face_room_at_row(edge[row], other[row], row, outward);
            min_room = MIN(min_room, room);
            if(++rows == 5) break;
        }
        else
        {
            if(rows >= 3) break;
            sum = rows = 0;
            min_room = 100;
        }
    }
    if(rows < 3) return -1;
    face_room_pct = min_room;
    return sum / rows;
}

static int obstacle_free_edge_at_near_row(const ImagePoint *other, int count, int outward)
{
    const int near_row = 8;
    if(count <= near_row + 2) return -1;
    const int near_col = other[near_row].y;
    for(int row = near_row - 2; row <= near_row + 2; row++)
    {
        const int col = other[row].y;
        if(other[row].x != row || col <= 0 || col >= IMG_W - 1 ||
           abs(col - near_col) > 4 || !IS_WHITE(row, col) || IS_WHITE(row, col - outward))
            return -1;
    }
    return near_col;
}

static bool search_obstacle_mid(void)
{
    int count = MIN(IMG_H, MIN(edge_num_l, edge_num_r));
    if(count < 12) return false;
    for(int side = 0; side < 2; side++)
    {
        const ImagePoint *edge = side == 0 ? edge_l : edge_r;
        const ImagePoint *other = side == 0 ? edge_r : edge_l;
        int outward = side == 0 ? -1 : 1;  // 向外方向符号：左侧为 -1，右侧为 +1
        for(int release = 3; release + 5 < count; release++)
        {
            // 远侧内角之后，边沿以向外台阶回到正常赛道。
            if(outward * (edge[release].y - edge[release - 1].y) < 3) continue;
            int landing = release;
            while(landing + 6 < count && landing < release + 3 &&
                  outward * (edge[landing + 1].y - edge[landing].y) > 0) landing++;
            int fit_end = landing + 5;
            float slope = (edge[fit_end].y - edge[landing].y) / 5.0f;
            if(outward * slope > 0.2f || outward * slope < -2.0f) continue;
            bool stable = true;
            for(int j = landing; j <= fit_end; j++)
            {
                float predicted = edge[landing].y + slope * (j - landing);
                if(fabsf(edge[j].y - predicted) > 2 ||
                   edge[j].y <= 0 || edge[j].y >= IMG_W - 1) stable = false;
            }
            if(!stable) continue;
            int upper = release - 1, lower = upper;
            while(lower > 0)
            {
                float normal = edge[landing].y + slope * (lower - 1 - landing);
                if(outward * (normal - edge[lower - 1].y) < 3) break;
                lower--;
            }
            for(int j = MAX(1, lower); j < upper; j++)
                if(outward * (edge[j - 1].y - edge[j].y) >= 5) { lower = j; break; }
            if(lower > 0)
                while(lower < upper && outward * (edge[lower - 1].y - edge[lower].y) < 3) lower++;
            if(upper - lower < 2 || upper - lower > IMG_H * 3 / 4) continue;
            float near_normal = edge[landing].y + slope * (lower - landing);
            if(outward * (near_normal - edge[lower].y) < 5) continue;
            if(lower > 0 && outward * (edge[lower - 1].y - edge[lower].y) < 3) continue;
            int begin = MAX(0, lower - 8), end = fit_end;
            float other_slope = (float)(other[end].y - other[begin].y) / (end - begin);
            if(outward * other_slope < 0 || outward * other_slope > 2) continue;
            for(int j = begin; j <= end; j++)
            {
                float expected = other[begin].y + other_slope * (j - begin);
                if(other[j].y <= 0 || other[j].y >= IMG_W - 1 ||
                   fabsf(other[j].y - expected) > 3) stable = false;
            }
            if(!stable) continue;

            static int boundary[IMG_H];
            float clearance_weight[IMG_H];
            const int blend = MAX(12, IMG_H / 4);  // 障碍内界与正常边界的过渡平滑宽度
            int trim = upper - lower >= 8 ? 2 : 0;
            float inner_slope = (float)(edge[upper - trim].y - edge[lower + trim].y) /
                                (upper - lower - 2 * trim);
            float intercept = edge[lower].y;
            for(int j = lower; j <= upper; j++)
            {
                float value = edge[j].y - inner_slope * (j - lower);
                intercept = side == 0 ? MAX(intercept, value) : MIN(intercept, value);
            }
            for(int j = 0; j < count; j++)
            {
                float inner = intercept + inner_slope * (j - lower);
                // 障碍所在行保留完整避让宽度，前后都平滑接回原边沿。
                int distance = j < lower ? lower - j : MAX(0, j - upper);
                // 进障碍前提前建立横移，离开后按原范围回中。
                int transition = j < lower ? blend + 10 : blend;
                float t = MIN(1.0f, (float)distance / transition);
                float weight = 1 - t * t * (3 - 2 * t);
                clearance_weight[j] = weight;
                float value = edge[j].y + weight * (inner - edge[j].y);
                // 保持在实测白色区间内，含两端角点。
                int col = (int)floorf(value + 0.5f);
                boundary[j] = side == 0 ? MAX(edge[j].y, col) : MIN(edge[j].y, col);
            }
            static ImagePoint left[MAX_EDGE_POINT_NUM], right[MAX_EDGE_POINT_NUM];
            static ImagePoint middle[MAX_MID_POINT_NUM];
            int size = 0, limit = MIN(count, MIN(MAX_EDGE_POINT_NUM, MAX_MID_POINT_NUM));
            for(int j = 0; j < limit; j++)
            {
                int l = side == 0 ? boundary[j] : edge_l[j].y;
                int r = side == 1 ? boundary[j] : edge_r[j].y;
                int mid = (l + r) / 2;
                // 留出比几何中点更多的车身余量，窄通道内自动减小偏置。
                const int margin = (int)(clearance_weight[j] * MIN(10, MAX(0, r - l - 16) / 5) + 0.5f);
                mid += side == 0 ? margin : -margin;
                if(l < 0 || r >= IMG_W || r - l < 8 ||
                   !IS_WHITE(j, l) || !IS_WHITE(j, r) || !IS_WHITE(j, mid)) break;
                if(j > release && size > 0 &&
                   (abs(l - left[size - 1].y) > 3 || abs(r - right[size - 1].y) > 3)) break;
                bool white = true;
                if(size > 0)
                {
                    int old = middle[size - 1].y;
                    int steps = MAX(3, 3 * abs(mid - old));
                    for(int k = 0; k <= steps; k++)
                    {
                        float t = (float)k / steps;
                        int row = (int)floorf(j - 1 + t + 0.5f);
                        int col = (int)floorf(old + t * (mid - old) + 0.5f);
                        if(!IS_WHITE(row, col)) { white = false; break; }
                    }
                }
                if(!white) break;
                left[size].x = right[size].x = middle[size].x = j;
                left[size].y = l; right[size].y = r; middle[size].y = mid;
                size++;
            }
            if(size <= upper) continue;

            // 核对实际将被切掉的白带，包含内凹区前后的混合段。
            bool ring_wall = false;
#ifdef IMAGE_RING_DIAGNOSTICS
            obstacle_candidate_side = side;
            obstacle_candidate_lower = lower;
            obstacle_candidate_upper = upper;
            obstacle_sweep_first = obstacle_sweep_last = -1;
#endif
            for(int row = 0; row < size; row++)
            {
                int fitted = side == 0 ? left[row].y : right[row].y;
                if(fitted == edge[row].y) continue;
#ifdef IMAGE_RING_DIAGNOSTICS
                if(obstacle_sweep_first < 0) obstacle_sweep_first = row;
                obstacle_sweep_last = row;
#endif
                if(!target_detected || ring_wall) continue;
                int first = MAX(0, MIN(edge[row].y, fitted) - 2);
                int last = MIN(IMG_W - 1, MAX(edge[row].y, fitted) + 2);
                for(int col = first; col <= last; col++)
                    if(target_mask[row][col] & (TARGET_REPORT | TARGET_REPAIR))
                    {
                        ring_wall = true;
                        break;
                    }
            }
            if(ring_wall)
            {
#ifdef IMAGE_RING_DIAGNOSTICS
                ring_obstacle_rejections++;
#endif
                continue;
            }

            int face_room_pct;
            const int corridor_center = supported_obstacle_center(edge, other, middle, lower,
                                      upper, landing, slope, outward, face_room_pct);
            if(corridor_center >= 0)
            {
                image_obstacle_corridor.avoid_side = -outward;
                image_obstacle_corridor.entry_row = lower;
                image_obstacle_corridor.center = corridor_center;
                image_obstacle_corridor.face_room_pct = face_room_pct;
            }
            for(int j = 0; j < size; j++)
            {
                edge_l[j] = left[j]; edge_r[j] = right[j]; mid_points[j] = middle[j];
            }
            edge_num_l = edge_num_r = mid_point_num = size;
            if(lower <= 16 && upper >= 5) image_obstacle_near_side = side == 0 ? 1 : -1;
            return true;
        }
    }
    return false;
}

// 在水平交叉臂之前，寻找边沿向外跳变的起点。
static int search_cross_lower(const int *edge, int count, int direction)
{
    const int span = MAX(3, IMG_H / 32);  // 跳变检测窗口，按图像高度缩放
    const int jump = MAX(5, IMG_W / 32);  // 判定跳变的最小位移，按图像宽度缩放
    for(int i = 1; i + span + 1 < count; i++)
    {
        int change = direction * (edge[i + span] - edge[i]);
        if(change < jump || direction * (edge[i + 1] - edge[i]) < 3)
        {
            continue;
        }
        int before = MAX(0, i - span - 2);
        if(abs(edge[i] - edge[before]) > 2 * (i - before)) continue;
        // 排除跳变后立即反向的孤立明暗像素。
        if(direction * (edge[i + span + 1] - edge[i]) < jump)
        {
            continue;
        }
        return i;
    }
    return -1;
}

// 上角点位于向内跳变结束、出口边沿恢复之处。
static int search_cross_upper(const int *edge, int count, int begin, int direction)
{
    const int span = MAX(3, IMG_H / 32);  // 跳变检测窗口，按图像高度缩放
    const int jump = MAX(5, IMG_W / 32);  // 判定跳变的最小位移，按图像宽度缩放
    for(int i = MAX(span, begin); i + 2 < count; i++)
    {
        int change = direction * (edge[i] - edge[i - span]);
        int next = direction * (edge[i + 2] - edge[i]);
        if(change >= jump && next >= -2 && next <= 4 &&
           abs(edge[i + 1] - edge[i]) <= 3)
        {
            return i;
        }
    }
    return -1;
}

static int search_interp(ImagePoint a, ImagePoint b, int x)
{
    if(a.x == b.x)
    {
        return (a.y + b.y) / 2;
    }
    float t = (float)(x - a.x) / (float)(b.x - a.x);
    int y = (int)floorf(a.y + t * (b.y - a.y) + 0.5f);
    return y;
}

static bool search_save_crossroad(const int *row_l, const int *row_r, int row_num,
                                  ImagePoint left_low, ImagePoint left_up,
                                  ImagePoint right_low, ImagePoint right_up)
{
    static ImagePoint new_l[MAX_EDGE_POINT_NUM];
    static ImagePoint new_r[MAX_EDGE_POINT_NUM];
    static ImagePoint new_mid[MAX_MID_POINT_NUM];
    int limit = MIN(row_num, MIN(MAX_EDGE_POINT_NUM, MAX_MID_POINT_NUM));
    int new_num = 0;
    for(int line = 0; line < limit; line++)
    {
        int left = row_l[line];
        int right = row_r[line];
        if(line >= left_low.x && line <= left_up.x)
        {
            left = search_interp(left_low, left_up, line);
        }
        if(line >= right_low.x && line <= right_up.x)
        {
            right = search_interp(right_low, right_up, line);
        }
        int mid = (left + right) / 2;
        left = MAX(0, MIN(IMG_W - 1, left));
        right = MAX(0, MIN(IMG_W - 1, right));
        // 栅格化取整可能使点落在实测车道外一个像素。
        for(int n = 0; n < 3 && left < right && !IS_WHITE(line, left); n++) left++;
        for(int n = 0; n < 3 && right > left && !IS_WHITE(line, right); n++) right--;
        if(mid < 0 || mid >= IMG_W || right - left < MAX(6, IMG_W / 20) ||
           !IS_WHITE(line, left) || !IS_WHITE(line, right) || !IS_WHITE(line, mid))
        {
            if(line <= MAX(left_up.x, right_up.x)) return false;
            break;
        }
        // 出口之后不再跟随第二条岔路或远处的孤立白块。
        if(line > MAX(left_up.x, right_up.x) && new_num > 0 &&
           (abs(left - new_l[new_num - 1].y) > 3 ||
            abs(right - new_r[new_num - 1].y) > 3))
        {
            break;
        }
        new_l[new_num].x = new_r[new_num].x = new_mid[new_num].x = line;
        new_l[new_num].y = left;
        new_r[new_num].y = right;
        new_mid[new_num].y = mid;
        new_num++;
    }
    if(new_num < MIN(MAX_MID_POINT_NUM, MAX(8, IMG_H / 8))) return false;
    for(int i = 0; i < new_num; i++)
    {
        edge_l[i] = new_l[i];
        edge_r[i] = new_r[i];
        mid_points[i] = new_mid[i];
    }
    edge_num_l = edge_num_r = mid_point_num = new_num;
    return true;
}

/**
 * @brief 十字路口补线：连接左右两侧独立测得的上下角点，缺失的下角点用同侧出口切线外推。
 * @note 行号从底部向上递增；检测边沿向外的跳变确定上下角点，
 *       在宽阔白色区域内保持来向航向延伸，最终连接角点生成过十字的中线。
 */
static bool search_crossroad_mid(void)
{
    int count = MIN(IMG_H, MIN(edge_num_l, edge_num_r));
    if(count < 12) return false;
    static int row_l[IMG_H], row_r[IMG_H], smooth_l[IMG_H], smooth_r[IMG_H];
    for(int i = 0; i < count; i++)
    {
        row_l[i] = edge_l[i].y;
        row_r[i] = edge_r[i].y;
    }
    for(int i = 0; i < count; i++)
    {
        int a = MAX(0, i - 1), b = MIN(count - 1, i + 1);
        smooth_l[i] = search_median(row_l[a], row_l[i], row_l[b]);
        smooth_r[i] = search_median(row_r[a], row_r[i], row_r[b]);
    }
    int lower_l = search_cross_lower(smooth_l, count, -1);
    int lower_r = search_cross_lower(smooth_r, count, 1);
    const int margin = MAX(2, IMG_W / 80);  // 近边界裁切判定余量
    // 从十字内部起始时，后续加宽属于下一处特征，不能为车身下方的十字提供下角点。

    int first_up_l = search_cross_upper(smooth_l, count, 3, 1);
    int first_up_r = search_cross_upper(smooth_r, count, 3, -1);
    bool inside_l = row_l[0] <= margin && first_up_l >= 0 && (lower_l < 0 || first_up_l < lower_l);
    bool inside_r = row_r[0] >= IMG_W - 1 - margin && first_up_r >= 0 && (lower_r < 0 || first_up_r < lower_r);
    if(inside_l && (inside_r || lower_r < 0 || lower_r < first_up_l)) lower_l = -1;
    if(inside_r && (inside_l || lower_l < 0 || lower_l < first_up_r)) lower_r = -1;
    // 下角点缺失时，要求近端边界确实被图像裁切。
    if((lower_l < 0 && row_l[0] > margin) ||
       (lower_r < 0 && row_r[0] < IMG_W - 1 - margin))
    {
        return false;
    }
    if(lower_l >= 0 && lower_r >= 0 && abs(lower_l - lower_r) > IMG_H / 5)
    {
        return false;
    }

    int near_line = lower_l < 0 ? lower_r : (lower_r < 0 ? lower_l : MIN(lower_l, lower_r));
    near_line = MAX(0, near_line);
    float center = (row_l[near_line] + row_r[near_line]) * 0.5f;
    float slope = 0.0f;
    int base = MAX(0, near_line - MAX(6, IMG_H / 10));
    if(near_line > base && lower_l >= 0 && lower_r >= 0)
    {
        slope = ((row_l[near_line] + row_r[near_line]) -
                 (row_l[base] + row_r[base])) * 0.5f / (near_line - base);
    }
    // 在宽阔白色区域内保持来向航向；其横截面中点不是车道中心，不得选取上方的其他白块。
    int tracked = near_line;
    for(int line = near_line; line < IMG_H; line++)
    {
        int seed = (int)floorf(center + slope * (line - near_line) + 0.5f);
        if(seed < 0 || seed >= IMG_W || !IS_WHITE(line, seed)) break;
        int left = seed, right = seed;
        while(left > 0 && IS_WHITE(line, left - 1)) left--;
        while(right + 1 < IMG_W && IS_WHITE(line, right + 1)) right++;
        row_l[line] = left;
        row_r[line] = right;
        tracked = line + 1;
    }
    count = tracked;
    for(int i = 0; i < count; i++)
    {
        int a = MAX(0, i - 1), b = MIN(count - 1, i + 1);
        smooth_l[i] = search_median(row_l[a], row_l[i], row_l[b]);
        smooth_r[i] = search_median(row_r[a], row_r[i], row_r[b]);
    }
    int upper_l = search_cross_upper(smooth_l, count, MAX(0, lower_l) + 3, 1);
    int upper_r = search_cross_upper(smooth_r, count, MAX(0, lower_r) + 3, -1);
    if(upper_l < 0 || upper_r < 0 || abs(upper_l - upper_r) > IMG_H / 5)
    {
        return false;
    }
    // 两侧必须在重叠的交叉臂范围内同时向外展开。
    if(MAX(lower_l, lower_r) + 2 >= MIN(upper_l, upper_r)) return false;
    ImagePoint low_l, low_r, up_l, up_r;
    up_l.x = upper_l; up_l.y = row_l[upper_l];
    up_r.x = upper_r; up_r.y = row_r[upper_r];
    for(int side = 0; side < 2; side++)
    {
        const int *row = side == 0 ? row_l : row_r;
        int lower = side == 0 ? lower_l : lower_r;
        int upper = side == 0 ? upper_l : upper_r;
        ImagePoint &low = side == 0 ? low_l : low_r;
        if(lower >= 0)
        {
            low.x = lower; low.y = row[lower];
        }
        else
        {
            int end = MIN(count - 1, upper + MAX(4, IMG_H / 16));
            // 仅拟合局部出口段，避免远处的弯道或孤立白块干扰。
            while(end > upper + 2 && abs(row[end] - row[upper]) > 2 * (end - upper)) end--;
            float outward = (float)(row[end] - row[upper]) / (end - upper);
            if((side == 0 && outward < 0) || (side == 1 && outward > 0)) return false;
            low.x = 0;
            low.y = (int)floorf(row[upper] - outward * upper + 0.5f);
        }
    }
    return search_save_crossroad(row_l, row_r, count, low_l, up_l, low_r, up_r);
}

/**
 * @brief 近弯输出用原始灰度判白，避免靶环/斑马线掩码把黑色像素当作中线白区。
 */
static bool search_near_selected_white(int x, int y)
{
    return x >= 0 && x < IMG_H && y >= 0 && y < IMG_W && IMG[x][y] > binary_threshold;
}

/**
 * @brief 区分“底部单边裁切”和“真实近弯出口”。
 * @details 只在丢边段起始于画面底部区域时启用：
 *          1) 有标定半宽时，用可靠边沿 +/- half_width 预测直线延续中线；
 *             若三点拟合的边框端点 B 比该预测更靠边至少 near_margin 像素，
 *             说明 B 是边框跳变而非真实出口，拒绝三点拟合。
 *          2) 半宽预测越界（可见边沿+半宽已出画面）时，只有可见边沿在丢边段
 *             近似直线、且 B 仍明显越过原行中点时才拒绝。
 *          “底部区域”取画面高度的 1/4：更远的单边丢失仍按真实出口处理。
 *          所有判据左右镜像使用同一公式，不引入跨帧状态。
 */
static bool search_near_straight_clip(const bool *valid_l, const bool *valid_r,
                                      int row_num, int start, int end, int bx, int side,
                                      const float *half_width)
{
    // 丢边起始行不高于画面高度的 1/4，才视为近处透视/偏航裁切候选。
    const int bottom_rows = MAX(6, IMG_H / 4);
    // B 端点到半宽直线预测的最小横向差；约画面宽度的 1/20（160 宽时为 8）。
    const int near_margin = MAX(6, IMG_W / 20);
    // 无半宽预测时，可见边沿在丢边段内相对直线的最大允许偏差（约 3 像素）。
    const float edge_tol = MAX(2.0f, IMG_W / 53.0f);
    if(side < 0 || start < 0 || end < start || start > bottom_rows ||
       bx < start || bx > end)
    {
        return false;
    }

    const ImagePoint *other = side == 0 ? edge_r : edge_l;
    const bool *other_valid = side == 0 ? valid_r : valid_l;
    const bool *lost_valid = side == 0 ? valid_l : valid_r;
    // 可见边沿取 B 行附近的中值，抑制单行像素噪声；不跨越丢边段。
    int samples[5], sample_num = 0;
    for(int r = MAX(start, bx - 2); r <= MIN(MIN(end, row_num - 1), bx + 2); r++)
    {
        if(other_valid[r]) samples[sample_num++] = other[r].y;
    }
    if(sample_num < 3)
    {
        return false;
    }
    for(int i = 1; i < sample_num; i++)
    {
        int value = samples[i], j = i - 1;
        while(j >= 0 && samples[j] > value) { samples[j + 1] = samples[j]; j--; }
        samples[j + 1] = value;
    }
    int other_y = samples[sample_num / 2];
    int border = side == 0 ? 0 : IMG_W - 1;
    int line = bx;

    if(line >= 0 && line < IMG_H && half_width[line] >= 0.0f)
    {
        float predicted = side == 0 ? other_y - half_width[line]
                                    : other_y + half_width[line];
        if(predicted >= 0.0f && predicted <= (float)(IMG_W - 1))
        {
            float over = side == 0 ? predicted - (float)border
                                   : (float)border - predicted;
            if(over >= (float)near_margin)
            {
                return true;
            }
            // B 已贴在边框，且其上方几行恢复可靠双边、半宽预测仍在画面内：
            // 说明赛道并没有从边框“出口”，只是直线继续延伸，仍拒绝 B 拟合。
            if(over >= 0.0f)
            {
                int recovered = 0;
                for(int r = end + 1; r <= MIN(row_num - 1, end + 6); r++)
                {
                    if(!lost_valid[r] || !other_valid[r] || half_width[r] < 0.0f) break;
                    float next = side == 0 ? other[r].y - half_width[r]
                                           : other[r].y + half_width[r];
                    if(next < 0.0f || next > (float)(IMG_W - 1)) break;
                    recovered++;
                }
                if(recovered >= 3)
                {
                    return true;
                }
            }
            return false;
        }
    }

    // 半宽不可用或预测越界：要求 B 明显越过原行中点，且可见边沿近似直线，
    // 才认定该段是直线延伸而不是真实弯道的内切趋势。
    int original = (edge_l[bx].y + edge_r[bx].y) / 2;
    float over = side == 0 ? (float)original - (float)border
                           : (float)border - (float)original;
    if(over < (float)near_margin)
    {
        return false;
    }
    double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
    int fit_num = 0;
    for(int r = start; r <= end; r++)
    {
        if(!other_valid[r]) continue;
        sum_x += r;
        sum_y += other[r].y;
        sum_xx += (double)r * r;
        sum_xy += (double)r * other[r].y;
        fit_num++;
    }
    if(fit_num < 6)
    {
        return false;
    }
    double denominator = fit_num * sum_xx - sum_x * sum_x;
    if(fabs(denominator) < 0.001)
    {
        return false;
    }
    double slope = (fit_num * sum_xy - sum_x * sum_y) / denominator;
    double intercept = (sum_y - slope * sum_x) / fit_num;
    double max_error = 0;
    for(int r = start; r <= end; r++)
    {
        if(!other_valid[r]) continue;
        double error = fabs((double)other[r].y - (slope * r + intercept));
        if(error > max_error) max_error = error;
    }
    return max_error <= (double)edge_tol;
}

static bool fit_near_exit(int bx, int by, float guide)
{
    // A：第0行已选白段中点，不使用直道半宽外推。
    float ay = (edge_l[0].y + edge_r[0].y) * 0.5f;
    int ayi = (int)floorf(ay + 0.5f);
    if(ayi < 0 || ayi >= IMG_W || !search_near_selected_white(0, ayi))
    {
        return false;
    }

    // C：A、B 中间高度；半行高度用邻行白段边界线性插值，保持左右镜像对称。
    float cx = bx * 0.5f;
    int c0 = (int)floorf(cx);
    int c1 = (int)ceilf(cx);
    if(c0 < 0 || c1 >= MIN(edge_num_l, edge_num_r))
    {
        return false;
    }
    float lc = (edge_l[c0].y + edge_l[c1].y) * 0.5f;
    float rc = (edge_r[c0].y + edge_r[c1].y) * 0.5f;
    float cy = guide >= 0.0f ? guide : (lc + rc) * 0.5f;
    int c0y = (edge_l[c0].y + edge_r[c0].y) / 2;
    int c1y = (edge_l[c1].y + edge_r[c1].y) / 2;
    if(!search_near_selected_white(c0, c0y) || !search_near_selected_white(c1, c1y))
    {
        return false;
    }

    // C 在 A->B 弦上的无量纲位置 q=(C.y-A.y)/(B.y-A.y)。
    // q 落在 [0.25, 0.75] 时，二次曲线起末端朝向 B 的纵向增量同号，
    // 避免起点先向弯外摆；只把原始观测 C.y 投影到最近可行值，C.x 与 B 不变。
    float chord = (float)by - ay;
    if(fabsf(chord) < 1.0f)
    {
        return false;
    }
    float qlo = ay + chord * 0.25f;
    float qhi = ay + chord * 0.75f;
    if(qlo > qhi)
    {
        float swap = qlo;
        qlo = qhi;
        qhi = swap;
    }
    if(cy < qlo) cy = qlo;
    if(cy > qhi) cy = qhi;

    // x 坐标互异是必要条件；B 太短或三点退化时保持原有安全回退。
    if(bx < 8 || cx < 3.0f || (bx - cx) < 3.0f)
    {
        return false;
    }
    if(bx + 1 > MAX_MID_POINT_NUM)
    {
        return false;
    }

    // y = a*x*x + b*x + c；A.x=0，故 c=A.y，再代入 C、B 解 a、b。
    float c = ay;
    float dyc = cy - c;
    float dyb = (float)by - c;
    float den = cx * (float)bx * (cx - (float)bx);
    if(fabsf(den) < 0.001f)
    {
        return false;
    }
    float a = (dyc * (float)bx - dyb * cx) / den;
    float b = (dyc - a * cx * cx) / cx;

    static int curve_y[IMG_H];
    int count = 0;
    int direction = by > ay ? 1 : -1;
    curve_y[count++] = ayi;
    for(int x = 1; x <= bx; x++)
    {
        float y = a * (float)x * (float)x + b * (float)x + c;
        int yi = (int)floorf(y + 0.5f);
        if(yi < 0 || yi >= IMG_W || !search_near_selected_white(x, yi))
        {
            return false;
        }
        // 整数输出及相邻线段都必须在白区内，不能跨真实黑色边线。
        int previous = curve_y[count - 1];
        int dx = 1, dy = yi - previous;
        if(dy * direction < 0)
        {
            return false; // 浮点/取整误差不得造成朝向 B 的反向增量。
        }
        int steps = MAX(2, (int)ceilf(3.0f * sqrtf((float)(dx * dx + dy * dy))));
        for(int j = 1; j <= steps; j++)
        {
            float t = (float)j / steps;
            int sx = (int)floorf((float)(x - 1) + t * dx + 0.5f);
            int sy = (int)floorf((float)previous + t * dy + 0.5f);
            if(!search_near_selected_white(sx, sy))
            {
                return false;
            }
        }
        curve_y[count++] = yi;
    }
    // B 是三点插值端点，浮点误差超过半像素说明拟合退化。
    if(count != bx + 1 || curve_y[count - 1] != by)
    {
        return false;
    }

    mid_point_num = count;
    for(int i = 0; i < count; i++)
    {
        mid_points[i].x = i;
        mid_points[i].y = curve_y[i];
    }
    return true;
}

/**
 * @brief 近弯三点二次拟合：A=底部第一行已选白段中点，B=丢边侧边框连续白竖段中点，
 *        C=中间高度已选白段中点；三点均为插值点，拟合 y=a*x*x+b*x+c。
 * @return 拟合并通过白区/边界/容量检查时写 mid_points 并返回 true；否则返回 false，
 *         由调用方沿用原有半宽补偿。B 允许落在图像边框上，不向内缩。
 */
static bool search_near_three_point(const bool *valid_l, const bool *valid_r, int row_num,
                                    const float *half_width, bool &straight_clip)
{
    straight_clip = false;
    if(row_num < 8 || MAX_MID_POINT_NUM < 8)
    {
        return false;
    }

    // 找最长的单边连续丢边段；另一侧整段必须可靠，双边同丢不参与。
    int best_len = 0, best_s = 0, best_e = 0, best_side = -1;
    bool ambiguous = false;
    for(int side = 0; side < 2; side++)
    {
        const bool *valid = side == 0 ? valid_l : valid_r;
        const bool *other = side == 0 ? valid_r : valid_l;
        for(int i = 0; i < row_num; )
        {
            if(valid[i]) { i++; continue; }
            int s = i;
            while(i < row_num && !valid[i]) i++;
            int e = i - 1;
            int length = e - s + 1;
            if(length < 6)
            {
                continue; // 仅一两行偶然缺边不能触发拟合。
            }
            bool other_ok = true;
            for(int j = s; j <= e; j++)
            {
                if(!other[j]) { other_ok = false; break; }
            }
            if(!other_ok)
            {
                continue;
            }
            if(length > best_len)
            {
                best_len = length;
                best_s = s;
                best_e = e;
                best_side = side;
                ambiguous = false;
            }
            else if(length == best_len)
            {
                ambiguous = true; // 两侧等长时无法确定出口，交给安全回退。
            }
        }
    }
    // 底部短暂的另一侧裁切通常明显短于真实弯道出口，最长段优先；
    // 等长歧义或最长段太短时不硬凑。
    if(best_side < 0 || best_len < 6 || ambiguous)
    {
        return false;
    }

    // B：丢边侧边框上、当前已选赛道连续白竖段的可见中点。
    const ImagePoint *lost_edge = best_side == 0 ? edge_l : edge_r;
    int bx = (best_s + best_e) / 2;
    int by = best_side == 0 ? 0 : IMG_W - 1;
    bool touches = best_side == 0 ? (lost_edge[bx].y == 0) : (lost_edge[bx].y == IMG_W - 1);
    if(!touches || !search_near_selected_white(bx, by))
    {
        // 掩码可去掉一两行假恢复；若中点恰好落在那行黑像素上，吸附到段内最近的
        // 真实边框白行，仍保持 B 在边框上且属于已选赛道。
        int found = -1, found_dist = IMG_H + 1;
        for(int r = best_s; r <= best_e; r++)
        {
            bool touch = best_side == 0 ? (lost_edge[r].y == 0) : (lost_edge[r].y == IMG_W - 1);
            if(!touch || !search_near_selected_white(r, by))
            {
                continue;
            }
            int dist = abs(r - bx);
            if(dist < found_dist || (dist == found_dist && r < found))
            {
                found = r;
                found_dist = dist;
            }
        }
        if(found < 0)
        {
            return false;
        }
        bx = found;
    }

    // 底部单边裁切：若 B 只是边框跳变、可见边沿/半宽仍支持直线延伸，则不用
    // 三点曲线把中线拉向边框；由调用方沿用半宽补偿或原行中点。
    if(search_near_straight_clip(valid_l, valid_r, row_num, best_s, best_e,
                                 bx, best_side, half_width))
    {
        straight_clip = true;
        return false;
    }

    return fit_near_exit(bx, by, -1.0f);
}

static const float half_width[97] = {
        -1.0f, -1.0f, -1.0f, -1.0f, 69.0f, 68.0f, 68.0f, 67.0f, 67.0f, 66.5f,
        66.0f, 65.0f, 64.5f, 64.0f, 63.5f, 63.0f, 62.5f, 61.5f, 61.5f, 60.5f,
        59.5f, 59.5f, 58.5f, 58.0f, 57.5f, 57.0f, 56.5f, 56.0f, 55.0f, 54.5f,
        54.0f, 53.0f, 52.5f, 52.0f, 51.5f, 50.5f, 50.0f, 49.5f, 48.5f, 48.5f,
        47.5f, 47.0f, 46.5f, 46.0f, 45.0f, 44.5f, 44.0f, 43.0f, 42.5f, 42.5f,
        41.0f, 40.5f, 40.0f, 39.5f, 38.5f, 38.5f, 37.5f, 36.5f, 36.5f, 35.5f,
        35.0f, 34.5f, 33.5f, 33.0f, 32.0f, 32.0f, 31.0f, 30.0f, 30.0f, 29.5f,
        28.0f, 28.0f, 27.0f, 26.5f, 26.0f, 25.0f, 24.5f, 24.0f, 23.5f, 22.5f,
        22.0f, 22.0f, 20.5f, 20.0f, 19.5f, 18.5f, 18.5f, 17.5f, 17.0f, 16.5f,
        15.5f, 15.0f, 14.5f, 14.5f, 13.5f, 12.5f, 13.0f
    };

// Confirm a near side opening from the physical edge on the opposite side.
// Rows increase away from the car. A straight clipped lane lacks the
// sustained lateral displacement towards the opening tested below.
static bool search_near_exit(int far_cutoff)
{
    if(IMG_W != 160 || IMG_H != 97) return false;
    const int rows = MIN(edge_num_l, edge_num_r);
    for(int direction : {-1, 1})
    {
        const int border = direction < 0 ? 0 : IMG_W - 1;
        const ImagePoint *lost = direction < 0 ? edge_l : edge_r;
        const ImagePoint *seen = direction < 0 ? edge_r : edge_l;
        for(int row = 0; row < rows && row < IMG_H / 3; )
        {
            if(lost[row].y != border) { ++row; continue; }
            const int first = row;
            while(row < rows && lost[row].y == border) ++row;
            const int last = row - 1;
            if(last - first < IMG_H / 4) continue;
            const int exit_row = (first + last) / 2;
            if(exit_row >= far_cutoff) continue;
            const int late = (exit_row + last) / 2;
            if(direction * (seen[exit_row].y - seen[first].y) < IMG_W / 12 ||
               direction * (seen[late].y - seen[exit_row].y) < IMG_W / 20) continue;

            bool reliable = true;
            for(int r = first; r <= late; ++r)
                if(seen[r].y <= 0 || seen[r].y >= IMG_W - 1) reliable = false;
            if(!reliable) continue;
            const int guide_row = exit_row / 2;
            float guide = -1.0f;
            if(guide_row >= first && half_width[guide_row] > 0.0f)
                guide = seen[guide_row].y + direction * half_width[guide_row];
            if(fit_near_exit(exit_row, border, guide)) return true;
        }
    }
    return false;
}

/**
 * @brief 单边缺失时，用对应行的参考半宽估计引导点。
 * @note 参考图为 160x97，行号从底部向上；相机位置或 ROI 改变后必须重新标定。
 */
static bool search_near_mid(void)
{
    // -1 表示参考图该行被裁切，没有可靠半宽；不猜测、不向图像边框夹紧。
    if(IMG_W != 160 || IMG_H != 97)
    {
        return false; // 不将该标定表直接用于其他尺寸或裁剪方式。
    }
    int row_num = MIN(IMG_H, MIN(edge_num_l, edge_num_r));
    bool needed = false;
    for(int i = 0; i < row_num; i++)
    {
        if(edge_l[i].y == 0 || edge_r[i].y == IMG_W - 1)
        {
            needed = true;
            break;
        }
    }
    if(!needed)
    {
        return false; // 双边完整时，原中线保持不变。
    }

    // 记录进入近弯补偿前的原中线点数；门控回退时直接由左右边沿重建
    // 原行中点，避免为临时副本再占一份静态数组。
    int original_num = MIN(mid_point_num, MAX_MID_POINT_NUM);
    mid_point_num = 0;
    static int modes[MAX_MID_POINT_NUM];
    static bool valid_l[IMG_H], valid_r[IMG_H];
    for(int side = 0; side < 2; side++)
    {
        bool *valid = side == 0 ? valid_l : valid_r;
        for(int i = 0; i < row_num; i++)
            valid[i] = side == 0 ? edge_l[i].y > 0 : edge_r[i].y < IMG_W - 1;
        for(int i = 0; i < row_num; )
        {
            if(!valid[i]) { i++; continue; }
            int begin = i;
            while(i < row_num && valid[i]) i++;
            // 画面边缘一两行的暗点不算恢复的边沿。
            if(i - begin < 3 && begin > 0 && i < row_num)
                for(int j = begin; j < i; j++) valid[j] = false;
        }
    }
    // 用户确认的三点二次拟合：A=第0行白段中点，B=丢边侧边框白竖段中点，
    // C=中间高度白段中点。成功时直接输出，失败则沿用原有半宽补偿。
    bool straight_clip = false;
    if(search_near_three_point(valid_l, valid_r, row_num, half_width, straight_clip))
    {
        return true;
    }
    for(int i = 0; i < row_num && mid_point_num < MAX_MID_POINT_NUM; i++)
    {
        int line = edge_l[i].x;
        bool left_valid = valid_l[i];
        bool right_valid = valid_r[i];
        int mid = (edge_l[i].y + edge_r[i].y) / 2;
        if(!left_valid && !right_valid)
        {
            break; // 两侧都没有真实边界，不能确定引导线。
        }
        if(!left_valid || !right_valid)
        {
            if(line < 0 || line >= 97 || half_width[line] < 0)
            {
                if(mid_point_num > 0)
                {
                    // 底部裁切门控生效时，底部无参考宽度的几行不应截断后续
                    // 半宽补偿；丢弃底部过渡点后继续。
                    if(straight_clip && i <= MAX(6, IMG_H / 16))
                    {
                        mid_point_num = 0;
                        continue;
                    }
                    break;
                }
                continue; // 底部无参考值时，从第一条可标定行开始。
            }
            // 当前行所在缺边段至少连续三行；前后均检查，避免在段尾提前停止。
            int cover_num = 1;
            for(int direction = -1; direction <= 1; direction += 2)
            {
                for(int k = 1; k <= 2; k++)
                {
                    int j = i + direction * k;
                    if(j < 0 || j >= row_num || valid_l[j] != left_valid || valid_r[j] != right_valid)
                    {
                        break;
                    }
                    cover_num++;
                }
            }
            if(cover_num < 3)
            {
                // 底部裁切门控生效时，丢边段起点附近可能只有一两行过渡；
                // 丢弃尚未稳定的底部点，从连续缺边段开始半宽补偿。
                if(straight_clip && i <= MAX(6, IMG_H / 16))
                {
                    mid_point_num = 0;
                    continue;
                }
                break;
            }
            float estimate = left_valid ? edge_l[i].y + half_width[line] : edge_r[i].y - half_width[line];
            mid = (int)(estimate + 0.5f);
            if(estimate < 0 || estimate > IMG_W - 1)
            {
                break;
            }
        }
        int mode = left_valid && right_valid ? 0 : (left_valid ? 1 : 2);
        if(mid < 0 || mid >= IMG_W || !IS_WHITE(line, mid))
        {
            break;
        }
        // 检查相邻引导点的连接，不能从白色两点之间跨过黑区。
        bool valid = true;
        if(mid_point_num > 0)
        {
            int previous_x = mid_points[mid_point_num - 1].x;
            int previous_y = mid_points[mid_point_num - 1].y;
            int steps = 2 * MAX(abs(line - previous_x), abs(mid - previous_y));
            for(int j = 1; j <= steps; j++)
            {
                float t = (float)j / steps;
                int x = (int)(previous_x + t * (line - previous_x) + 0.5f);
                int y = (int)(previous_y + t * (mid - previous_y) + 0.5f);
                if(!IS_WHITE(x, y)) { valid = false; break; }
            }
        }
        if(!valid) { break; }
        mid_points[mid_point_num].x = line;
        mid_points[mid_point_num].y = mid;
        modes[mid_point_num] = mode;
        mid_point_num++;
    }
    // 底部裁切已拒绝侧边三点拟合，但半宽表在底部无效（或引导点过少）时，
    // 保留 Search() 原有的逐行中点，避免整段中线丢失；该回退只用于本门控。
    if(straight_clip && mid_point_num < MAX(6, row_num / 8))
    {
        // 原行中点在远端可能因白块选择跳变；只恢复连续、位于白区的前缀，
        // 避免把边框采样噪声重新带进中线。原中点等价于左右边沿均值。
        int restore_num = original_num;
        for(int i = 0; i < restore_num; i++)
        {
            mid_points[i].x = edge_l[i].x;
            mid_points[i].y = (edge_l[i].y + edge_r[i].y) / 2;
        }
        for(int i = 1; i < restore_num; i++)
        {
            int previous = mid_points[i - 1].y;
            int current = mid_points[i].y;
            if(!IS_WHITE(mid_points[i].x, current) ||
               abs(current - previous) > MAX(3, IMG_W / 64))
            {
                restore_num = i;
                break;
            }
        }
        // 原行中点也可能落在靶环/斑马线掩码内；近弯输出仍按原始灰度判白。
        for(int i = 0; i < restore_num; i++)
        {
            int row = mid_points[i].x, col = mid_points[i].y;
            if(!search_near_selected_white(row, col))
            {
                restore_num = i;
                break;
            }
            if(i == 0) continue;
            int previous_row = mid_points[i - 1].x;
            int previous_col = mid_points[i - 1].y;
            int steps = MAX(2, 3 * MAX(abs(row - previous_row), abs(col - previous_col)));
            bool blocked = false;
            for(int j = 1; j <= steps; j++)
            {
                float t = (float)j / steps;
                int x = (int)floorf(previous_row + t * (row - previous_row) + 0.5f);
                int y = (int)floorf(previous_col + t * (col - previous_col) + 0.5f);
                if(!search_near_selected_white(x, y))
                {
                    restore_num = i;
                    blocked = true;
                    break;
                }
            }
            if(blocked) break;
        }
        mid_point_num = restore_num;
        return true;
    }
    // 平滑像素噪声后，在两侧衔接各模式切换点；限制 Hermite 端点斜率可避免单边衰减造成的反向弯钩。
    static float smooth[MAX_MID_POINT_NUM];
    static int candidate[MAX_MID_POINT_NUM];
    for(int i = 0; i < mid_point_num; i++)
    {
        float sum = 0;
        int weights = 0;
        for(int j = MAX(0, i - 2); j <= MIN(mid_point_num - 1, i + 2); j++)
        {
            if(modes[j] != modes[i]) continue;
            int weight = 3 - abs(j - i);
            sum += weight * mid_points[j].y;
            weights += weight;
        }
        smooth[i] = sum / weights;
    }
    const int radius = 12;
    for(int i = 1; i < mid_point_num; i++)
    {
        if(modes[i] == modes[i - 1]) continue;
        int begin = MAX(0, i - radius), end = MIN(mid_point_num - 1, i + radius);
        // 拟合切线时不得跨越另一处模式切换。
        for(int j = i - 1; j > begin; j--)
            if(modes[j] != modes[j - 1]) { begin = j; break; }
        for(int j = i + 1; j < end; j++)
            if(modes[j] != modes[j - 1]) { end = j - 1; break; }
        if(end - begin < 4) continue;
        float a = smooth[begin], b = smooth[end];
        float span = (float)(end - begin), secant = (b - a) / span;
        int fit = MIN(3, MIN(i - begin, end - i));
        if(fit < 1) continue;
        float slope_a = (smooth[begin + fit] - a) / fit;
        float slope_b = (b - smooth[end - fit]) / fit;
        if(slope_a * secant <= 0) slope_a = 0;
        if(slope_b * secant <= 0) slope_b = 0;
        float bound = 3 * fabsf(secant);
        slope_a = MAX(-bound, MIN(bound, slope_a));
        slope_b = MAX(-bound, MIN(bound, slope_b));
        for(int j = begin; j <= end; j++)
        {
            float t = (j - begin) / span, t2 = t * t, t3 = t2 * t;
            smooth[j] = (2*t3 - 3*t2 + 1)*a + (t3 - 2*t2 + t)*span*slope_a +
                        (-2*t3 + 3*t2)*b + (t3 - t2)*span*slope_b;
        }
    }
    bool smooth_valid = true;
    for(int i = 0; i < mid_point_num && smooth_valid; i++)
    {
        candidate[i] = (int)floorf(smooth[i] + 0.5f);
        int row = mid_points[i].x, col = candidate[i];
        if(col < 0 || col >= IMG_W || !IS_WHITE(row, col)) { smooth_valid = false; break; }
        if(i == 0) continue;
        int previous = mid_points[i - 1].x;
        int steps = MAX(1, 3 * MAX(row - previous, abs(col - candidate[i - 1])));
        for(int j = 1; j <= steps; j++)
        {
            float t = (float)j / steps;
            int x = (int)floorf(previous + t * (row - previous) + 0.5f);
            int y = (int)floorf(candidate[i - 1] + t * (col - candidate[i - 1]) + 0.5f);
            if(!IS_WHITE(x, y)) { smooth_valid = false; break; }
        }
    }
    if(smooth_valid)
        for(int i = 0; i < mid_point_num; i++) mid_points[i].y = candidate[i];
    // 底部裁切门控下，半宽补偿在远端可能因边界跳到画面边缘而回摆；
    // 先用原始灰度复核点与连线，再截掉方向反转超过 2 像素的尾部，
    // 避免把边框/掩码噪声当成回弯。
    if(straight_clip && mid_point_num > 0)
    {
        int keep = mid_point_num;
        bool stop = false;
        for(int i = 0; i < mid_point_num && !stop; i++)
        {
            int row = mid_points[i].x, col = mid_points[i].y;
            if(!search_near_selected_white(row, col))
            {
                keep = i;
                break;
            }
            if(i == 0) continue;
            int previous_row = mid_points[i - 1].x;
            int previous_col = mid_points[i - 1].y;
            int steps = MAX(2, 3 * MAX(abs(row - previous_row), abs(col - previous_col)));
            for(int j = 1; j <= steps; j++)
            {
                float t = (float)j / steps;
                int x = (int)floorf(previous_row + t * (row - previous_row) + 0.5f);
                int y = (int)floorf(previous_col + t * (col - previous_col) + 0.5f);
                if(!search_near_selected_white(x, y))
                {
                    keep = i;
                    stop = true;
                    break;
                }
            }
        }
        mid_point_num = keep;
        int first = MIN(7, mid_point_num - 1);
        if(mid_point_num >= 8)
        {
            int forward = mid_points[first].y - mid_points[0].y;
            if(abs(forward) >= 2)
            {
                int sign = forward > 0 ? 1 : -1;
                int extreme = mid_points[0].y;
                int reversal_start = -1;
                for(int i = 1; i < mid_point_num; i++)
                {
                    int delta = mid_points[i].y - mid_points[i - 1].y;
                    // 单行横向变化超过 3 像素视为边沿跳变，保留其前连续段。
                    if(abs(delta) > MAX(3, IMG_W / 64))
                    {
                        mid_point_num = i;
                        break;
                    }
                    if(delta * sign < 0)
                    {
                        if(reversal_start < 0) reversal_start = i - 1;
                    }
                    else if(delta * sign > 0)
                    {
                        reversal_start = -1;
                    }
                    if((mid_points[i].y - extreme) * sign > 0)
                    {
                        extreme = mid_points[i].y;
                    }
                    else if(reversal_start >= 0 && (mid_points[i].y - extreme) * sign < -2)
                    {
                        mid_point_num = reversal_start + 1;
                        break;
                    }
                }
            }
        }
    }
    return true; // 已检查缺边，结果可以为空；不能再退回边框平均值。
}

// 搜线内部仍沿用原坐标：x 为从下向上的行号，y 为从左向右的列号。
struct SearchPoint
{
    float x;
    float y;
};

static uint8_t search_img[IMG_H][IMG_W]; // 与底部白块连通的赛道区域

/**
 * @brief 判断浮点坐标是否位于赛道内部。
 */
static bool search_white(float x, float y)
{
    if(x < 0 || x > IMG_H - 1 || y < 0 || y > IMG_W - 1)
    {
        return false;
    }
    return search_img[(int)(x + 0.5f)][(int)(y + 0.5f)] != 0;
}

static int search_median(int a, int b, int c)
{
    return a + b + c - MIN(a, MIN(b, c)) - MAX(a, MAX(b, c));
}

/**
 * @brief 保存边界点，容量不足时均匀抽取，避免远端边界被截掉。
 */
static void search_save_edge(ImagePoint *edge, int &edge_num, const SearchPoint *points, int point_num)
{
    edge_num = 0;
    int count = MIN(MAX_EDGE_POINT_NUM, point_num);
    for(int i = 0; i < count; i++)
    {
        int index = count > 1 ? i * (point_num - 1) / (count - 1) : 0;
        edge[edge_num].x = (int)(points[index].x + 0.5f);
        edge[edge_num].y = (int)(points[index].y + 0.5f);
        edge_num++;
    }
}

/**
 * @brief 计算三次 Bezier 曲线上的点或切向量。
 */
static SearchPoint search_curve(const SearchPoint *p, float t, bool tangent = false)
{
    float s = 1.0f - t;
    SearchPoint point;
    if(tangent)
    {
        point.x = 3 * s * s * (p[1].x - p[0].x) + 6 * s * t * (p[2].x - p[1].x) + 3 * t * t * (p[3].x - p[2].x);
        point.y = 3 * s * s * (p[1].y - p[0].y) + 6 * s * t * (p[2].y - p[1].y) + 3 * t * t * (p[3].y - p[2].y);
    }
    else
    {
        point.x = s * s * s * p[0].x + 3 * s * s * t * p[1].x + 3 * s * t * t * p[2].x + t * t * t * p[3].x;
        point.y = s * s * s * p[0].y + 3 * s * s * t * p[1].y + 3 * s * t * t * p[2].y + t * t * t * p[3].y;
    }
    return point;
}

/**
 * @brief 沿中线法向寻找两侧真实边界，得到横截面中点。
 */
static bool search_cross_mid(SearchPoint point, SearchPoint tangent, SearchPoint &mid, float &width)
{
    float length = sqrtf(tangent.x * tangent.x + tangent.y * tangent.y);
    if(length < 0.001f || !search_white(point.x, point.y))
    {
        return false;
    }
    SearchPoint normal = {-tangent.y / length, tangent.x / length};
    SearchPoint end[2];
    for(int i = 0; i < 2; i++)
    {
        float direction = i == 0 ? -1.0f : 1.0f;
        bool found = false;
        end[i] = point;
        for(float distance = 0.5f; distance < IMG_H + IMG_W; distance += 0.5f)
        {
            float x = point.x + direction * distance * normal.x;
            float y = point.y + direction * distance * normal.y;
            // 碰到图像边框不算找到真实边界。
            if(x < 0 || x > IMG_H - 1 || y < 0 || y > IMG_W - 1)
            {
                break;
            }
            if(!search_white(x, y))
            {
                found = true;
                break;
            }
            end[i].x = x;
            end[i].y = y;
        }
        if(!found)
        {
            return false;
        }
    }
    mid.x = (end[0].x + end[1].x) / 2;
    mid.y = (end[0].y + end[1].y) / 2;
    float dx = end[0].x - end[1].x;
    float dy = end[0].y - end[1].y;
    width = sqrtf(dx * dx + dy * dy);
    return width >= 2;
}

/**
 * @brief 检查相邻中线点之间的连线，防止跨过黑色区域。
 */
static bool search_segment(SearchPoint a, SearchPoint b)
{
    float dx = b.x - a.x;
    float dy = b.y - a.y;
    int steps = MAX(1, (int)ceilf(2 * sqrtf(dx * dx + dy * dy)));
    for(int i = 0; i <= steps; i++)
    {
        float t = (float)i / steps;
        if(!search_white(a.x + t * dx, a.y + t * dy))
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief 按路径距离输出中线；容量不足时增大间距，但不允许连线跨出赛道。
 */
static void search_save_mid(const SearchPoint *points, int point_num)
{
    mid_point_num = 0;
    if(point_num == 0 || MAX_MID_POINT_NUM <= 0)
    {
        return;
    }
    float length = 0;
    for(int i = 1; i < point_num; i++)
    {
        float dx = points[i].x - points[i - 1].x;
        float dy = points[i].y - points[i - 1].y;
        length += sqrtf(dx * dx + dy * dy);
    }
    int count = MIN(MAX_MID_POINT_NUM, MAX(1, (int)ceilf(length) + 1));
    int index = 1;
    float passed = 0;
    for(int i = 0; i < count; i++)
    {
        float target = count > 1 ? length * i / (count - 1) : 0;
        SearchPoint point = points[0];
        while(index < point_num)
        {
            float dx = points[index].x - points[index - 1].x;
            float dy = points[index].y - points[index - 1].y;
            float distance = sqrtf(dx * dx + dy * dy);
            if(passed + distance >= target && distance > 0.0001f)
            {
                float t = (target - passed) / distance;
                point.x = points[index - 1].x + t * dx;
                point.y = points[index - 1].y + t * dy;
                break;
            }
            passed += distance;
            index++;
        }
        if(index == point_num)
        {
            point = points[point_num - 1];
        }
        int x = (int)(point.x + 0.5f);
        int y = (int)(point.y + 0.5f);
        if(mid_point_num > 0 && mid_points[mid_point_num - 1].x == x && mid_points[mid_point_num - 1].y == y)
        {
            continue;
        }
        SearchPoint current = {(float)x, (float)y};
        if(mid_point_num > 0)
        {
            SearchPoint previous = {(float)mid_points[mid_point_num - 1].x, (float)mid_points[mid_point_num - 1].y};
            if(!search_segment(previous, current))
            {
                break; // 容量过小时宁可缩短有效中线，也不跨过黑色内弯。
            }
        }
        mid_points[mid_point_num].x = x;
        mid_points[mid_point_num].y = y;
        mid_point_num++;
    }
}

// ---------------------------------------------------------------------------
// 普通连续弯道（S 弯）直穿走廊可调参数（补充实拍连续弯道图后可按实测微调）
// ---------------------------------------------------------------------------
static const int SCURVE_MARGIN_PCT = 22;           // 每侧最小安全余量占当前行赛道宽度的百分比
static const int SCURVE_MARGIN_MIN_PX = 4;         // 每侧最小安全余量像素下限
static const int SCURVE_MIN_SPAN_ROWS = 46;        // 触发直穿所需的最少连续有效行数（覆盖近中远预瞄区）
static const int SCURVE_MIN_TRACK_WIDTH = 14;      // 单行参与直穿走廊的最小赛道宽度
static const int SCURVE_BOTTOM_CLIP_ROWS = 38;     // 允许底部因宽近场透视贴边的最大行号（仍要求其上方至少 30 行双边完整）
static const float SCURVE_MIN_EDGE_CURVE_PX = 3.5f;// 左右两条边沿各自相对首尾弦的最小弯曲偏离（排除单侧障碍）
static const float SCURVE_MIN_SLOPE_SWING = 0.25f; // 拐点两侧所需的最小斜率反向变化量
static const float SCURVE_MIN_DEV_PX = 2.0f;       // 原始中线在直穿直线两侧的最小偏离像素
static const float SCURVE_MIN_TOTAL_SWING = 5.0f;  // 原始中线相对直穿直线的峰谷总摆幅下限
static const float SCURVE_MAX_LINE_SLOPE = 0.85f;  // 允许直穿直线的最大斜率 |dy/dx|

// 检查 [0, fit_end] 内在给定单侧相对安全余量比例下是否存在贯通直线 y(r) = y0 + k * r。
// 对任意斜率 k，截距可行区间长度 U(k) - L(k) 关于 k 为凹函数，可用黄金分割搜索求全局最优。
static bool scurve_corridor_feasible(int fit_end, float margin_ratio,
                                     float &best_y0, float &best_k)
{
    auto eval_slope = [&](float k, float &out_y0) -> float {
        float low = -1e9f;
        float high = 1e9f;
        for(int r = 0; r <= fit_end; r++)
        {
            const float w = (float)(edge_r[r].y - edge_l[r].y);
            const float m = MAX((float)SCURVE_MARGIN_MIN_PX, w * margin_ratio);
            const float lo = (float)edge_l[r].y + m - k * (float)r;
            const float hi = (float)edge_r[r].y - m - k * (float)r;
            if(lo > low) low = lo;
            if(hi < high) high = hi;
        }
        out_y0 = 0.5f * (low + high);
        return high - low;
    };

    const float phi = 0.6180339887f;
    float a = -SCURVE_MAX_LINE_SLOPE;
    float b = SCURVE_MAX_LINE_SLOPE;
    float c = b - phi * (b - a);
    float d = a + phi * (b - a);
    float y0_c = 0.0f, y0_d = 0.0f;
    float fc = eval_slope(c, y0_c);
    float fd = eval_slope(d, y0_d);
    for(int iter = 0; iter < 24; iter++)
    {
        if(fc >= fd)
        {
            b = d;
            d = c;
            fd = fc;
            y0_d = y0_c;
            c = b - phi * (b - a);
            fc = eval_slope(c, y0_c);
        }
        else
        {
            a = c;
            c = d;
            fc = fd;
            y0_c = y0_d;
            d = a + phi * (b - a);
            fd = eval_slope(d, y0_d);
        }
    }
    const float k_mid = 0.5f * (a + b);
    float y0_mid = 0.0f;
    const float f_mid = eval_slope(k_mid, y0_mid);
    float f_best = f_mid;
    best_k = k_mid;
    best_y0 = y0_mid;
    if(fc > f_best)
    {
        f_best = fc;
        best_k = c;
        best_y0 = y0_c;
    }
    if(fd > f_best)
    {
        f_best = fd;
        best_k = d;
        best_y0 = y0_d;
    }
    return f_best >= 0.0f;
}

// 检验平滑中线在 [first_unclipped, fit_end] 内是否存在连续反向弯曲（斜率拐点），
// 以区分连续弯道（S 弯）与直道或单向弯道（直道和单弯的斜率无显著反向）。
static bool scurve_has_inflection(const float *sm_mid, int first_unclipped, int fit_end)
{
    const int win = 6;
    const int min_sep = 6;
    const int start = first_unclipped + win;
    const int stop = fit_end - win;
    if(stop - start < 2 * min_sep)
    {
        return false;
    }
    static float slopes[IMG_H];
    for(int r = start; r <= stop; r++)
    {
        slopes[r] = (sm_mid[r + win] - sm_mid[r - win]) / (float)(2 * win);
    }
    for(int p = start + min_sep; p <= stop - min_sep; p++)
    {
        float min_before = slopes[start], max_before = slopes[start];
        for(int r = start + 1; r <= p - min_sep; r++)
        {
            if(slopes[r] < min_before) min_before = slopes[r];
            if(slopes[r] > max_before) max_before = slopes[r];
        }
        float min_after = slopes[p + min_sep], max_after = slopes[p + min_sep];
        for(int r = p + min_sep + 1; r <= stop; r++)
        {
            if(slopes[r] < min_after) min_after = slopes[r];
            if(slopes[r] > max_after) max_after = slopes[r];
        }
        const bool peak = (slopes[p] - min_before >= SCURVE_MIN_SLOPE_SWING) &&
                          (slopes[p] - min_after >= SCURVE_MIN_SLOPE_SWING);
        const bool valley = (max_before - slopes[p] >= SCURVE_MIN_SLOPE_SWING) &&
                            (max_after - slopes[p] >= SCURVE_MIN_SLOPE_SWING);
        if(peak || valley)
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief 普通连续弯道（S 弯）直穿走廊直线拟合（方案 A）。
 * @note 仅在普通双边赛道上识别出连续反向弯曲（S 弯）且收缩安全余量后存在贯通直线时触发；
 *       在满足安全余量的前提下最大化透视归一化边距，逐像素校验原始白区连通后输出直线中线，
 *       不满足条件时保持原有中线与边界不变，交回原单边/弯道模块处理。
 */
static bool search_scurve_straight_mid(void)
{
    const int row_num = MIN(MAX_MID_POINT_NUM, MIN(IMG_H, MIN(edge_num_l, edge_num_r)));
    if(row_num < SCURVE_MIN_SPAN_ROWS)
    {
        return false;
    }

    int span_end = -1;
    int first_unclipped = -1;
    int stop_reason = 0; // 1=远端透视收窄, 2=突然外扩, 3=中远段贴边
    for(int r = 0; r < row_num; r++)
    {
        if(edge_l[r].x != r || edge_r[r].x != r) break;
        const int l = edge_l[r].y;
        const int ri = edge_r[r].y;
        const int w = ri - l;
        if(w < SCURVE_MIN_TRACK_WIDTH) { stop_reason = 1; break; }
        if(r >= 3)
        {
            const int prev_w = edge_r[r - 3].y - edge_l[r - 3].y;
            if(w - prev_w > MAX(24, prev_w * 2 / 3)) { stop_reason = 2; break; }
        }
        const bool clipped = (l <= 0 || ri >= IMG_W - 1);
        if(clipped)
        {
            if(r > SCURVE_BOTTOM_CLIP_ROWS || first_unclipped >= 0) { stop_reason = 3; break; }
        }
        else if(first_unclipped < 0)
        {
            first_unclipped = r;
        }
        span_end = r;
    }

    if(span_end < SCURVE_MIN_SPAN_ROWS - 1 || first_unclipped < 0 ||
       span_end - first_unclipped < 30)
    {
        return false;
    }

    static float smooth_l[IMG_H];
    static float smooth_r[IMG_H];
    static float raw_mid[IMG_H];
    static float sm_mid[IMG_H];
    for(int r = 0; r <= span_end; r++)
    {
        const int prev = MAX(0, r - 1);
        const int next = MIN(span_end, r + 1);
        const int sl = search_median(edge_l[prev].y, edge_l[r].y, edge_l[next].y);
        const int sr = search_median(edge_r[prev].y, edge_r[r].y, edge_r[next].y);
        smooth_l[r] = (float)sl;
        smooth_r[r] = (float)sr;
        raw_mid[r] = 0.5f * (float)(sl + sr);
    }
    for(int r = first_unclipped; r <= span_end; r++)
    {
        float sum = 0.0f;
        float weight_sum = 0.0f;
        for(int d = -2; d <= 2; d++)
        {
            const int idx = r + d;
            if(idx < first_unclipped || idx > span_end) continue;
            const float wt = (float)(3 - abs(d));
            sum += wt * raw_mid[idx];
            weight_sum += wt;
        }
        sm_mid[r] = sum / weight_sum;
    }

    const int fit_end = span_end;
    const float min_ratio = (float)SCURVE_MARGIN_PCT / 100.0f;

    // 宽度平滑校验 + 双边同步弯曲校验：
    // 真实连续弯道左右两条边沿均会弯曲；单侧障碍则对侧边沿平直且伴随局部骤窄。
    const float w0 = (float)(edge_r[first_unclipped].y - edge_l[first_unclipped].y);
    const float w1 = (float)(edge_r[fit_end].y - edge_l[fit_end].y);
    const float span_len = (float)(fit_end - first_unclipped);
    float max_dev_l = 0.0f;
    float max_dev_r = 0.0f;
    for(int r = first_unclipped; r <= fit_end; r++)
    {
        const int w = edge_r[r].y - edge_l[r].y;
        const float t = (float)(r - first_unclipped) / span_len;
        const float expected_w = w0 + t * (w1 - w0);
        if(expected_w - (float)w > MAX(10.0f, expected_w * 0.25f) ||
           (float)w - expected_w > MAX(28.0f, expected_w * 0.65f))
        {
            return false;
        }
        const float chord_l = smooth_l[first_unclipped] + t * (smooth_l[fit_end] - smooth_l[first_unclipped]);
        const float chord_r = smooth_r[first_unclipped] + t * (smooth_r[fit_end] - smooth_r[first_unclipped]);
        const float dl = fabsf(smooth_l[r] - chord_l);
        const float dr = fabsf(smooth_r[r] - chord_r);
        if(dl > max_dev_l) max_dev_l = dl;
        if(dr > max_dev_r) max_dev_r = dr;
    }
    if(max_dev_l < SCURVE_MIN_EDGE_CURVE_PX || max_dev_r < SCURVE_MIN_EDGE_CURVE_PX)
    {
        return false;
    }

    // 确认存在连续反向弯曲，避免对直道或单弯触发。
    if(!scurve_has_inflection(sm_mid, first_unclipped, fit_end))
    {
        return false;
    }

    float best_y0 = 0.0f;
    float best_k = 0.0f;
    if(!scurve_corridor_feasible(fit_end, min_ratio, best_y0, best_k))
    {
        return false;
    }

    // 在安全走廊内最大化相对赛道宽度的最小边距，使直线按透视自然居中。
    float lo_ratio = min_ratio;
    float hi_ratio = 0.49f;
    float best_ratio = min_ratio;
    for(int iter = 0; iter < 10; iter++)
    {
        const float mid_ratio = 0.5f * (lo_ratio + hi_ratio);
        float cand_y0 = 0.0f, cand_k = 0.0f;
        if(scurve_corridor_feasible(fit_end, mid_ratio, cand_y0, cand_k))
        {
            lo_ratio = mid_ratio;
            best_ratio = mid_ratio;
            best_y0 = cand_y0;
            best_k = cand_k;
        }
        else
        {
            hi_ratio = mid_ratio;
        }
    }

    // 确认原始中线在直穿直线两侧均存在有效摆动（双侧偏离），避免直道抖动或单弯误触。
    float max_pos = 0.0f;
    float min_neg = 0.0f;
    for(int r = first_unclipped; r <= fit_end; r++)
    {
        const float dev = sm_mid[r] - (best_y0 + best_k * (float)r);
        if(dev > max_pos) max_pos = dev;
        if(dev < min_neg) min_neg = dev;
    }
    if(max_pos < SCURVE_MIN_DEV_PX || min_neg > -SCURVE_MIN_DEV_PX ||
       max_pos - min_neg < SCURVE_MIN_TOTAL_SWING)
    {
        return false;
    }

    // 逐行栅格化并校验：严格位于收缩后的安全通道内，且整条直线连通于原始白区。
    static ImagePoint candidate_mid[MAX_MID_POINT_NUM];
    for(int r = 0; r <= fit_end; r++)
    {
        const int col = (int)floorf(best_y0 + best_k * (float)r + 0.5f);
        const int w = edge_r[r].y - edge_l[r].y;
        const int min_margin = MAX(SCURVE_MARGIN_MIN_PX, (w * SCURVE_MARGIN_PCT) / 100);
        if(col < 0 || col >= IMG_W ||
           col < edge_l[r].y + min_margin || col > edge_r[r].y - min_margin ||
           IMG[r][col] <= binary_threshold)
        {
            return false;
        }
        if(r > 0)
        {
            const int prev_col = candidate_mid[r - 1].y;
            const int steps = MAX(2, 3 * MAX(1, abs(col - prev_col)));
            for(int step = 1; step <= steps; step++)
            {
                const float t = (float)step / (float)steps;
                const int px = (int)floorf((float)(r - 1) + t + 0.5f);
                const int py = (int)floorf((float)prev_col + t * (float)(col - prev_col) + 0.5f);
                if(px < 0 || px >= IMG_H || py < 0 || py >= IMG_W ||
                   IMG[px][py] <= binary_threshold)
                {
                    return false;
                }
            }
        }
        candidate_mid[r].x = (int16_t)r;
        candidate_mid[r].y = (int16_t)col;
    }

    // 若因非远端收窄原因在中远段提前截断，向前延伸 8 行校验：避免直线末端直指即将出现的急弯黑墙。
    // 当已覆盖到远端地平线收窄处（stop_reason == 1 且 fit_end >= 78）时，地平线窄缝不作为阻挡。
    if(!(stop_reason == 1 && fit_end >= 78))
    {
        const int lookahead_end = MIN(row_num - 1, fit_end + 8);
        for(int r = fit_end + 1; r <= lookahead_end; r++)
        {
            const int col = (int)floorf(best_y0 + best_k * (float)r + 0.5f);
            if(col < 0 || col >= IMG_W ||
               col < edge_l[r].y || col > edge_r[r].y ||
               IMG[r][col] <= binary_threshold)
            {
                return false;
            }
        }
    }

    for(int r = 0; r <= fit_end; r++)
    {
        mid_points[r] = candidate_mid[r];
    }
    mid_point_num = fit_end + 1;
#ifdef IMAGE_RING_DIAGNOSTICS
    scurve_line_y0 = best_y0;
    scurve_line_slope = best_k;
    scurve_margin_ratio = best_ratio;
#else
    (void)best_ratio;
#endif
    return true;
}

/**
 * @brief 弯道补线：识别急弯，近段按行、远段按列搜索真实边界，并以三次贝塞尔曲线拟合。
 * @note 通过邻域连通搜索确定赛道区域，在过渡区域拟合曲线并迭代修正控制点；
 *       远弯证据不足时保留单边补偿结果，单边缺失时由 search_near_mid 补偿。
 */
static void search_curve_mid(void)
{
    int row_num = MIN(IMG_H, MIN(edge_num_l, edge_num_r));
    if(row_num < 3)
    {
        return;
    }
    static int row_l[IMG_H], row_r[IMG_H];
    static int smooth_l[IMG_H], smooth_r[IMG_H];
    for(int i = 0; i < row_num; i++)
    {
        row_l[i] = edge_l[i].y;
        row_r[i] = edge_r[i].y;
    }
    for(int i = 0; i < row_num; i++)
    {
        int before = MAX(0, i - 1);
        int after = MIN(row_num - 1, i + 1);
        smooth_l[i] = search_median(row_l[before], row_l[i], row_l[after]);
        smooth_r[i] = search_median(row_r[before], row_r[i], row_r[after]);
    }

    // 参数按图像尺寸缩放：窗口用于趋势确认，位移用于排除一两个像素的抖动。
    const int window = MAX(3, IMG_H / 25);  // 趋势确认窗口，按图像高度缩放
    const int turn_window = 3 * window;     // 弯道检测窗口
    const int turn_change = MAX(2, IMG_W / 80);  // 排除单像素抖动的最小位移
    const int column_min = MAX(5, IMG_W / 25);   // 远段确认所需的最少连续列数
    int turn_line = -1;
    int turn_direction = 0; // 1 为右弯，-1 为左弯
    for(int i = turn_window; i + turn_window < row_num; i++)
    {
        bool right_turn = row_r[i - turn_window] < IMG_W - 1 && row_r[i] < IMG_W - 1 &&
            smooth_r[i - turn_window] - smooth_r[i] >= turn_change && smooth_r[i + turn_window] - smooth_r[i] >= turn_change;
        bool left_turn = row_l[i - turn_window] > 0 && row_l[i] > 0 &&
            smooth_l[i] - smooth_l[i - turn_window] >= turn_change && smooth_l[i] - smooth_l[i + turn_window] >= turn_change;
        for(int j = i - window; j <= i + window; j++)
        {
            right_turn = right_turn && smooth_r[i] <= smooth_r[j];
            left_turn = left_turn && smooth_l[i] >= smooth_l[j];
        }
        // 两侧同时反向更像收窄或复杂路口，不按单弯补线。
        if(right_turn != left_turn)
        {
            turn_line = i;
            turn_direction = right_turn ? 1 : -1;
            break;
        }
    }

    if(turn_line < 0)
    {
        return; // 没有弯道，保持原有边界和中线。
    }
    memset(search_img, 0, sizeof(search_img));
    // 四邻域连通搜索，与原来的相邻行重叠规则一致；每个像素只入队一次。
    static int queue[IMG_H * IMG_W];
    int head = 0;
    int tail = 0;
    int seed = (row_l[0] + row_r[0]) / 2;
    search_img[0][seed] = 1;
    queue[tail++] = seed;
    const int step_x[4] = {-1, 1, 0, 0};
    const int step_y[4] = {0, 0, -1, 1};
    while(head < tail)
    {
        int point = queue[head++];
        int x = point / IMG_W;
        int y = point % IMG_W;
        for(int i = 0; i < 4; i++)
        {
            int next_x = x + step_x[i];
            int next_y = y + step_y[i];
            if(next_x >= 0 && next_x < IMG_H && next_y >= 0 && next_y < IMG_W &&
               !search_img[next_x][next_y] && IS_WHITE(next_x, next_y))
            {
                search_img[next_x][next_y] = 1;
                queue[tail++] = next_x * IMG_W + next_y;
            }
        }
    }

    // 远段逐列搜索上下真实边界。这里 x 向上，所以 start 为下边界，end 为上边界。
    static int column_start[IMG_W], column_end[IMG_W], column_y[IMG_W];
    int column_num = 0;
    if(turn_line >= 0)
    {
        int corner_y = turn_direction > 0 ? smooth_r[turn_line] : smooth_l[turn_line];
        for(int y = corner_y + turn_direction * window; y >= 0 && y < IMG_W; y += turn_direction)
        {
            int best_start = -1;
            int best_end = -1;
            int best_distance = 2 * IMG_H + 1;
            for(int x = 0; x < IMG_H; )
            {
                if(!search_img[x][y])
                {
                    x++;
                    continue;
                }
                int start = x;
                do { x++; } while(x < IMG_H && search_img[x][y]);
                int end = x - 1;
                if(start == 0 || end == IMG_H - 1 || end - start < 2 || start < turn_line - window)
                {
                    continue;
                }
                int previous_start = column_num > 0 ? column_start[column_num - 1] : turn_line;
                int previous_end = column_num > 0 ? column_end[column_num - 1] : MIN(IMG_H - 1, turn_line + 2 * window);
                int distance = abs(start + end - previous_start - previous_end);
                if(column_num > 0 && (MIN(end, previous_end) < MAX(start, previous_start) ||
                    abs(start - previous_start) > window || abs(end - previous_end) > window ||
                    abs((end - start) - (previous_end - previous_start)) > window))
                {
                    continue;
                }
                if(distance < best_distance)
                {
                    best_distance = distance;
                    best_start = start;
                    best_end = end;
                }
            }
            if(best_start < 0)
            {
                if(column_num >= column_min)
                {
                    break;
                }
                column_num = 0;
                continue;
            }
            column_start[column_num] = best_start;
            column_end[column_num] = best_end;
            column_y[column_num++] = y;
        }
        // 至少连续若干列，且整体横向位移大于纵向位移，才确认远段。
        if(column_num < column_min || abs(column_start[column_num - 1] + column_end[column_num - 1] -
            column_start[0] - column_end[0]) > 2 * abs(column_y[column_num - 1] - column_y[0]))
        {
            column_num = 0;
        }
    }

    // 连接到远段内部，留出足够的过渡距离，不用急转处的第一列估计切线。
    int column_join = -1;
    for(int i = 0; i + column_min <= column_num; i++)
    {
        int last = i + column_min - 1;
        float change = fabsf((column_start[last] + column_end[last] - column_start[i] - column_end[i]) / 2.0f);
        if(change <= (column_min - 1) * 0.25f)
        {
            column_join = i + (column_num - i - column_min) / 2;
            break;
        }
    }
    if(column_join < 0)
    {
        column_num = 0;
    }

    static SearchPoint points[5 * (IMG_H + IMG_W) + 4];
    int point_num = 0;
    int near_line = turn_line >= 0 ? MAX(0, turn_line - 2 * window) : row_num - 1;
    for(int i = 0; i <= near_line; i++)
    {
        // 单边被图像裁掉时，不用图像边框代替赛道边界求中点。
        if(row_l[i] == 0 || row_r[i] == IMG_W - 1)
        {
            if(point_num > 0)
            {
                break;
            }
            continue;
        }
        SearchPoint point = {(float)i, (row_l[i] + row_r[i]) / 2.0f};
        if(point_num > 0 && !search_segment(points[point_num - 1], point))
        {
            break;
        }
        points[point_num++] = point;
    }

    bool curve_valid = false;
    if(column_num >= column_min && point_num >= window + 1)
    {
        SearchPoint p[4];
        p[0] = points[point_num - 1];
        p[3].x = (column_start[column_join] + column_end[column_join]) / 2.0f;
        p[3].y = (float)column_y[column_join];
        // 对一小段中点做线性拟合，估计首尾方向，避免使用两个噪声点。
        float slope = 0;
        float denominator = 0;
        for(int i = 0; i <= window; i++)
        {
            float offset = i - window / 2.0f;
            slope += offset * points[point_num - window - 1 + i].y;
            denominator += offset * offset;
        }
        SearchPoint direction_a = {1, slope / denominator};
        slope = 0;
        denominator = 0;
        int fit_window = MIN(window, column_num - column_join - 1);
        for(int i = 0; i <= fit_window; i++)
        {
            float offset = i - fit_window / 2.0f;
            slope += offset * (column_start[column_join + i] + column_end[column_join + i]) / 2.0f;
            denominator += offset * offset;
        }
        SearchPoint direction_c = {slope / denominator, (float)turn_direction};
        float length_a = sqrtf(direction_a.x * direction_a.x + direction_a.y * direction_a.y);
        float length_c = sqrtf(direction_c.x * direction_c.x + direction_c.y * direction_c.y);
        direction_a.x /= length_a;
        direction_a.y /= length_a;
        direction_c.x /= length_c;
        direction_c.y /= length_c;
        float dx = p[3].x - p[0].x;
        float dy = p[3].y - p[0].y;
        float distance = sqrtf(dx * dx + dy * dy);
        float a = distance / 3;
        float b = distance / 3;
        curve_valid = distance > 1 && dx > 0 && dy * turn_direction > 0;

        // 扁弯中，固定用弦长的 1/3 作初值可能使法向截线伸出画面。
        // 先在少量候选长度中选取有真实两侧边界支持、居中误差较小的一组。
        float best_error = 1e9f;
        for(int i = 0; i < 4 && curve_valid; i++)
        {
            for(int j = 0; j < 4; j++)
            {
                float test_a = distance * (0.25f + 0.2f * i);
                float test_b = distance * (0.25f + 0.2f * j);
                p[1].x = p[0].x + test_a * direction_a.x;
                p[1].y = p[0].y + test_a * direction_a.y;
                p[2].x = p[3].x - test_b * direction_c.x;
                p[2].y = p[3].y - test_b * direction_c.y;
                float error = 0;
                int cover_num = 0;
                bool valid = true;
                for(int k = 1; k <= 9; k++)
                {
                    float t = k / 10.0f;
                    SearchPoint point = search_curve(p, t);
                    SearchPoint tangent = search_curve(p, t, true);
                    SearchPoint mid;
                    float width = 0;
                    if(!search_white(point.x, point.y) || tangent.x * dx + tangent.y * dy <= 0)
                    {
                        valid = false;
                        break;
                    }
                    if(search_cross_mid(point, tangent, mid, width))
                    {
                        float error_x = mid.x - point.x;
                        float error_y = mid.y - point.y;
                        // 急弯内，过长的斜截线可能沿道路纵向穿过；不将其当作中线观测。
                        if(sqrtf(error_x * error_x + error_y * error_y) > MAX(2.0f, width * 0.2f))
                        {
                            continue;
                        }
                        error += (error_x * error_x + error_y * error_y) / (width * width);
                        cover_num++;
                    }
                }
                error += (9 - cover_num) * 0.05f;
                if(valid && cover_num >= 3 && error < best_error)
                {
                    best_error = error;
                    a = test_a;
                    b = test_b;
                }
            }
        }
        curve_valid = curve_valid && best_error < 1e9f;

        // 最多修正两次；第三次只检查是否仍有足够的可靠法向中点。
        for(int pass = 0; pass < 3 && curve_valid; pass++)
        {
            p[1].x = p[0].x + a * direction_a.x;
            p[1].y = p[0].y + a * direction_a.y;
            p[2].x = p[3].x - b * direction_c.x;
            p[2].y = p[3].y - b * direction_c.y;
            float aa = 0, ab = 0, bb = 0, ar = 0, br = 0;
            int cover_num = 0;
            for(int i = 1; i <= 9; i++)
            {
                float t = i / 10.0f;
                float s = 1 - t;
                SearchPoint point = search_curve(p, t);
                SearchPoint tangent = search_curve(p, t, true);
                SearchPoint mid;
                float width = 0;
                if(!search_cross_mid(point, tangent, mid, width))
                {
                    continue;
                }
                float error_x = mid.x - point.x;
                float error_y = mid.y - point.y;
                if(sqrtf(error_x * error_x + error_y * error_y) > MAX(2.0f, width * 0.2f))
                {
                    continue;
                }
                cover_num++;
                float wa = 3 * s * s * t;
                float wb = 3 * s * t * t;
                float rx = mid.x - (s * s * s + wa) * p[0].x - (wb + t * t * t) * p[3].x;
                float ry = mid.y - (s * s * s + wa) * p[0].y - (wb + t * t * t) * p[3].y;
                aa += wa * wa;
                ab -= wa * wb * (direction_a.x * direction_c.x + direction_a.y * direction_c.y);
                bb += wb * wb;
                ar += wa * (direction_a.x * rx + direction_a.y * ry);
                br -= wb * (direction_c.x * rx + direction_c.y * ry);
            }
            // 保留初值附近的形状，避免少数观测使控制柄一次跳动过大。
            aa += 0.1f;
            bb += 0.1f;
            ar += 0.1f * a;
            br += 0.1f * b;
            float determinant = aa * bb - ab * ab;
            if(cover_num < 3 || determinant < 0.00001f)
            {
                curve_valid = false;
                break;
            }
            if(pass < 2)
            {
                a = MAX(distance * 0.08f, MIN(distance * 0.9f, (ar * bb - br * ab) / determinant));
                b = MAX(distance * 0.08f, MIN(distance * 0.9f, (br * aa - ar * ab) / determinant));
            }
        }

        int near_num = point_num;
        int curve_num = MAX(16, (int)ceilf(4 * distance));
        for(int i = 1; i <= curve_num && curve_valid; i++)
        {
            float t = (float)i / curve_num;
            SearchPoint point = search_curve(p, t);
            SearchPoint tangent = search_curve(p, t, true);
            // 沿起终点连线方向始终前进，避免曲线回头或自交。
            if(tangent.x * dx + tangent.y * dy <= 0 || !search_segment(points[point_num - 1], point))
            {
                curve_valid = false;
                break;
            }
            points[point_num++] = point;
        }
        for(int i = column_join + 1; i < column_num && curve_valid; i++)
        {
            SearchPoint point = {(column_start[i] + column_end[i]) / 2.0f, (float)column_y[i]};
            if(!search_segment(points[point_num - 1], point))
            {
                curve_valid = false;
                break;
            }
            points[point_num++] = point;
        }
        if(!curve_valid)
        {
            point_num = near_num; // 验证失败，仅输出已确认的近段。
        }
    }

    if(!curve_valid && search_near_valid)
    {
        return; // 远弯证据不足时，保留单边补偿结果和原始边界。
    }
#ifdef IMAGE_RING_DIAGNOSTICS
    path_fit_source = curve_valid ? "curve" : "curve_near_only";
#endif
    search_save_mid(points, point_num);

    // 中线已经保存，复用暂存数组输出真实边界；按容量抽取后仍保留远端。
    for(int side = 0; side < 2; side++)
    {
        point_num = 0;
        for(int i = 0; i < row_num; i++)
        {
            int y = side == 0 ? row_l[i] : row_r[i];
            if(y > 0 && y < IMG_W - 1)
            {
                points[point_num].x = (float)i;
                points[point_num++].y = (float)y;
            }
        }
        if(curve_valid)
        {
            for(int i = 0; i < column_num; i++)
            {
                bool upper = (side == 0 && turn_direction > 0) || (side == 1 && turn_direction < 0);
                points[point_num].x = (float)(upper ? column_end[i] : column_start[i]);
                points[point_num++].y = (float)column_y[i];
            }
        }
        if(side == 0)
        {
            search_save_edge(edge_l, edge_num_l, points, point_num);
        }
        else
        {
            search_save_edge(edge_r, edge_num_r, points, point_num);
        }
    }
}


/**
 * @brief 根据 Search() 求出的 mid_points 计算转向控制中心
 * @note 远端中线使用有限增益权重，兼顾直线预瞄和远端噪声抑制
 */
void calcTurningCenter(void)
{
    image_straight_center = -1.0f;
    image_straight_slope = 0.0f;
    image_small_curve = image_special_path ? -1 : 0;
#ifdef IMAGE_RING_DIAGNOSTICS
    turning_center_unfiltered = turning_center_filter_input = -1;
#endif
    if(mid_point_num == 0)
    {
        image_path_heading = 0;
        image_path_curvature = 0;
        image_path_confidence = 0;
        if(++image_near_lost_frames > 2)
        {
            int correction = IMAGE_CENTER_X - turning_center;
            if(correction > 6) correction = 6;
            if(correction < -6) correction = -6;
            turning_center += correction;
        }
        return;
    }

    int weight_sum = 0;
    int weighted_sum = 0;
    int near_sum = 0;
    int near_count = 0;
    int middle_sum = 0;
    int middle_count = 0;
    int far_sum = 0;
    int far_count = 0;
    int near_rows = 0, middle_rows = 0, far_rows = 0;
    int used_point_count = 0;

    for(int i = 0; i < mid_point_num; i++)
    {
        // 限制计算行数
        if(mid_points[i].x > TURN_HEIGHT)
        {
            break;
        }
        // 等权平均的预瞄距离偏短，长直道容易反复追线；直接使用 x+1 又会
        // 过度放大远端噪声。这里将权重限制在 4~9，远端最多约为近端的
        // 2 倍，在提高预瞄距离的同时避免单个远端点主导转向中心。
        int weight = 4 + mid_points[i].x / 10;
        weight_sum += weight;
        weighted_sum += weight * mid_points[i].y;
        used_point_count++;

        // 分别统计近端和远端中线，用远近位置差提前判断弯道方向。
        if(mid_points[i].x <= 18)
        {
            near_sum += mid_points[i].y;
            near_rows += mid_points[i].x;
            near_count++;
        }
        else if(mid_points[i].x < 35)
        {
            middle_sum += mid_points[i].y;
            middle_rows += mid_points[i].x;
            middle_count++;
        }
        else if(mid_points[i].x >= 35)
        {
            far_sum += mid_points[i].y;
            far_rows += mid_points[i].x;
            far_count++;
        }
    }

    int near_center = IMAGE_CENTER_X;
    int middle_center = IMAGE_CENTER_X;
    int far_center = IMAGE_CENTER_X;
    if(near_count > 0) near_center = near_sum / near_count;
    if(middle_count > 0) middle_center = middle_sum / middle_count;
    if(far_count > 0) far_center = far_sum / far_count;
    if(near_count < 4)
    {
        // 只看到远处的赛道时，不能把远端当成车轮当前所在的赛道。
        // 短暂丢线保留方向，持续丢线逐帧回中，同时通知控制器降速。
        image_path_heading = 0;
        image_path_curvature = 0;
        image_path_confidence = 0;
        if(++image_near_lost_frames > 2)
        {
            int correction = IMAGE_CENTER_X - turning_center;
            if(correction > 6) correction = 6;
            if(correction < -6) correction = -6;
            turning_center += correction;
        }
        return;
    }
    const bool reacquired_path = image_near_lost_frames > 0;
    if(image_near_lost_frames >= 2) image_reacquire_frames = 0;
    image_near_lost_frames = 0;
    bool geometry_available = near_count >= 6 && middle_count >= 5 && far_count >= 6;
    bool geometry_consistent = true;
    if(geometry_available)
    {
        // 正常弯道的近、中、远三段应沿同一方向逐步变化。脏点或误搜到
        // 远处另一段赛道时，通常会出现远段突然反向或横向跳变过大。
        int near_to_middle = middle_center - near_center;
        int middle_to_far = far_center - middle_center;
        bool same_direction = abs(near_to_middle) <= 3 ||
                              abs(middle_to_far) <= 3 ||
                              near_to_middle * middle_to_far > 0;
        bool far_change_reasonable = abs(middle_to_far) <=
                                     abs(near_to_middle) * 3 + 12;
        geometry_consistent = same_direction && far_change_reasonable;

        image_path_heading = far_center - near_center;
        image_path_curvature = abs(middle_to_far - near_to_middle);
        if(image_path_heading > 60) image_path_heading = 60;
        if(image_path_heading < -60) image_path_heading = -60;
        if(image_path_curvature > 60) image_path_curvature = 60;
        image_path_confidence = geometry_consistent ? 90 : 25;

        if(image_use_lane_geometry && near_count >= 8 && middle_count >= 7 && far_count >= 7)
        {
            // 比较每段的斜率而不是远近位置差。车身斜对直道时，两段的
            // 斜率接近；真实弯道才会在图像里逐渐改变斜率。
            const float nx = (float)near_rows / near_count;
            const float mx = (float)middle_rows / middle_count;
            const float fx = (float)far_rows / far_count;
            const float ny = (float)near_sum / near_count;
            const float my = (float)middle_sum / middle_count;
            const float fy = (float)far_sum / far_count;
            if(mx - nx >= 9.0f && fx - mx >= 9.0f)
            {
                const float near_slope = (my - ny) / (mx - nx);
                const float far_slope = (fy - my) / (fx - mx);
                const float slope_max = MAX(fabsf(near_slope), fabsf(far_slope));
                const float shape_change = fabsf(far_slope - near_slope) * 18.0f;
                if(geometry_consistent && shape_change <= 2.0f && slope_max <= 0.42f &&
                   fabsf(ny - IMAGE_CENTER_X) <= 24.0f)
                {
                    // 直道瞄准固定的近中段行，避免远端的偏移改变舵量。
                    image_straight_center = ny + near_slope * (20.0f - nx);
                    image_straight_slope = near_slope;
                }
                else if(slope_max <= 0.48f && shape_change >= 2.6f)
                {
                    if(near_slope * far_slope < 0.0f &&
                       fabsf(near_slope) >= 0.12f && fabsf(far_slope) >= 0.12f)
                        image_small_curve = 2;
                    else if(geometry_consistent && shape_change <= 6.0f)
                        image_small_curve = 1;
                }
            }
        }
    }
    else
    {
        image_path_heading = 0;
        image_path_curvature = 0;
        image_path_confidence = MIN(55, used_point_count * 2);
    }

    // 防止除 0
    if(weight_sum > 0)
    {
        int raw_center = weighted_sum / weight_sum;
        const bool ring_alignment_path = (target_center_row >= 0 || target_approach_row >= 0) &&
            !zebra_detected &&
            near_count >= 6 && middle_count >= 5 && abs(middle_center - near_center) <= 12;
        if(image_obstacle_path || ring_alignment_path)
        {
            // 优先沿近中段通道对正，避免追随远端或圆环中心。
            const int local_center = (2 * near_sum + middle_sum) / (2 * near_count + middle_count);
            raw_center = local_center + MAX(-5, MIN(5, raw_center - local_center));
            if(image_obstacle_corridor.avoid_side != 0 && image_obstacle_near_side == 0 &&
               image_obstacle_corridor.entry_row <= TURN_HEIGHT)
            {
                // 障碍尚在前方时，向已验证的可行通道补一点预瞄，不向黑块补偿。
                const int side = image_obstacle_corridor.avoid_side;
                const int toward_corridor = side * (image_obstacle_corridor.center - raw_center);
                raw_center += side * MIN(10, MAX(0, toward_corridor));
            }
        }

        // 三段几何不连续时，不让远端错误分支直接主导控制中心。保留近端和
        // 中段的可信方向，并只允许远端贡献最多 6 像素的有限修正。
        else if(geometry_available && !geometry_consistent)
        {
            int trusted_center = (3 * near_center + 2 * middle_center) / 5;
            int far_influence = raw_center - trusted_center;
            if(far_influence > 6) far_influence = 6;
            if(far_influence < -6) far_influence = -6;
            raw_center = trusted_center + far_influence;
        }
        else if(!geometry_available)
        {
            // 缺少完整近中远证据时，只允许远段对可见近段作小幅修正。
            int local_count = 2 * near_count + middle_count;
            int local_center = (2 * near_sum + middle_sum) / local_count;
            int far_influence = raw_center - local_center;
            if(far_influence > 8) far_influence = 8;
            if(far_influence < -8) far_influence = -8;
            raw_center = local_center + far_influence;
        }

        // 普通赛道使用远近中线差作有限预瞄补偿。直道时远近中线接近，
        // 补偿自然为 0；弯道远端先偏移，可提前给出转向量，减少入弯滞后。
        // 圆环和斑马线附近关闭该补偿，保持已经验证稳定的特殊元素逻辑。
        if(!image_obstacle_path && !ring_alignment_path && !target_repair_applied &&
           !target_path_reused && !zebra_detected &&
           geometry_available && geometry_consistent)
        {
            int preview_error = far_center - near_center;
            int raw_error = raw_center - IMAGE_CENTER_X;

            // 只有预瞄方向与当前转向方向一致时才补偿，避免远端孤立噪声误导。
            if(abs(preview_error) > 3 &&
               (raw_error == 0 || preview_error * raw_error > 0))
            {
                int preview_assist = preview_error / 3;
                if(preview_assist > 9) preview_assist = 9;
                if(preview_assist < -9) preview_assist = -9;
                raw_center += preview_assist;
            }
        }

        if(raw_center < 0) raw_center = 0;
        if(raw_center >= MAX_VIDEO_POINT) raw_center = MAX_VIDEO_POINT - 1;

        // 仅在近中远三段都确认是直道时使用三帧中值，去掉脏点造成的
        // 单帧小摆动；弯道立即停用该滤波，不增加入弯和回正延迟。
        static int straight_raw_1 = IMAGE_CENTER_X;
        static int straight_raw_2 = IMAGE_CENTER_X;
        static int straight_filter_frames = 0;
        if(reacquired_path) straight_filter_frames = 0;
        bool stable_straight_geometry = geometry_available && geometry_consistent &&
                                        abs(image_path_heading) <= 4 &&
                                        image_path_curvature <= 3;
        int raw_center_before_straight_filter = raw_center;
#ifdef IMAGE_RING_DIAGNOSTICS
        turning_center_unfiltered = raw_center;
#endif
        if(stable_straight_geometry && !image_obstacle_path &&
           !target_repair_applied && !target_path_reused && !zebra_detected)
        {
            // 刚出弯的前两帧直接放行，确保快速回正；确认连续直道后再
            // 启用三帧中值抑制微小摆动。
            if(straight_filter_frames >= 2)
            {
                raw_center = search_median(straight_raw_2,
                                           straight_raw_1,
                                           raw_center);
            }
            straight_raw_2 = straight_raw_1;
            straight_raw_1 = raw_center_before_straight_filter;
            if(straight_filter_frames < 3) straight_filter_frames++;
        }
        else
        {
            straight_raw_1 = raw_center;
            straight_raw_2 = raw_center;
            straight_filter_frames = 0;
        }

        // 圆环掩膜会随距离和视角逐帧变化。若直接把每帧结果送给舵机，
        // 中线的单帧反向跳动会被 D 项放大成明显抖动。圆环附近只限制
        // “方向突然反转”的变化；连续同方向变化仍允许快速跟随，不拖慢转弯。
        // 丢线阶段也会修改 turning_center，恢复时从实际已输出的位置继续。
        if(image_reacquire_frames >= 0)
        {
            if(near_count >= 6 && image_path_confidence >= 55)
            {
                if(image_reacquire_frames == 1 && abs(near_center - image_reacquire_center) <= 12)
                    image_reacquire_frames = -1;
                else image_reacquire_frames = 1;
                image_reacquire_center = near_center;
            }
            else image_reacquire_frames = 0;
            if(image_reacquire_frames >= 0) image_path_confidence = MIN(image_path_confidence, 25);
        }

        int filtered_center = turning_center;
        static int last_raw_center = IMAGE_CENTER_X;
        static int last_raw_delta = 0;
        static int jump_candidate_direction = 0;
        static int jump_candidate_frames = 0;
        if(reacquired_path)
        {
            last_raw_center = raw_center;
            last_raw_delta = 0;
            jump_candidate_direction = 0;
            jump_candidate_frames = 0;
        }

#ifdef IMAGE_RING_DIAGNOSTICS
        turning_center_filter_input = raw_center;
#endif

        if(target_repair_applied || target_path_reused)
        {
            int raw_delta = raw_center - last_raw_center;
            bool direction_reversed = raw_delta * last_raw_delta < 0;
            int max_step = direction_reversed ? 3 : 10;
            int delta = raw_center - filtered_center;

            if(delta > max_step) delta = max_step;
            if(delta < -max_step) delta = -max_step;
            if(abs(delta) <= 1) delta = 0;

            filtered_center += delta;
            turning_center = filtered_center;
            last_raw_delta = raw_delta;
            jump_candidate_direction = 0;
            jump_candidate_frames = 0;
        }
        else
        {
            // 普通赛道只过滤“不可信的大跳变”。几何连续的真实弯道每帧
            // 最多允许变化 18 像素，通常两帧内即可建立足够舵量；几何不
            // 连续的脏点帧最多变化 6 像素，避免直接转向远处错误赛道。
            int delta = raw_center - filtered_center;
            int delta_direction = (delta > 0) ? 1 : ((delta < 0) ? -1 : 0);
            if(abs(delta) >= 12 && delta_direction != 0)
            {
                if(delta_direction == jump_candidate_direction)
                {
                    if(jump_candidate_frames < 2) jump_candidate_frames++;
                }
                else
                {
                    jump_candidate_direction = delta_direction;
                    jump_candidate_frames = 1;
                }
            }
            else
            {
                jump_candidate_direction = 0;
                jump_candidate_frames = 0;
            }

            int max_step = (geometry_available && geometry_consistent &&
                            image_path_confidence >= 30) ? 18 : 6;
            int near_delta = near_center - filtered_center;
            bool near_supports_jump = near_count >= 6 &&
                                      near_delta * delta > 0 &&
                                      abs(near_delta) >= 4;
            bool crosses_track_center =
                (raw_center - IMAGE_CENTER_X) *
                (filtered_center - IMAGE_CENTER_X) < 0 &&
                abs(raw_center - IMAGE_CENTER_X) > 8 &&
                abs(filtered_center - IMAGE_CENTER_X) > 8;
            const int new_error = raw_center - IMAGE_CENTER_X;
            const int near_error = near_center - IMAGE_CENTER_X;
            const int middle_error = middle_center - IMAGE_CENTER_X;
            const bool confirmed_reversal = crosses_track_center && !image_special_path &&
                !zebra_detected && image_path_confidence >= 60 && near_count >= 8 && middle_count >= 5 &&
                abs(near_error) >= 4 && abs(middle_error) >= 4 &&
                near_error * new_error > 0 && middle_error * new_error > 0 &&
                ((geometry_available && geometry_consistent) || jump_candidate_frames >= 2);

            if(confirmed_reversal)
            {
                // 近中段共同支持反打。先给新方向小幅舵量，余下偏差再正常跟随。
                filtered_center = IMAGE_CENTER_X + MAX(-12, MIN(new_error, 12));
                jump_candidate_direction = 0;
                jump_candidate_frames = 0;
            }
            else
            {
                // 未确认的跨侧跳变仍限制幅度，避免单帧杂线直接反打。
                if(!near_supports_jump && jump_candidate_frames < 2)
                {
                    if(crosses_track_center) max_step = MIN(max_step, 4);
                    else if(abs(delta) > 24) max_step = MIN(max_step, 6);
                }
                delta = MAX(-max_step, MIN(delta, max_step));
                if(abs(delta) > 1) filtered_center += delta;
            }
            turning_center = filtered_center;
            last_raw_delta = 0;
        }
        last_raw_center = raw_center;
    }
}

/**
 * @brief 绘制图像算法运行信息。
 * @note 应在 Search() 和 calcTurningCenter() 之后调用。
 */
void Image_DrawOverlay(void)
{
    cv::Mat display;
#ifdef DEBUG
    cv::cvtColor(grayFrame, display, cv::COLOR_GRAY2BGR);
#else
    cv::cvtColor(g_gray_frame, display, cv::COLOR_GRAY2BGR);
#endif

    const cv::Scalar red(0, 0, 255);
    const cv::Scalar green(0, 255, 0);
    const cv::Scalar blue(255, 0, 0);

    // 绘制左边沿
    for(int i = 0; i < edge_num_l; i++)
    {
        const int px = edge_l[i].y;
        const int py = MAX_VIDEO_LINE - 1 - edge_l[i].x;

        if(px >= 0 && px < display.cols && py >= 0 && py < display.rows)
        {
            cv::circle(display, cv::Point(px, py), 1, red, -1);
        }
    }

    // 绘制右边沿
    for(int i = 0; i < edge_num_r; i++)
    {
        const int px = edge_r[i].y;
        const int py = MAX_VIDEO_LINE - 1 - edge_r[i].x;

        if(px >= 0 && px < display.cols && py >= 0 && py < display.rows)
        {
            cv::circle(display, cv::Point(px, py), 1, green, -1);
        }
    }

    // 绘制中线
    for(int i = 0; i < mid_point_num; i++)
    {
        const int px = mid_points[i].y;
        const int py = MAX_VIDEO_LINE - 1 - mid_points[i].x;

        if(px >= 0 && px < display.cols && py >= 0 && py < display.rows)
        {
            cv::circle(display, cv::Point(px, py), 1, blue, -1);
        }
    }

    // 显示坐标直接以左上角为原点，无需进行赛道行号的上下翻转。
    if(target_detected)
        cv::circle(display, cv::Point(12, 12), 8, green, 2, cv::LINE_AA);
    if(target_detected && target_center_row >= 0)
    {
        int left = IMG_W, right = -1;
        for(int col = 0; col < IMG_W; col++)
            if(target_mask[target_center_row][col] & TARGET_BRAKE)
            {
                left = MIN(left, col);
                right = col;
            }
        if(right >= left)
        {
            // 橙色标记指出实际通过制动筛选的位置，便于复现误识别。
            const cv::Point center((left + right) / 2, IMG_H - 1 - target_center_row);
            cv::circle(display, center, 6, cv::Scalar(0, 165, 255), 2, cv::LINE_AA);
        }
    }
    if(zebra_nearest_row >= 0)
        cv::putText(display, "zebra", cv::Point(target_detected ? 26 : 4, 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, green, 1, cv::LINE_AA);

    g_overlay_frame = display;
}

/**
 * @brief 获取绘制了算法运行信息的图像。
 * @retval 带标注的 BGR 图像指针，调用者只读使用，不要手动 release。
 */
const cv::Mat *Image_GetOverlayFrame(void)
{
    return &g_overlay_frame;
}

/**
 * @brief 初始化摄像头。
 * @retval 0 成功。
 * @retval -1 失败。
 */
int Image_Init(void)
{
    target_previous_count = 0;
    target_reuse_frames = 0;
    target_confirm_frames = 0;
    target_brake_confirm_frames = 0;
    target_detected = zebra_detected = false;
    zebra_nearest_row = -1;
    if(Camera_Init() != 0)
    {
        return -1;
    }
    turning_center = IMAGE_CENTER_X;
    image_path_heading = 0;
    image_path_curvature = 0;
    image_path_confidence = 0;
    image_obstacle_path = false;
    image_obstacle_ahead = false;
    image_obstacle_near_side = 0;
    image_obstacle_corridor = {};
    image_near_left_edge = image_near_right_edge = -1;
    image_near_lost_frames = 0;
    image_reacquire_frames = -1;
    target_approach_row = target_preview_last_row = target_preview_last_col = -1;
    return 0;
}

/**
 * @brief 采集一帧图像并完成图像处理。
 * @retval 0 成功。
 * @retval -1 失败。
 */
int Image_Update(void)
{
    zebra_nearest_row = -1;
    // 采集图像
    if(Camera_ReadFrame(&g_raw_frame) != 0 || g_raw_frame.empty())
    {
        target_previous_count = 0;
        target_reuse_frames = 0;
        target_confirm_frames = 0;
        target_brake_confirm_frames = 0;
        target_detected = zebra_detected = false;
        target_approach_row = target_preview_last_row = target_preview_last_col = -1;
        return -1;
    }

    // 定义 ROI，裁剪图像
    cv::Rect roi(CAMERA_ROI_X, CAMERA_ROI_Y, CAMERA_ROI_WIDTH, CAMERA_ROI_HEIGHT);

    // 范围检查，防止越界
    if(roi.x < 0 || roi.y < 0 || roi.x + roi.width > g_raw_frame.cols || roi.y + roi.height > g_raw_frame.rows)
    {
        return -1;
    }

    cv::Mat roi_image = g_raw_frame(roi);

    // 转换成灰度图
    cv::cvtColor(roi_image, g_gray_frame, cv::COLOR_BGR2GRAY);

    // 如果摄像头装反了可以取消下面的注释，用代码翻转图像
    cv::flip(g_gray_frame, g_gray_frame, -1);

    // OTSU 二值化
    double threshold = cv::threshold(g_gray_frame, g_binary_frame, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    binary_threshold = (uint8_t)threshold;

    // 将灰度图像写入数组 g_VideoImageData
    for(int i = 0; i < MAX_VIDEO_LINE; i++)
    {
        const uint8_t *row = g_gray_frame.ptr<uchar>(MAX_VIDEO_LINE - 1 - i);
        for(int j = 0; j < MAX_VIDEO_POINT; j++)
        {
            g_VideoImageData[i][j] = row[j];
        }
    }
    // 调用图像处理算法
    Search();
    // 计算控制中心
    calcTurningCenter();
    return 0;
}

/**
 * @brief 获取当前转向中心。
 * @retval 转向中心。
 */
int Image_GetTurningCenter(void)
{
    return turning_center;
}

/**
 * @brief 获取当前帧的转向中心、预瞄方向、曲率和可信度。
 */
int Image_GetPathInfo(ImagePathInfo *info)
{
    if(info == NULL)
    {
        return -1;
    }
    info->center = turning_center;
    info->heading = image_path_heading;
    info->curvature = image_path_curvature;
    info->confidence = image_path_confidence;
    info->straight_center = image_straight_center;
    info->straight_slope = image_straight_slope;
    info->small_curve = image_small_curve;
    info->obstacle_path = image_obstacle_path;
    info->obstacle_ahead = image_obstacle_ahead;
    info->obstacle_near_side = image_obstacle_near_side;
    info->obstacle_avoid_side = image_obstacle_corridor.avoid_side;
    info->obstacle_entry_row = image_obstacle_corridor.entry_row;
    const bool trust_near_edges = !zebra_detected && zebra_nearest_row < 0 &&
        !target_detected && !target_repair_applied && !target_path_reused &&
        (!image_special_path || image_obstacle_path);
    info->near_left_edge = trust_near_edges ? image_near_left_edge : -1;
    info->near_right_edge = trust_near_edges ? image_near_right_edge : -1;
    info->obstacle_face_room_pct = trust_near_edges && image_obstacle_path ?
        image_obstacle_corridor.face_room_pct : -1;
    return 0;
}

/**
 * @brief 获取当前帧的圆环识别结果。
 * @retval 非 0 表示连续三帧检出圆环；本帧丢失立即清零。
 */
int Image_IsTargetDetected(void)
{
    return target_detected ? 1 : 0;
}

int Image_GetTargetRow(void)
{
    return target_detected && target_brake_confirm_frames >= TARGET_BRAKE_CONFIRM_FRAMES ?
        target_center_row : -1;
}

int Image_GetTargetCandidateRow(void)
{
    return target_center_row;
}

int Image_GetTargetApproachRow(void)
{
    return target_approach_row;
}

/**
 * @brief 获取当前帧的斑马线识别结果。
 * @retval 非 0 表示当前帧赛道内检测到满足宽度和连续性要求的条纹。
 */
int Image_IsZebraDetected(void)
{
    return zebra_nearest_row >= 0 ? 1 : 0;
}

int Image_GetZebraNearestRow(void)
{
    return zebra_nearest_row;
}

/**
 * @brief 获取灰度图像。
 * @retval 灰度图像指针，调用者只读使用，不要手动 delete 或 release
 */
const cv::Mat *Image_GetGrayFrame(void)
{
    return &g_gray_frame;
}

/**
 * @brief 获取二值图像。
 * @retval 二值图像指针，调用者只读使用，不要手动 delete 或 release
 */
const cv::Mat *Image_GetBinaryFrame(void)
{
    return &g_binary_frame;
}

/**
 * @brief 释放摄像头和图像缓存。
 * @retval 无。
 */
void Image_Release(void)
{
    Camera_Release();
    g_raw_frame.release();
    g_gray_frame.release();
    g_binary_frame.release();
    g_overlay_frame.release();
}
