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

// ============ 斑马线识别相关变量 ============
#define ZEBRA_JUMP_THRESHOLD    10      // 单行黑白跳变次数阈值
#define ZEBRA_SCAN_START_LINE   5      // 起始扫描行
#define ZEBRA_SCAN_END_LINE     55      // 结束扫描行
#define ZEBRA_CONFIRM_LINES     2       // 连续多少行满足才确认
#define ZEBRA_REPAIR_MARGIN     2       // 补线时上下各多补几行（过渡）

uint8_t g_zebra_flag = 0;               // 1 = 检测到斑马线
int     g_zebra_line  = 0;              // 首次检测到斑马线的行号
int     g_zebra_top   = -1;             // 斑马线区域上边界（行号）
int     g_zebra_bottom= -1;             // 斑马线区域下边界（行号）
// ==============================================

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
static void ZebraDetect(void);      // 斑马线识别模块（新增）

/**
 * @brief 图像处理主函数。
 */
void Search()
{
    /* 
    运行到 Search() 时，新一帧图像已经被拷贝到 img 中。
    我们使用联通白块法逐行向上搜索。
    */
    variable_init();
    int line = 0;   // 当前搜索行
    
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
            if(IS_WHITE(line, i))
            {
                wb_start[white_block_num] = i;

                // 内层循环：找白块终点
                do 
                {
                    i++;
                }
                while(i < IMG_W && IS_WHITE(line, i));
                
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
    
    // TODO: 斑马线识别
    // 提示: 白块段数
        ZebraDetect();
    // TODO: 十字路口识别及处理
    // 提示: 将边沿横坐标跳变大的点当作十字路口拐点，通过拐点来判定、处理十字路口

    // 赛道中线计算
    // 先按原方法计算中线；没有确认弯道时，保留该结果。

    mid_point_num = MIN(edge_num_l, MAX_MID_POINT_NUM);
    for(int i = 0; i < mid_point_num; i++)
    {
        mid_points[i].x = edge_l[i].x;
        mid_points[i].y = (edge_l[i].y + edge_r[i].y) / 2;
    }
    // 弯道优化：近段按行、远段按列，在过渡区域拟合曲线。
    search_curve_mid();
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

/**
 * @brief 弯道优化模块，读取原搜线结果，只更新边界点和中线点。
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
    const int window = MAX(3, IMG_H / 25);
    const int turn_window = 3 * window;
    const int turn_change = MAX(2, IMG_W / 80);
    const int column_min = MAX(5, IMG_W / 25);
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

static void ZebraDetect(void)
{
    g_zebra_flag   = 0;
    g_zebra_line   = 0;
    g_zebra_top    = -1;
    g_zebra_bottom = -1;

    // ---- 1. 扫描全范围，记录每行是否斑马线行 ----
    static uint8_t zebra_line_flag[IMG_H];
    memset(zebra_line_flag, 0, sizeof(zebra_line_flag));

    int confirm_cnt = 0;
    int confirmed = 0;

    for(int line = ZEBRA_SCAN_START_LINE;
        line < ZEBRA_SCAN_END_LINE && line < IMG_H;
        line++)
    {
        int jump_cnt = 0;
        for(int i = 0; i < IMG_W - 1; i++)
        {
            if(IS_WHITE(line, i) != IS_WHITE(line, i + 1))
                jump_cnt++;
        }

        if(jump_cnt > ZEBRA_JUMP_THRESHOLD)
        {
            zebra_line_flag[line] = 1;
            if(g_zebra_top < 0) g_zebra_top = line;
            g_zebra_bottom = line;

            confirm_cnt++;
            if(!confirmed && confirm_cnt >= ZEBRA_CONFIRM_LINES)
            {
                confirmed = 1;
                g_zebra_flag = 1;
                g_zebra_line = g_zebra_top;
            }
        }
        else
        {
            confirm_cnt = 0;
        }
    }

    if(!g_zebra_flag) return;

    // ---- 2. 找斑马线下方/上方最近有效行 ----
    int below_line = g_zebra_bottom + 1;
    while(below_line < IMG_H)
    {
        bool fl = false, fr = false;
        for(int k = 0; k < edge_num_l; k++) if(edge_l[k].x == below_line) { fl = true; break; }
        for(int k = 0; k < edge_num_r; k++) if(edge_r[k].x == below_line) { fr = true; break; }
        if(fl && fr) break;
        below_line++;
    }

    int above_line = g_zebra_top - 1;
    while(above_line >= 0)
    {
        bool fl = false, fr = false;
        for(int k = 0; k < edge_num_l; k++) if(edge_l[k].x == above_line) { fl = true; break; }
        for(int k = 0; k < edge_num_r; k++) if(edge_r[k].x == above_line) { fr = true; break; }
        if(fl && fr) break;
        above_line--;
    }

    if(below_line >= IMG_H || above_line < 0) return;

    // ---- 3. 取上下边沿值 ----
    int below_l = 0, below_r = IMG_W - 1;
    int above_l = 0, above_r = IMG_W - 1;
    for(int k = 0; k < edge_num_l; k++)
    {
        if(edge_l[k].x == below_line) below_l = edge_l[k].y;
        if(edge_l[k].x == above_line) above_l = edge_l[k].y;
    }
    for(int k = 0; k < edge_num_r; k++)
    {
        if(edge_r[k].x == below_line) below_r = edge_r[k].y;
        if(edge_r[k].x == above_line) above_r = edge_r[k].y;
    }

    // ---- 4. 补线：斑马线区域每一行都要有 edge 数据 ----
    // 关键：不是只补 edge 数组里已有的行，而是补整个 [top, bottom] 范围
    //       包括那些因为搜线断裂而缺失的行
    for(int line = g_zebra_top; line <= g_zebra_bottom; line++)
    {
        float t = (float)(line - below_line) / (float)(above_line - below_line);
        int new_l = (int)(below_l + t * (above_l - below_l) + 0.5f);
        int new_r = (int)(below_r + t * (above_r - below_r) + 0.5f);

        new_l = MAX(0, MIN(IMG_W - 1, new_l));
        new_r = MAX(0, MIN(IMG_W - 1, new_r));
        if(new_l >= new_r) continue;

        // 在 edge_l 里查找 line 行，找到就覆盖，找不到就插入
        bool found_l = false, found_r = false;
        for(int k = 0; k < edge_num_l; k++)
        {
            if(edge_l[k].x == line) { edge_l[k].y = new_l; found_l = true; break; }
        }
        for(int k = 0; k < edge_num_r; k++)
        {
            if(edge_r[k].x == line) { edge_r[k].y = new_r; found_r = true; break; }
        }

        // 找不到 → 说明搜线在这里断了，需要补一个点进来
        if(!found_l && edge_num_l < MAX_EDGE_POINT_NUM)
        {
            // 按 x 顺序插入（保持 edge_l 按行号递增）
            int insert_pos = edge_num_l;
            for(int k = 0; k < edge_num_l; k++)
            {
                if(edge_l[k].x > line) { insert_pos = k; break; }
            }
            for(int k = edge_num_l; k > insert_pos; k--)
            {
                edge_l[k] = edge_l[k-1];
            }
            edge_l[insert_pos].x = line;
            edge_l[insert_pos].y = new_l;
            edge_num_l++;
        }
        if(!found_r && edge_num_r < MAX_EDGE_POINT_NUM)
        {
            int insert_pos = edge_num_r;
            for(int k = 0; k < edge_num_r; k++)
            {
                if(edge_r[k].x > line) { insert_pos = k; break; }
            }
            for(int k = edge_num_r; k > insert_pos; k--)
            {
                edge_r[k] = edge_r[k-1];
            }
            edge_r[insert_pos].x = line;
            edge_r[insert_pos].y = new_r;
            edge_num_r++;
        }
    }
}

/**
 * @brief 根据 Search() 求出的 mid_points 计算转向控制中心
 * @note 使用加权平均法，以高度为权重，计算中线点横坐标的平均值
 */
void calcTurningCenter(void)
{
    if(mid_point_num == 0)
    {
        return;
    }

    int weight_sum = 0;
    int weighted_sum = 0;

    for(int i = 0; i < mid_point_num; i++)
    {
        // 限制计算行数
        if(mid_points[i].x > TURN_HEIGHT)
        {
            break;
        }
        // 以高度为权重，加一是为了在只有一个点时仍能求出有效转向中心
        int weight = mid_points[i].x + 1;
        weight_sum += weight;
        weighted_sum += weight * mid_points[i].y;
    }
    // 防止除 0
    if(weight_sum > 0)
    {
        turning_center = weighted_sum / weight_sum;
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
    // cv::cvtColor(binaryFrame, display, cv::COLOR_GRAY2BGR); // 在二值化图像上绘制
    cv::cvtColor(grayFrame, display, cv::COLOR_GRAY2BGR); // 在灰度图上绘制
    #else
    // cv::cvtColor(g_binary_frame, display, cv::COLOR_GRAY2BGR); // 在二值化图像上绘制
    cv::cvtColor(g_gray_frame, display, cv::COLOR_GRAY2BGR); // 在灰度图上绘制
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
    //斑马线提示
    if(g_zebra_flag)
{
    cv::putText(display, "ZEBRA", cv::Point(5, 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
}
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
    if(Camera_Init() != 0)
    {
        return -1;
    }
    turning_center = IMAGE_CENTER_X;
    
    g_zebra_flag = 0;   // 新增
    g_zebra_line = 0;   // 新增
     g_zebra_top = -1;
    g_zebra_bottom = -1;
    return 0;
}

/**
 * @brief 采集一帧图像并完成图像处理。
 * @retval 0 成功。
 * @retval -1 失败。
 */
int Image_Update(void)
{
    // 采集图像
    if(Camera_ReadFrame(&g_raw_frame) != 0 || g_raw_frame.empty())
    {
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
