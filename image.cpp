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
static bool search_near_mid(void);  // 单边缺失时，用可靠中线趋势连续预测
static bool search_crossroad_mid(void); // 十字路口补线模块
static int search_median(int a, int b, int c);
static bool search_near_valid = false;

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

    // 赛道中线计算
    // 先按原方法计算中线；没有确认弯道时，保留该结果。

    mid_point_num = MIN(edge_num_l, MAX_MID_POINT_NUM);
    for(int i = 0; i < mid_point_num; i++)
    {
        mid_points[i].x = edge_l[i].x;
        mid_points[i].y = (edge_l[i].y + edge_r[i].y) / 2;
    }
    // 十字路口补线：四角完整时连接上下角点；车身进入十字后，从上角向外延伸。
    if(search_crossroad_mid())
    {
        return;
    }
    // 近弯单边补偿；远弯信息充分时，仍优先使用完整曲线。
    search_near_valid = search_near_mid();
    // 弯道优化：近段按行、远段按列，在过渡区域拟合曲线。
    search_curve_mid();
}

static int search_transition(const int *values, int count, int begin, int end,
                             int direction, int min_change, int window)
{
    begin = MAX(1, begin);
    end = MIN(count - 1, end);
    for(int i = begin; i <= end; i++)
    {
        int before = values[MAX(0, i - window)];
        int after = values[MIN(count - 1, i + window)];
        if(direction * (after - before) < min_change)
        {
            continue;
        }
        int best = i;
        int best_score = 0;
        for(int j = MAX(1, i - window); j <= MIN(count - 1, i + window); j++)
        {
            int score = direction * (values[j] - values[j - 1]);
            if(score > best_score)
            {
                best_score = score;
                best = j;
            }
        }
        return best;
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
    int y = (int)(a.y + t * (b.y - a.y) + 0.5f);
    return MAX(0, MIN(IMG_W - 1, y));
}

static int search_cross_boundary(int line, int y, int side)
{
    y = MAX(0, MIN(IMG_W - 1, y));
    if(IS_WHITE(line, y))
    {
        return y;
    }
    for(int offset = 1; offset <= MAX(3, IMG_W / 20); offset++)
    {
        int next = y + side * offset;
        if(next >= 0 && next < IMG_W && IS_WHITE(line, next))
        {
            return next;
        }
    }
    return y;
}

static bool search_save_crossroad(ImagePoint left_low, ImagePoint left_up,
                                  ImagePoint right_low, ImagePoint right_up,
                                  bool lower_corners_visible)
{
    int row_num = MIN(MIN(edge_num_l, edge_num_r), MIN(MAX_EDGE_POINT_NUM, MAX_MID_POINT_NUM));
    static ImagePoint new_l[MAX_EDGE_POINT_NUM];
    static ImagePoint new_r[MAX_EDGE_POINT_NUM];
    static ImagePoint new_mid[MAX_MID_POINT_NUM];
    int new_num = 0;
    int last_mid = -1;

    for(int i = 0; i < row_num; i++)
    {
        int line = edge_l[i].x;
        int left_y = edge_l[i].y;
        int right_y = edge_r[i].y;
        bool use_left = line >= left_low.x && line <= left_up.x;
        bool use_right = line >= right_low.x && line <= right_up.x;

        if(use_left)
        {
            left_y = search_interp(left_low, left_up, line);
        }
        if(use_right)
        {
            right_y = search_interp(right_low, right_up, line);
        }
        if(use_left || use_right)
        {
            if(!use_left)
            {
                left_y = search_interp(left_low, left_up, line);
            }
            if(!use_right)
            {
                right_y = search_interp(right_low, right_up, line);
            }
            left_y = search_cross_boundary(line, left_y, 1);
            right_y = search_cross_boundary(line, right_y, -1);
        }

        if(right_y - left_y < MAX(6, IMG_W / 18))
        {
            break;
        }
        int mid = (left_y + right_y) / 2;
        if(mid < 0 || mid >= IMG_W || !IS_WHITE(line, mid))
        {
            if(use_left || use_right)
            {
                break;
            }
            continue;
        }
        if(!lower_corners_visible && line > MAX(left_up.x, right_up.x) && last_mid >= 0 &&
           abs(mid - last_mid) > MAX(8, IMG_W / 12))
        {
            break;
        }
        new_l[new_num].x = line;
        new_l[new_num].y = left_y;
        new_r[new_num].x = line;
        new_r[new_num].y = right_y;
        new_mid[new_num].x = line;
        new_mid[new_num].y = mid;
        last_mid = mid;
        new_num++;
    }

    if(new_num < MAX(8, IMG_H / 8))
    {
        return false;
    }
    for(int i = 0; i < new_num; i++)
    {
        edge_l[i] = new_l[i];
        edge_r[i] = new_r[i];
        mid_points[i] = new_mid[i];
    }
    edge_num_l = new_num;
    edge_num_r = new_num;
    mid_point_num = new_num;
    return true;
}

/**
 * @brief 十字路口补线。
 *
 * 行号 x 从车身近处向远处递增；列号 y 从左到右递增。
 */
static bool search_crossroad_mid(void)
{
    int row_num = MIN(edge_num_l, edge_num_r);
    if(row_num < MAX(12, IMG_H / 6))
    {
        return false;
    }

    static int row_l[IMG_H], row_r[IMG_H], smooth_l[IMG_H], smooth_r[IMG_H];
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

    const int window = MAX(3, IMG_H / 28);
    const int corner_gap = MAX(5, IMG_H / 14);
    const int jump = MAX(8, IMG_W / 12);
    const int frame_margin = MAX(3, IMG_W / 32);
    const int pair_gap = 3 * window;
    int search_end = row_num - 1 - window;

    int left_low_index = search_transition(smooth_l, row_num, window, search_end, -1, jump, window);
    int right_low_index = search_transition(smooth_r, row_num, window, search_end, 1, jump, window);
    if(left_low_index >= 0 && right_low_index >= 0 &&
       abs(left_low_index - right_low_index) <= pair_gap)
    {
        int upper_begin = MAX(left_low_index, right_low_index) + corner_gap;
        int left_up_index = search_transition(smooth_l, row_num, upper_begin, search_end, 1, jump, window);
        int right_up_index = search_transition(smooth_r, row_num, upper_begin, search_end, -1, jump, window);
        if(left_up_index >= 0 && right_up_index >= 0 &&
           abs(left_up_index - right_up_index) <= pair_gap)
        {
            int low_line = MAX(left_low_index, right_low_index);
            int up_line = MIN(left_up_index, right_up_index);
            int near_width = row_r[MAX(0, low_line - window)] - row_l[MAX(0, low_line - window)] + 1;
            int wide_line = MIN(row_num - 1, low_line + window);
            int wide_width = row_r[wide_line] - row_l[wide_line] + 1;
            int far_width = row_r[MIN(row_num - 1, up_line + window)] -
                row_l[MIN(row_num - 1, up_line + window)] + 1;
            if(up_line > low_line + corner_gap && wide_width - near_width >= jump &&
               wide_width - far_width >= jump / 2)
            {
                ImagePoint left_low = edge_l[MAX(0, left_low_index - 1)];
                ImagePoint right_low = edge_r[MAX(0, right_low_index - 1)];
                ImagePoint left_up = edge_l[left_up_index];
                ImagePoint right_up = edge_r[right_up_index];
                if(left_low.y < right_low.y && left_up.y < right_up.y)
                {
                    return search_save_crossroad(left_low, left_up, right_low, right_up, true);
                }
            }
        }
    }

    // 已经处在十字内部时，近端下角在图像外，只保留上方两角并向近端外侧延伸。
    int left_up_index = search_transition(smooth_l, row_num, window, search_end, 1, jump, window);
    int right_up_index = search_transition(smooth_r, row_num, window, search_end, -1, jump, window);
    if(left_up_index < 0 || right_up_index < 0 ||
       abs(left_up_index - right_up_index) > pair_gap)
    {
        return false;
    }
    int upper_line = MAX(left_up_index, right_up_index);
    int bottom_width = row_r[0] - row_l[0] + 1;
    int upper_width = row_r[upper_line] - row_l[upper_line] + 1;
    bool bottom_wide = row_l[0] <= frame_margin && row_r[0] >= IMG_W - 1 - frame_margin;
    bottom_wide = bottom_wide || bottom_width - upper_width >= MAX(jump, IMG_W / 5);
    if(!bottom_wide || upper_line < corner_gap)
    {
        return false;
    }

    ImagePoint left_low = {0, row_l[0] <= frame_margin ? 0 : row_l[0]};
    ImagePoint right_low = {0, row_r[0] >= IMG_W - 1 - frame_margin ? IMG_W - 1 : row_r[0]};
    ImagePoint left_up = edge_l[left_up_index];
    ImagePoint right_up = edge_r[right_up_index];
    if(left_up.y >= right_up.y || right_low.y - left_low.y < upper_width)
    {
        return false;
    }
    return search_save_crossroad(left_low, left_up, right_low, right_up, false);
}

/**
 * @brief 单边缺失时，从可靠中线连续预测，不在单双边之间逐行切换取中点。
 * @note 参考半宽只用于初始定位、边界移动量和安全余量；相机或 ROI 改变后必须重新标定。
 */
static bool search_near_mid(void)
{
    // -1 表示参考图该行被裁切，没有可靠半宽。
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

    mid_point_num = 0;
    bool predicting = false;
    float position = 0;
    float velocity = 0;
    int previous_line = -1;
    int previous_left = 0;
    int previous_right = IMG_W - 1;
    bool previous_left_valid = false;
    bool previous_right_valid = false;
    float previous_real_mid = 0;
    int previous_real_line = -1;
    int stable_real_num = 0;
    const int frame_margin = MAX(3, IMG_W / 32);
    for(int i = 0; i < row_num && mid_point_num < MAX_MID_POINT_NUM; i++)
    {
        int line = edge_l[i].x;
        bool left_valid = edge_l[i].y > 0;
        bool right_valid = edge_r[i].y < IMG_W - 1;
        if(!left_valid && !right_valid)
        {
            break; // 两侧都没有真实边界，不能确定引导线。
        }

        int lost_side = left_valid && !right_valid ? 1 : (!left_valid && right_valid ? -1 : 0);
        bool persistent_loss = false;
        if(lost_side != 0)
        {
            int cover_num = 0;
            for(int k = 0; k < 3 && i + k < row_num; k++)
            {
                bool next_left_valid = edge_l[i + k].y > 0;
                bool next_right_valid = edge_r[i + k].y < IMG_W - 1;
                int next_lost_side = next_left_valid && !next_right_valid ? 1 :
                    (!next_left_valid && next_right_valid ? -1 : 0);
                if(next_lost_side != lost_side)
                {
                    break;
                }
                cover_num++;
            }
            persistent_loss = cover_num >= 3;
        }

        bool measured_valid = false;
        float measured_mid = 0;
        if(left_valid && right_valid)
        {
            measured_mid = (edge_l[i].y + edge_r[i].y) / 2.0f;
            measured_valid = true;
        }
        else if(line >= 0 && line < 97 && half_width[line] >= 0)
        {
            // 仅在没有历史中线时提供预测初值；进入预测后不再用它直接生成中点。
            measured_mid = left_valid ? edge_l[i].y + half_width[line] : edge_r[i].y - half_width[line];
            measured_valid = measured_mid >= 0 && measured_mid <= IMG_W - 1;
        }
        if(!measured_valid)
        {
            if(mid_point_num > 0)
            {
                break;
            }
            continue;
        }

        if(mid_point_num == 0)
        {
            if(lost_side != 0 && !persistent_loss)
            {
                continue;
            }
            position = measured_mid;
            predicting = lost_side != 0;
            if(left_valid && right_valid)
            {
                previous_real_mid = measured_mid;
                previous_real_line = line;
            }
        }
        else
        {
            int line_step = MAX(1, line - previous_line);
            if(!predicting && lost_side == 0)
            {
                if(previous_real_line >= 0)
                {
                    float measured_velocity = (measured_mid - previous_real_mid) /
                        MAX(1, line - previous_real_line);
                    velocity = 0.65f * velocity + 0.35f * measured_velocity;
                }
                position = measured_mid;
                previous_real_mid = measured_mid;
                previous_real_line = line;
                stable_real_num = 0;
            }
            else
            {
                if(!predicting)
                {
                    if(!persistent_loss)
                    {
                        break; // 孤立触边不启动预测，避免把噪声延伸成弯道。
                    }
                    predicting = true;
                    stable_real_num = 0;
                }

                // 先按上一时刻的位置和速度预测；单边只校正速度，不重新计算绝对中点。
                float predicted = position + velocity * line_step;
                if(lost_side == 1 && previous_left_valid && half_width[line] >= 0 &&
                   previous_line >= 0 && half_width[previous_line] >= 0)
                {
                    float measured_velocity = (edge_l[i].y - previous_left +
                        half_width[line] - half_width[previous_line]) / line_step;
                    float change = MAX(-0.5f, MIN(0.5f, measured_velocity - velocity));
                    velocity += 0.45f * change;
                    predicted = position + velocity * line_step;
                }
                else if(lost_side == -1 && previous_right_valid && half_width[line] >= 0 &&
                        previous_line >= 0 && half_width[previous_line] >= 0)
                {
                    float measured_velocity = (edge_r[i].y - previous_right -
                        half_width[line] + half_width[previous_line]) / line_step;
                    float change = MAX(-0.5f, MIN(0.5f, measured_velocity - velocity));
                    velocity += 0.45f * change;
                    predicted = position + velocity * line_step;
                }

                if(lost_side == 0)
                {
                    // 双边恢复后先小幅拉回；连续稳定后才交还给真实中点，避免再次折线。
                    float residual = measured_mid - predicted;
                    float correction = MAX(-0.75f, MIN(0.75f, 0.18f * residual));
                    position = predicted + correction;
                    if(previous_real_line >= 0)
                    {
                        float measured_velocity = (measured_mid - previous_real_mid) /
                            MAX(1, line - previous_real_line);
                        float change = MAX(-0.5f, MIN(0.5f, measured_velocity - velocity));
                        velocity += 0.25f * change;
                    }
                    previous_real_mid = measured_mid;
                    previous_real_line = line;
                    stable_real_num = fabsf(residual) < 2.0f ? stable_real_num + 1 : 0;
                    if(stable_real_num >= 6)
                    {
                        predicting = false;
                        position = measured_mid;
                    }
                }
                else
                {
                    position = predicted;
                    stable_real_num = 0;
                }
            }
        }

        if(position < 0 || position > IMG_W - 1)
        {
            break;
        }
        if(predicting)
        {
            if(position < frame_margin || position > IMG_W - 1 - frame_margin)
            {
                break;
            }
            if(line >= 0 && line < 97 && half_width[line] >= 0)
            {
                float min_clearance = MAX(3.0f, 0.65f * half_width[line]);
                if((left_valid && position - edge_l[i].y < min_clearance) ||
                   (right_valid && edge_r[i].y - position < min_clearance))
                {
                    break; // 预测已贴近可见边界，宁可提前结束也不输出危险终点。
                }
            }
        }

        int mid = (int)(position + 0.5f);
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
        mid_point_num++;

        previous_line = line;
        previous_left = edge_l[i].y;
        previous_right = edge_r[i].y;
        previous_left_valid = left_valid;
        previous_right_valid = right_valid;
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

static SearchPoint search_column_mid(const int *column_start, const int *column_end,
                                     const int *column_y, const uint8_t *column_virtual,
                                     int expected_width, int column_num, int index, int min_width)
{
    float sum = 0;
    float weight_sum = 0;
    for(int offset = -2; offset <= 2; offset++)
    {
        int current = index + offset;
        if(current < 0 || current >= column_num)
        {
            continue;
        }
        int width = column_end[current] - column_start[current] + 1;
        if(width < min_width)
        {
            continue;
        }
        float center = (column_start[current] + column_end[current]) / 2.0f;
        if(column_virtual[current] == 1)
        {
            center = column_end[current] - (expected_width - 1) / 2.0f;
        }
        else if(column_virtual[current] == 2)
        {
            center = column_start[current] + (expected_width - 1) / 2.0f;
        }
        float weight = offset == 0 ? 4.0f : (abs(offset) == 1 ? 2.0f : 1.0f);
        sum += weight * center;
        weight_sum += weight;
    }
    SearchPoint point;
    point.x = weight_sum > 0 ? sum / weight_sum :
        (column_virtual[index] == 1 ? column_end[index] - (expected_width - 1) / 2.0f :
        (column_virtual[index] == 2 ? column_start[index] + (expected_width - 1) / 2.0f :
        (column_start[index] + column_end[index]) / 2.0f));
    point.y = (float)column_y[index];
    return point;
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
    const int column_width_min = MAX(5, IMG_H / 20);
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

    // 远段逐列搜索上下边界。这里 x 向上，所以 start 为下边界，end 为上边界。
    // 当远端弯道被画面边缘裁掉时，参考车端补线思路，用转折处宽度虚拟缺失边界。
    static int column_start[IMG_W], column_end[IMG_W], column_y[IMG_W];
    static uint8_t column_virtual[IMG_W];
    int column_num = 0;
    int bend_width = column_width_min;
    if(turn_line >= 0)
    {
        int corner_y = turn_direction > 0 ? smooth_r[turn_line] : smooth_l[turn_line];
        bend_width = MIN(IMG_H - 1, MAX(column_width_min, row_r[turn_line] - row_l[turn_line] + 1));
        for(int y = corner_y + turn_direction * window; y >= 0 && y < IMG_W; y += turn_direction)
        {
            int best_start = -1;
            int best_end = -1;
            uint8_t best_virtual = 0;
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
                int width = end - start + 1;
                uint8_t is_virtual = 0; // 1: 下边界缺失，2: 上边界缺失
                if(start == 0 && end > start)
                {
                    start = MAX(0, end - bend_width + 1);
                    is_virtual = 1;
                }
                else if(end == IMG_H - 1 && end > start)
                {
                    end = MIN(IMG_H - 1, start + bend_width - 1);
                    is_virtual = 2;
                }
                width = end - start + 1;
                if(width < column_width_min || start < turn_line - window)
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
                    best_virtual = is_virtual;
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
            column_y[column_num] = y;
            column_virtual[column_num++] = best_virtual;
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
    if(search_near_valid)
    {
        for(int i = 0; i < mid_point_num && mid_points[i].x <= near_line; i++)
        {
            SearchPoint point = {(float)mid_points[i].x, (float)mid_points[i].y};
            if(!search_white(point.x, point.y))
            {
                break;
            }
            if(point_num > 0 && !search_segment(points[point_num - 1], point))
            {
                break;
            }
            points[point_num++] = point;
        }
        // 输出数组很小时预测线可能不足以估计切向；此时只用丢边前的真实双边中点补足拟合输入。
        if(point_num < window + 1)
        {
            point_num = 0;
            for(int i = 0; i <= near_line; i++)
            {
                if(row_l[i] == 0 || row_r[i] == IMG_W - 1)
                {
                    break;
                }
                SearchPoint point = {(float)i, (row_l[i] + row_r[i]) / 2.0f};
                if(point_num > 0 && !search_segment(points[point_num - 1], point))
                {
                    break;
                }
                points[point_num++] = point;
            }
        }
    }
    else
    {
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
    }

    bool curve_valid = false;
    bool fallback_valid = false;
    if(column_num >= column_min && point_num >= window + 1)
    {
        SearchPoint p[4];
        p[0] = points[point_num - 1];
        p[3] = search_column_mid(column_start, column_end, column_y, column_virtual,
            bend_width, column_num, column_join, column_width_min);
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
        float end_clearance = MIN(p[3].x - column_start[column_join], column_end[column_join] - p[3].x);
        bool curve_from_virtual = false;
        for(int i = column_join; i < column_num; i++)
        {
            if(column_virtual[i])
            {
                curve_from_virtual = true;
                break;
            }
        }
        curve_valid = distance > 1 && dx > 0 && dy * turn_direction > 0 && end_clearance >= 2.0f;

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
            int width = column_end[i] - column_start[i] + 1;
            if(width < column_width_min)
            {
                break;
            }
            SearchPoint point = search_column_mid(column_start, column_end, column_y, column_virtual,
                bend_width, column_num, i, column_width_min);
            float clearance = MIN(point.x - column_start[i], column_end[i] - point.x);
            int frame_margin = MAX(3, IMG_W / 32);
            if((turn_direction > 0 && point.y > IMG_W - 1 - frame_margin) ||
               (turn_direction < 0 && point.y < frame_margin))
            {
                break;
            }
            if(clearance < 2.0f || !search_white(point.x, point.y) ||
               !search_segment(points[point_num - 1], point))
            {
                break;
            }
            points[point_num++] = point;
        }
        if(!curve_valid)
        {
            point_num = near_num; // 验证失败，仅输出已确认的近段。
        }
        else if(curve_from_virtual)
        {
            fallback_valid = true; // 单边宽度预测得到的远段，不标记为完整实测曲线。
            curve_valid = false;
        }
    }

    if(!curve_valid && !fallback_valid && column_num >= column_min && point_num > 0)
    {
        int start = column_join >= 0 ? column_join : 0;
        int before_fallback = point_num;
        bool predicting = false;
        float predicted_x = points[point_num - 1].x;
        float velocity = 0;
        int previous_column = -1;
        // 用已有中线末段估计每前进一列时的纵向位移，作为远端预测初值。
        for(int i = point_num - 2; i >= 0; i--)
        {
            float progress = (points[point_num - 1].y - points[i].y) * turn_direction;
            if(progress >= 2.0f)
            {
                velocity = (points[point_num - 1].x - points[i].x) / progress;
                break;
            }
        }
        velocity = MAX(-1.5f, MIN(1.5f, velocity));
        const int frame_margin = MAX(3, IMG_W / 32);
        for(int i = start; i < column_num && point_num < 5 * (IMG_H + IMG_W) + 4; i++)
        {
            int width = column_end[i] - column_start[i] + 1;
            if(width < column_width_min)
            {
                break;
            }
            int column_step = previous_column >= 0 ?
                MAX(1, abs(column_y[i] - column_y[previous_column])) :
                MAX(1, (int)fabsf(column_y[i] - points[point_num - 1].y));
            bool virtual_now = column_virtual[i] != 0;
            SearchPoint point;
            if(!predicting && !virtual_now)
            {
                point = search_column_mid(column_start, column_end, column_y, column_virtual,
                    bend_width, column_num, i, column_width_min);
                float progress = (point.y - points[point_num - 1].y) * turn_direction;
                if(progress > 0.5f)
                {
                    float measured_velocity = (point.x - points[point_num - 1].x) / progress;
                    velocity = 0.65f * velocity + 0.35f * MAX(-1.5f, MIN(1.5f, measured_velocity));
                }
                predicted_x = point.x;
            }
            else
            {
                predicting = true;
                if(previous_column >= 0 && virtual_now)
                {
                    int current_boundary = column_virtual[i] == 1 ? column_end[i] : column_start[i];
                    int previous_boundary = column_virtual[i] == 1 ?
                        column_end[previous_column] : column_start[previous_column];
                    float measured_velocity = (current_boundary - previous_boundary) /
                        (float)column_step;
                    float change = MAX(-0.35f, MIN(0.35f, measured_velocity - velocity));
                    velocity += 0.4f * change;
                }
                predicted_x += velocity * column_step;
                point.x = predicted_x;
                point.y = (float)column_y[i];
                if(!virtual_now)
                {
                    // 边界恢复时只缓慢校正预测，不再立即切回左右边界中点。
                    SearchPoint observed = search_column_mid(column_start, column_end, column_y,
                        column_virtual, bend_width, column_num, i, column_width_min);
                    float correction = MAX(-0.75f, MIN(0.75f, 0.15f * (observed.x - point.x)));
                    point.x += correction;
                    predicted_x = point.x;
                }
            }

            float clearance = MIN(point.x - column_start[i], column_end[i] - point.x);
            if((turn_direction > 0 && point.y > IMG_W - 1 - frame_margin) ||
               (turn_direction < 0 && point.y < frame_margin))
            {
                break;
            }
            if(predicting)
            {
                if(point.x < frame_margin || point.x > IMG_H - 1 - frame_margin)
                {
                    break;
                }
                if(column_virtual[i] == 1)
                {
                    clearance = column_end[i] - point.x;
                }
                else if(column_virtual[i] == 2)
                {
                    clearance = point.x - column_start[i];
                }
            }
            if(clearance < 3.0f || !search_white(point.x, point.y) ||
               !search_segment(points[point_num - 1], point))
            {
                break;
            }
            points[point_num++] = point;
            previous_column = i;
        }
        fallback_valid = point_num > before_fallback;
    }

    if(!curve_valid && !fallback_valid && search_near_valid)
    {
        return; // 远弯证据不足时，保留单边补偿结果和原始边界。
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
        if(curve_valid || fallback_valid)
        {
            for(int i = 0; i < column_num; i++)
            {
                bool upper = (side == 0 && turn_direction > 0) || (side == 1 && turn_direction < 0);
                if((upper && (column_virtual[i] & 2)) || (!upper && (column_virtual[i] & 1)))
                {
                    continue; // 虚拟边界只辅助预测，不对外伪装成真实边界。
                }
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
