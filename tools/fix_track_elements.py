from pathlib import Path

source = Path('C:/Users/innovation/xwechat_files/wxid_mn2g9l7yk1eu12_5e89/temp/RWTemp/2026-10/e7b0d9d00570a908930a4b9e10c6fdf5/image(4).cpp')
out = Path('outputs/巡线抗干扰/image.cpp')
text = source.read_text(encoding='utf-8-sig')
text = text.replace('static bool zebra_detected = false;', '''static bool zebra_detected = false;
// Only the reporting flag is debounced; geometry masks always use this frame.
static unsigned target_confirm_frames = 0;
static const unsigned TARGET_CONFIRM_FRAMES = 3;''', 1)
text = text.replace('int count = target_flood(rays[0]/IMG_W, rays[0]%IMG_W, false, black_seen, queue, border);', '''// Fill actual OTSU-black pixels, not local-threshold texture halos.
            if(IMG[rays[0]/IMG_W][rays[0]%IMG_W] > binary_threshold) continue;
            int count = target_flood(rays[0]/IMG_W, rays[0]%IMG_W, false, black_seen, queue, border, true);''', 1)
text = text.replace('            // 环闭合性：', '''            // A complete ring needs both vertical rays. Only bottom-clipped
            // rings may lack the near-side ray (row zero is nearest the car).
            if(rays[3] < 0 || (rays[2] < 0 && min_r != 0)) continue;

            // 环闭合性：''', 1)
start = text.index('/**\n * @brief 斑马线识别补线')
end = text.index('/**\n * @brief 图像处理主函数', start)
text = text[:start] + '''// Repeated black stripes must be bounded by substantial white runs.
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
    for(int row = 0; row < IMG_H; row++)
    {
        if(!candidate[row]) continue;
        // Require a neighbouring row with the same band, rejecting isolated noise.
        bool supported = false;
        for(int r = MAX(0, row - 1); r <= MIN(IMG_H - 1, row + 1); r++)
            if(r != row && candidate[r] &&
               abs(first[r] - first[row]) <= 3 && abs(last[r] - last[row]) <= 3)
                supported = true;
        if(!supported) continue;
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

''' + text[end:]
text = text.replace('    variable_init();\n    prepare_element_binary();', '    variable_init();\n    search_near_valid = false;\n    prepare_element_binary();', 1)
text = text.replace('                // 如果第一行没有白块，则可以判定为出界\n                return;', '                // 如果第一行没有白块，则可以判定为出界\n                target_confirm_frames = 0;\n                return;', 1)
needle = '    // 赛道中线计算\n'
text = text.replace(needle, '''    if(target_detected)
        target_confirm_frames = MIN(target_confirm_frames + 1, TARGET_CONFIRM_FRAMES);
    else
        target_confirm_frames = 0;
    target_detected = target_confirm_frames >= TARGET_CONFIRM_FRAMES;

''' + needle, 1)
text = text.replace('@retval 非 0 表示当前帧识别到圆环，0 表示未识别到。', '@retval 非 0 表示连续三帧检出圆环；本帧丢失立即清零。')
text = text.replace('int Image_Init(void)\n{', 'int Image_Init(void)\n{\n    target_confirm_frames = 0;\n    target_detected = zebra_detected = false;', 1)
text = text.replace('if(Camera_ReadFrame(&g_raw_frame) != 0 || g_raw_frame.empty())\n    {', 'if(Camera_ReadFrame(&g_raw_frame) != 0 || g_raw_frame.empty())\n    {\n        target_confirm_frames = 0;\n        target_detected = zebra_detected = false;', 1)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text, encoding='utf-8')
print(out.resolve())
