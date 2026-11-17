from pathlib import Path
import re

folder = Path('outputs/巡线抗干扰')
code = (folder / 'image.cpp').read_text(encoding='utf-8')
code = code[:code.index('void Image_DrawOverlay(void)')]
code = re.sub(r'^#include .*$', '', code, flags=re.M)
code = re.sub(r'^static cv::Mat .*$', '', code, flags=re.M)
prefix = '''#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#define MAX_VIDEO_LINE 97
#define MAX_VIDEO_POINT 160
#define MAX_EDGE_POINT_NUM 256
#define MAX_MID_POINT_NUM 256
#define MAX_WHITE_BLOCK_NUM 80
#define IMAGE_CENTER_X 80
#define TURNING_CALC_HEIGHT 60
struct ImagePoint { int x; int y; };
'''
tests = r'''
int failures = 0, cases = 0;
void check(bool ok, const char *name) {
    cases++; printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if(!ok) failures++;
}
void road(int bend = 0) {
    memset(IMG, 0, sizeof(IMG)); binary_threshold = 130;
    for(int r=0;r<IMG_H;r++) {
        int shift = bend ? (r*r/600) : 0;
        for(int c=20+shift;c<=139+shift && c<IMG_W;c++) IMG[r][c]=230;
    }
}
void stripes(int n, int bottom, int width, int tilt=0) {
    for(int r=bottom;r<bottom+12;r++)
        for(int k=0;k<n;k++) for(int j=0;j<width;j++)
            IMG[r][35+k*12+j+(tilt ? (r-bottom)/4 : 0)]=10;
}
bool straight() {
    if(mid_point_num < 60) return false;
    for(int i=0;i<mid_point_num;i++)
        if(abs(mid_points[i].y-79)>1) return false;
    return true;
}
void ring(int center) {
    for(int r=0;r<IMG_H;r++) for(int c=0;c<IMG_W;c++) {
        int d=(r-center)*(r-center)+(c-72)*(c-72);
        if(d>=36 && d<=100) IMG[r][c]=10;
    }
}
int main() {
    road(); Search(); check(straight(), "clean straight");
    int ns[]={3,4,8}, bottoms[]={0,25,60}, widths[]={2,5};
    for(int n : ns) for(int bottom : bottoms) for(int width : widths) {
        road(); stripes(n,bottom,width); Search();
        char name[100]; snprintf(name,sizeof(name),"stripe n=%d row=%d width=%d",n,bottom,width);
        check(zebra_detected && straight(),name);
    }
    road(); stripes(5,30,4,1); Search(); check(zebra_detected && straight(),"slanted stripes");
    road(); stripes(4,25,4);
    for(int r=0;r<IMG_H;r++) for(int c=150;c<IMG_W;c++) IMG[r][c]=230;
    Search(); bool exterior=false;
    for(int r=0;r<IMG_H;r++) for(int c=140;c<150;c++) exterior |= zebra_mask[r][c];
    check(!exterior && straight(),"outside white island stays disconnected");
    road(); stripes(4,25,4); uint8_t saved[IMG_H][IMG_W]; memcpy(saved,IMG,sizeof(IMG));
    Search(); check(memcmp(saved,IMG,sizeof(IMG))==0,"input pixels unchanged");
    road(); Search(); check(!zebra_detected && straight(),"zebra mask resets next frame");
    target_confirm_frames=0;
    for(int frame=1;frame<=3;frame++) {
        road(); ring(35); Search();
        check(straight() && target_detected==(frame==3),"ring immediate geometry / delayed report");
    }
    road(); Search(); check(!target_detected,"ring report resets on loss");
    road(); ring(3); Search(); check(straight(),"bottom clipped ring");
    road(); for(int r=30;r<42;r++) for(int c=0;c<50;c++) IMG[r][c]=0;
    Search(); bool outside=false;
    for(int r=30;r<42;r++) for(int c=0;c<50;c++) outside |= zebra_mask[r][c] || target_mask[r][c];
    check(!outside,"boundary-connected block not erased");
    road(); for(int c=35;c<100;c+=12) IMG[30][c]=0;
    Search(); check(!zebra_detected,"single row noise rejected");
    road(1); Search(); bool masks=false;
    for(int r=0;r<IMG_H;r++) for(int c=0;c<IMG_W;c++) masks |= zebra_mask[r][c] || target_mask[r][c];
    check(!masks,"curved boundary not erased");
    road(); stripes(4,25,4); ring(65); Search(); check(straight(),"ring and zebra in same frame");
    memset(IMG,0,sizeof(IMG)); Search();
    check(mid_point_num==0 && !target_detected && target_confirm_frames==0,"empty frame clears confirmation");
    printf("%d/%d passed\n",cases-failures,cases);
    return failures ? 1 : 0;
}
'''
(folder / 'algorithm_test.cpp').write_text(prefix+code+tests, encoding='utf-8')
