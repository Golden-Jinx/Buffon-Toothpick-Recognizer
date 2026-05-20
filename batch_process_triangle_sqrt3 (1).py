
import cv2
import numpy as np
import os
import glob
from datetime import datetime
import pandas as pd


# ========== 配置区域 ==========
INPUT_FOLDER = r"C:\Users\34245\Desktop\buffon's needle data"
OUTPUT_FOLDER = r"C:\Users\34245\Desktop\buffon's needle data\triangle_results"
OUTPUT_EXCEL = r"C:\Users\34245\Desktop\buffon's needle data\triangle_sqrt3_results.xlsx"

# 实验参数
NEEDLE_LENGTH_CM = 6.45  # ℓ
TRIANGLE_EDGE_CM = 7.5   # d (建议 d ≥ 2ℓ/√3 ≈ 7.45)


def stretch_to_tips(mask, p1, p2, px_per_cm):
    """针对牙签尖端收缩的问题，顺着直线方向向外探测"""
    h, w = mask.shape
    direction = p2 - p1
    dist = np.linalg.norm(direction)
    if dist < 1: return p1, p2
    unit_vec = direction / dist
    max_step = int(0.8 * px_per_cm)

    def probe(start_pt, vec):
        curr = start_pt.copy()
        last_valid = start_pt.copy()
        consecutive_gap = 0
        for _ in range(max_step):
            curr += vec
            ix, iy = int(curr[0]), int(curr[1])
            if 0 <= ix < w and 0 <= iy < h:
                if mask[iy, ix] > 0:
                    last_valid = curr.copy()
                    consecutive_gap = 0
                else:
                    consecutive_gap += 1
                    if consecutive_gap > 4:
                        break
            else:
                break
        return last_valid

    new_p1 = probe(p1, -unit_vec)
    new_p2 = probe(p2, unit_vec)
    return new_p1, new_p2


def count_line_intersections(p1, p2, lines):
    """
    计算一根针与一组平行线的交点数
    
    参数：
        p1, p2: 针的两个端点
        lines: 平行线列表，每条线由 (a, b, c) 表示，方程为 ax + by + c = 0
    
    返回：
        交点总数
    """
    x1, y1 = p1
    x2, y2 = p2
    
    count = 0
    for a, b, c in lines:
        # 计算两个端点到直线的符号距离
        d1 = a * x1 + b * y1 + c
        d2 = a * x2 + b * y2 + c
        
        # 如果异号（包括一个为0），说明针穿过这条线
        if d1 * d2 <= 0:
            count += 1
    
    return count


def generate_triangle_grid_lines(W, H, d_px):
    """
    生成三角形网格的三组平行线
    
    参数：
        W, H: 图像宽高
        d_px: 三角形边长（像素）
    
    返回：
        三个列表，每个列表包含一组平行线的参数 (a, b, c)
    """
    # 三角形网格的垂直间距
    s_px = (np.sqrt(3) / 2) * d_px
    
    # 三组平行线的方向（0°, 60°, 120°）
    directions = [
        (0, np.pi/3, 2*np.pi/3),  # 弧度
    ]
    
    all_lines = []
    
    # 第一组：水平线（0°）
    # 方程：y = k * s_px，即 0x + 1y - k*s_px = 0
    lines_group1 = []
    for y in np.arange(-H, 2*H, s_px):
        lines_group1.append((0, 1, -y))
    all_lines.append(lines_group1)
    
    # 第二组：60°方向的线
    # 方向向量：(cos 60°, sin 60°) = (0.5, √3/2)
    # 法向量：(-√3/2, 0.5)
    # 方程：-√3/2 * x + 0.5 * y = c
    lines_group2 = []
    a2, b2 = -np.sqrt(3)/2, 0.5
    # 间距在法向量方向上
    for k in np.arange(-int(W+H), int(W+H), s_px):
        lines_group2.append((a2, b2, -k))
    all_lines.append(lines_group2)
    
    # 第三组：120°方向的线
    # 方向向量：(cos 120°, sin 120°) = (-0.5, √3/2)
    # 法向量：(-√3/2, -0.5)
    lines_group3 = []
    a3, b3 = -np.sqrt(3)/2, -0.5
    for k in np.arange(-int(W+H), int(W+H), s_px):
        lines_group3.append((a3, b3, -k))
    all_lines.append(lines_group3)
    
    return all_lines


def draw_triangle_grid(img, d_px):
    """在图像上绘制三角形网格"""
    H, W = img.shape[:2]
    result = img.copy()
    
    s_px = (np.sqrt(3) / 2) * d_px
    
    # 绘制三组平行线
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # 红、绿、蓝
    
    # 第一组：水平线
    for y in np.arange(0, H, s_px):
        cv2.line(result, (0, int(y)), (W, int(y)), colors[0], 1)
    
    # 第二组：60°方向
    angle2 = np.pi / 3
    dx2, dy2 = np.cos(angle2), np.sin(angle2)
    # 从左边界和下边界开始
    for offset in np.arange(-H/dy2, W/dx2, s_px/dy2):
        x1 = int(offset)
        y1 = 0
        x2 = int(offset + H/dy2 * dx2)
        y2 = H
        if x1 < W and x2 >= 0:
            cv2.line(result, (max(0,x1), y1), (min(W,x2), y2), colors[1], 1)
    
    # 第三组：120°方向
    angle3 = 2 * np.pi / 3
    dx3, dy3 = np.cos(angle3), np.sin(angle3)
    for offset in np.arange(0, W-H*dx3/dy3, s_px/dy3):
        x1 = int(W + offset * dx3)
        y1 = 0
        x2 = int(W + offset * dx3 + H * dx3 / dy3)
        y2 = H
        if x1 < W and x2 >= 0:
            cv2.line(result, (min(W,x1), y1), (max(0,x2), y2), colors[2], 1)
    
    return result


def process_single_image_triangle(input_path, output_path):
    """
    处理单张图片（三角形网格法）
    
    返回: (total_needles, total_intersections, sqrt3_estimate, success)
    """
    img = cv2.imread(input_path)
    if img is None:
        print(f"  ❌ 无法读取图片")
        return 0, 0, 0, False

    H, W = img.shape[:2]
    
    # 每张图片独立计算比例
    W_cm, H_cm = (42.0, 29.7) if W > H else (29.7, 42.0)
    px_per_cm = (W / W_cm + H / H_cm) / 2.0
    
    target_len_px = NEEDLE_LENGTH_CM * px_per_cm
    merge_radius = 0.25 * px_per_cm
    d_px = TRIANGLE_EDGE_CM * px_per_cm  # 三角形边长（像素）

    # 1. 混合特征提取
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    mask_s = cv2.adaptiveThreshold(s_channel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 25, -2)
    mask_v = cv2.adaptiveThreshold(v_channel, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 25, 5)
    combined_mask = cv2.bitwise_or(mask_s, mask_v)

    # 2. 线段提取
    lines = cv2.HoughLinesP(combined_mask, 1, np.pi / 180, threshold=25,
                            minLineLength=int(target_len_px * 0.2), maxLineGap=20)
    
    if lines is None:
        print(f"  ⚠️  未检测到牙签")
        cv2.imwrite(output_path, img)
        return 0, 0, 0, True

    segs = [np.array([[l[0][0], l[0][1]], [l[0][2], l[0][3]]], dtype=np.float32) for l in lines]
    segs.sort(key=lambda s: np.linalg.norm(s[1] - s[0]), reverse=True)

    # 3. 物理坍缩合并
    merged_needles = []
    used = [False] * len(segs)

    for i in range(len(segs)):
        if used[i]: continue
        cluster = [segs[i]]
        used[i] = True

        p1_i, p2_i = segs[i][0], segs[i][1]
        vec_i = p2_i - p1_i
        dir_i = vec_i / (np.linalg.norm(vec_i) + 1e-6)

        for j in range(i + 1, len(segs)):
            if used[j]: continue
            p1_j, p2_j = segs[j][0], segs[j][1]

            dist1 = np.linalg.norm((p1_j - p1_i) - np.dot(p1_j - p1_i, dir_i) * dir_i)
            dist2 = np.linalg.norm((p2_j - p1_i) - np.dot(p2_j - p1_i, dir_i) * dir_i)

            vec_j = p2_j - p1_j
            cos_a = abs(np.dot(dir_i, vec_j / (np.linalg.norm(vec_j) + 1e-6)))

            if dist1 < merge_radius and dist2 < merge_radius and cos_a > 0.98:
                proj1 = np.dot(p1_j - p1_i, dir_i)
                proj2 = np.dot(p2_j - p1_i, dir_i)
                if max(proj1, proj2) > -1.0 * px_per_cm and \
                   min(proj1, proj2) < np.linalg.norm(vec_i) + 1.0 * px_per_cm:
                    cluster.append(segs[j])
                    used[j] = True

        pts = np.vstack(cluster)
        vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        v = np.array([vx[0], vy[0]])
        c = np.array([cx[0], cy[0]])
        projs = [np.dot(p - c, v) for p in pts]

        p_a = c + min(projs) * v
        p_b = c + max(projs) * v
        tip_a, tip_b = stretch_to_tips(combined_mask, p_a, p_b, px_per_cm)

        final_len = np.linalg.norm(tip_a - tip_b)
        if 4.5 * px_per_cm < final_len < 7.5 * px_per_cm:
            merged_needles.append((tip_a, tip_b))

    # 4. 生成三角形网格线
    all_lines = generate_triangle_grid_lines(W, H, d_px)
    
    # 5. 统计总交点数K
    total_intersections = 0
    needle_intersection_counts = []
    
    for p1, p2 in merged_needles:
        # 统计这根针与所有三组线的交点总数
        count = 0
        for line_group in all_lines:
            count += count_line_intersections(p1, p2, line_group)
        needle_intersection_counts.append(count)
        total_intersections += count
    
    # 6. 计算√3估算值
    N = len(merged_needles)
    K = total_intersections
    
    if N > 0 and K > 0:
        # 公式：√3 = π × d × K / (4 × ℓ × N)
        sqrt3_estimate = (np.pi * TRIANGLE_EDGE_CM * K) / (4 * NEEDLE_LENGTH_CM * N)
    else:
        sqrt3_estimate = 0
    
    # 7. 绘图
    res_img = draw_triangle_grid(img, d_px)
    
    # 绘制牙签，根据交点数着色
    for (p1, p2), count in zip(merged_needles, needle_intersection_counts):
        # 根据交点数选择颜色
        if count == 0:
            color = (0, 255, 0)  # 绿色：无交点
        elif count == 1:
            color = (255, 255, 0)  # 青色：1个交点
        elif count == 2:
            color = (255, 0, 255)  # 紫色：2个交点
        else:
            color = (0, 0, 255)  # 红色：3+个交点
        
        cv2.line(res_img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 3)

    # 添加文本信息
    true_sqrt3 = np.sqrt(3)
    text_info = [
        f"Needles: {N}",
        f"Total K: {K}",
        f"K/N: {K/N if N > 0 else 0:.3f}",
        f"sqrt(3): {sqrt3_estimate:.6f}",
        f"True: {true_sqrt3:.6f}",
        f"Error: {abs(sqrt3_estimate-true_sqrt3)/true_sqrt3*100 if N > 0 else 0:.2f}%"
    ]
    
    for i, text in enumerate(text_info):
        cv2.putText(res_img, text, (10, 30 + i * 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(res_img, text, (10, 30 + i * 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imwrite(output_path, res_img)
    
    return N, K, sqrt3_estimate, True


def batch_process_triangle_grid():
    """批量处理（三角形网格法）"""
    print("="*80)
    print(f"蒲丰投针实验扩展 - 三角形网格法估算√3（已知π版本）")
    print("="*80)
    
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ 输入文件夹不存在: {INPUT_FOLDER}")
        return
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.gif']
    image_files = []
    
    for ext in image_extensions:
        found_files = glob.glob(os.path.join(INPUT_FOLDER, ext))
        image_files.extend(found_files)
    
    image_files = list(set(image_files))
    image_files.sort()
    
    if len(image_files) == 0:
        print(f"❌ 文件夹中没有找到图片")
        return
    
    print(f"\n找到 {len(image_files)} 张图片")
    print(f"\n实验参数:")
    print(f"  针长 ℓ: {NEEDLE_LENGTH_CM} cm")
    print(f"  三角形边长 d: {TRIANGLE_EDGE_CM} cm")
    print(f"  垂直间距 s: {(np.sqrt(3)/2)*TRIANGLE_EDGE_CM:.2f} cm")
    print(f"  建议 d ≥ 2ℓ/√3 = {2*NEEDLE_LENGTH_CM/np.sqrt(3):.2f} cm")
    print(f"\n核心公式: √3 = π × d × K / (4 × ℓ × N)")
    print(f"  其中 K = 总交点数（一根针可与多条线相交）")
    
    print(f"\n开始处理...")
    print("="*80)
    
    results = []
    total_needles_all = 0
    total_intersections_all = 0
    
    for idx, image_path in enumerate(image_files, 1):
        filename = os.path.basename(image_path)
        output_path = os.path.join(OUTPUT_FOLDER, f"result_{filename}")
        
        print(f"\n[{idx}/{len(image_files)}] 处理: {filename}")
        
        try:
            N, K, sqrt3_est, success = process_single_image_triangle(image_path, output_path)
            
            if success:
                print(f"  ✅ 投针数N: {N}, 总交点数K: {K}")
                if N > 0:
                    print(f"  📊 K/N: {K/N:.3f}")
                    print(f"  🎯 √3估算: {sqrt3_est:.6f} (真实值: {np.sqrt(3):.6f})")
                    print(f"  📈 误差: {abs(sqrt3_est-np.sqrt(3))/np.sqrt(3)*100:.2f}%")
                
                total_needles_all += N
                total_intersections_all += K
                
                results.append({
                    '文件名': filename,
                    '投针数N': N,
                    '总交点数K': K,
                    'K/N': K/N if N > 0 else 0,
                    '√3估算': sqrt3_est,
                    '相对误差%': abs(sqrt3_est-np.sqrt(3))/np.sqrt(3)*100 if N > 0 else 0
                })
        
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                '文件名': filename,
                '投针数N': 0,
                '总交点数K': 0,
                'K/N': 0,
                '√3估算': 0,
                '相对误差%': 0
            })
    
    # 总体结果
    print("\n" + "="*80)
    print("处理完成！")
    print("="*80)
    
    if total_needles_all > 0:
        overall_sqrt3 = (np.pi * TRIANGLE_EDGE_CM * total_intersections_all) / \
                        (4 * NEEDLE_LENGTH_CM * total_needles_all)
        true_sqrt3 = np.sqrt(3)
        
        print(f"\n总体统计:")
        print(f"  总投针数N: {total_needles_all}")
        print(f"  总交点数K: {total_intersections_all}")
        print(f"  K/N: {total_intersections_all/total_needles_all:.3f}")
        print(f"\n{'='*80}")
        print(f"√3 估算结果")
        print(f"{'='*80}")
        print(f"  公式: √3 = π × d × K / (4 × ℓ × N)")
        print(f"  估算值: {overall_sqrt3:.10f}")
        print(f"  真实值: {true_sqrt3:.10f}")
        print(f"  绝对误差: {abs(overall_sqrt3 - true_sqrt3):.10f}")
        print(f"  相对误差: {abs(overall_sqrt3 - true_sqrt3) / true_sqrt3 * 100:.4f}%")
    
    # Excel导出
    df = pd.DataFrame(results)
    if total_needles_all > 0:
        total_row = {
            '文件名': '总计',
            '投针数N': total_needles_all,
            '总交点数K': total_intersections_all,
            'K/N': total_intersections_all/total_needles_all,
            '√3估算': overall_sqrt3,
            '相对误差%': abs(overall_sqrt3 - true_sqrt3) / true_sqrt3 * 100
        }
        df = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)
    
    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\n✅ 结果已保存: {OUTPUT_EXCEL}")
    print(f"✅ 图片已保存: {OUTPUT_FOLDER}")


if __name__ == '__main__':
    batch_process_triangle_grid()
