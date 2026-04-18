"""
gen_multimodal_mock.py — 生成模拟的多模态数据集
模拟 CARLA 自动驾驶场景：图像（合成）+ 文字描述 + 标注

运行: python gen_multimodal_mock.py --num 1000
输出: data/multimodal/images/*.jpg  +  data/multimodal/metadata.jsonl
"""
import json
import random
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import io

random.seed(2024)

SCENES = [
    ("城市十字路口", "intersection", ["直行", "左转", "右转", "停车"]),
    ("高速公路", "highway", ["保持车道", "变道左", "变道右", "减速"]),
    ("停车场", "parking", ["寻找车位", "倒车入库", "前进入库", "驶出"]),
    ("隧道", "tunnel", ["保持速度", "开灯", "减速", "紧急停车"]),
    ("雨天道路", "rainy_road", ["开雨刮", "减速慢行", "保持距离", "靠边停车"]),
    ("夜间街道", "night_street", ["开远光", "开近光", "减速", "停车观察"]),
    ("施工区域", "construction", ["减速通过", "按指示绕行", "停车等待", "掉头"]),
    ("学校门口", "school_zone", ["减速至30", "礼让行人", "停车等待", "缓慢通过"]),
]

WEATHERS = ["晴天", "阴天", "小雨", "大雨", "雾天", "夜间"]
OBSTACLES = ["行人", "自行车", "摩托车", "卡车", "无障碍物", "施工锥桶"]
DIFFICULTIES = ["easy", "medium", "hard"]
DIFF_WEIGHTS = [0.4, 0.4, 0.2]

# 色系：天空、地面、车辆颜色模拟不同场景
SCENE_COLORS = {
    "intersection": ((135, 206, 235), (100, 100, 100)),   # 蓝天 灰路
    "highway": ((200, 220, 255), (80, 80, 80)),
    "parking": ((180, 180, 180), (60, 60, 60)),
    "tunnel": ((30, 30, 30), (50, 50, 50)),
    "rainy_road": ((120, 140, 160), (90, 90, 100)),
    "night_street": ((10, 10, 30), (40, 40, 40)),
    "construction": ((200, 180, 100), (110, 100, 80)),
    "school_zone": ((180, 220, 180), (100, 120, 100)),
}


def make_scene_image(scene_key: str, weather: str, obstacle: str, width=224, height=224) -> bytes:
    """生成一张简单的场景示意图（纯色块 + 文字标注）。"""
    sky_color, road_color = SCENE_COLORS.get(scene_key, ((135, 206, 235), (100, 100, 100)))

    # 增加随机亮度扰动
    def jitter(c):
        return tuple(max(0, min(255, v + random.randint(-20, 20))) for v in c)

    img = Image.new("RGB", (width, height), jitter(sky_color))
    draw = ImageDraw.Draw(img)

    # 地面（下半部分）
    draw.rectangle([(0, height // 2), (width, height)], fill=jitter(road_color))

    # 道路中心线
    for y in range(height // 2, height, 20):
        draw.rectangle([(width // 2 - 3, y), (width // 2 + 3, y + 10)], fill=(255, 255, 200))

    # 障碍物示意（简单矩形）
    if obstacle != "无障碍物":
        ox = random.randint(60, 160)
        oy = height // 2 + random.randint(10, 60)
        colors = {"行人": (255, 150, 50), "自行车": (0, 200, 100),
                  "摩托车": (200, 50, 200), "卡车": (50, 50, 200),
                  "施工锥桶": (255, 100, 0)}
        draw.rectangle([(ox, oy), (ox + 20, oy + 30)], fill=colors.get(obstacle, (200, 200, 200)))

    # 文字标注（场景 + 天气）
    text = f"{weather}"
    draw.text((5, 5), text, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=1000, help="生成样本数量")
    parser.add_argument("--out-dir", default="data/multimodal")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i in range(args.num):
        scene_name, scene_key, actions = random.choice(SCENES)
        weather = random.choice(WEATHERS)
        obstacle = random.choice(OBSTACLES)
        action = random.choice(actions)
        difficulty = random.choices(DIFFICULTIES, weights=DIFF_WEIGHTS)[0]

        # 生成图像
        img_bytes = make_scene_image(scene_key, weather, obstacle)
        img_path = img_dir / f"scene_{i:05d}.jpg"
        img_path.write_bytes(img_bytes)

        # 文字描述
        desc_templates = [
            f"自动驾驶车辆在{weather}条件下行驶于{scene_name}，前方发现{obstacle}。",
            f"{weather}，{scene_name}场景，传感器检测到{obstacle}，系统建议执行：{action}。",
            f"场景类型：{scene_name}。天气：{weather}。障碍物：{obstacle}。推荐动作：{action}。",
        ]
        description = random.choice(desc_templates)

        records.append({
            "id": f"mm_{i:05d}",
            "image_path": str(img_path),  # 相对于脚本运行目录
            "scene": scene_key,
            "scene_cn": scene_name,
            "weather": weather,
            "obstacle": obstacle,
            "action": action,
            "description": description,
            "difficulty": difficulty,
            "width": 224,
            "height": 224,
            "annotated": False,
            "confidence": None,
        })

    # 保存元数据
    meta_path = out_dir / "metadata.jsonl"
    with open(meta_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"生成完毕: {args.num} 条样本")
    print(f"图像目录: {img_dir}  ({len(list(img_dir.glob('*.jpg')))} 张)")
    print(f"元数据:   {meta_path}")

    # 统计
    from collections import Counter
    scenes_cnt = Counter(r["scene"] for r in records)
    diff_cnt = Counter(r["difficulty"] for r in records)
    print("\n场景分布:", dict(scenes_cnt))
    print("难度分布:", dict(diff_cnt))


if __name__ == "__main__":
    main()
