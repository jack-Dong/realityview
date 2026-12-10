# Reality View — Tesla FSD v15 深度复现与 16 版 4DGS / 视频扩散实测

> **完整技术复盘博文**：[《烧干了我的 Colab 积分，迭代 16 个版本后，我才明白马斯克为什么在车端抛弃 4DGS》](docs/blog_tesla_reality_view.md)

为了复现 **Tesla FSD v15 Reality View**，本仓库在 **nuScenes `v1.0-mini`**（`000/001/005`）和 **PandaSet 1080p + 64 线 LiDAR**（`001/002/011`）上，完整走完了 **16 个版本**的工程迭代与评测：

1. **前馈流式 4DGS（`v1–v7`）**：基于 `DGGT` + 物理时间 155Hz SE(3) 插值（2Hz 顿挫降 **5.4×–59.5×**）+ 激光雷达去畸变；
2. **严格因果在线 4DGS（`v8–v16`）**：零未来帧滑窗优化（`v10 → v15` 五项指标误差全部下降 **>50%**，nuScenes 场景 `001` 达 **33.88 dB**），随后在 `v16` 砍掉动态 TAA 消除鬼影并迁至 **PandaSet 1080p + 64 线点云**；
3. **开源生成式修补 A/B 对决**：在同源 `v16` 纯 4DGS 输出上对比 **Route A（`Wan2.1-T2V-1.3B` 3D 视频扩散）** 与 **Route B（`NVIDIA Difix3D+` 1 步 2D 3DGS 专修）** + 逐像素 Phong PBR 3D 特斯拉自车；
4. **架构复盘**：用实测数据印证为什么 Tesla FSD v15 把 **离线 4DGS 留在云端造真值**，而在车端运行 **`Universal Vision Encoder (18 Hz) → 1B Conditional MeanFlow (36 fps)`**（车端零 4DGS）。

---

## 核心动态实测效果（GIF 预览）

### 1. 传感器质量决定天花板（nuScenes 32线 vs PandaSet 1080p + 64线 `v16`）
![nuScenes vs PandaSet 1080p + 64线 LiDAR 画质对比](outputs/final_showcase/gif2_nuscenes_vs_pandaset_hd.gif)

### 2. 纯几何 4DGS 的物理死结：原轨迹以假乱真（30.02 dB），一换追尾视角必出空洞
![同场景原轨迹前视 vs 第三人称追尾视角空洞对比](outputs/final_showcase/gif3_front_vs_chase_holes.gif)

### 3. 开源生成式修补 A/B 对决：Difix3D+（2D 锐利但狂闪 +94%）vs Wan2.1（3D 丝滑但变糊）
![PandaSet 002 四宫格：4DGS vs Difix3D+ vs Wan2.1 动图对比](outputs/final_showcase/gif4_wan21_vs_difix_2x2.gif)

### 4. Tesla FSD v15 Reality View 双阶段核心架构
![Tesla FSD v15 双阶段架构图](outputs/final_showcase/tesla_fsd_v15_architecture.png)

> 更多对比动图（DGGT vs v15、PandaSet 011 路牌细节对比）与轻量 `.mp4` 见 [`outputs/final_showcase/`](outputs/final_showcase/)。

---

## 关键量化结果速览

### Causal Online 4DGS 演进（nuScenes `000 / 001 / 005` 均值）

| 版本 | 前视 PSNR ↑ | 1 - SSIM 误差 ↓ | 追尾空洞率 ↓ | 原始光流抖动 ↓ | 混合输出抖动 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v10 基线** | `23.63 dB` | `0.279` | `5.51%` | `0.0105` | `0.0109` |
| **v15 终版** | **`29.75 dB`** *(MSE **-73.6%**)* | **`0.118`** *(**-57.6%**)* | **`2.24%`** *(**-59.4%**)* | **`0.0049`** *(**-53.2%**)* | **`0.0047`** *(**-57.1%**)* |

### 生成式修补 A/B 对决（PandaSet `001 / 002 / 011` 均值，RTX 3090）

| 方案 | 光流抖动 `flow_warp_l1` ↓ | 高频沸腾 `hf_boiling_l1` ↓ | 锐度 `Laplacian` ↑ | 推理速度 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: v16 纯 4DGS** | `0.00612` | `0.00264` | `161.9` | 实时光栅化 |
| **Route B: `NVIDIA Difix3D+`** | `0.01189` *(+94%)* | `0.00413` *(+56%)* | **`140.4`** | `1.13 fps` |
| **Route A: `Wan2.1-1.3B` (480p)** | **`0.00640`** | **`0.00234`** *(-11%)* | `52.5` | `1.14 fps` |

完整逐场景 JSON 指标详见 [`outputs/benchmarks/`](outputs/benchmarks/)。

---

## 仓库目录结构

```text
realityview/
├── docs/
│   └── blog_tesla_reality_view.md       # 完整复盘博文（含全部动图与架构解析）
├── outputs/
│   ├── README.md                        # 产出与评测索引
│   ├── final_showcase/                  # 最终 5 条对比 GIF + 轻量 MP4 + 双阶段架构图
│   └── benchmarks/                      # 6 大阶段完整实测 JSON 指标（01 ~ 06）
├── configs/
│   ├── scenes.yaml                      # nuScenes 场景与追尾机位配置
│   └── omnire_nuscenes_6v.yaml          # DriveStudio / OmniRe 6V 训练配置
├── src/
│   ├── data/                            # nuScenes / PandaSet 预处理与 SegFormer-B5 掩码
│   ├── recon/                           # DGGT / OmniRe / Stream-4DGS / Causal Online 4DGS (v1-v16)
│   ├── render/                          # 追尾相机、Phong PBR 3D 自车、深度遮挡 HUD、时序 Difix
│   └── compat/                          # Pure-PyTorch shims (pytorch3d / nvdiffrast)
└── scripts/
    ├── run_all.py                       # v1-v3 DGGT vs OmniRe 基线管线
    ├── run_stream_v2.py                 # v4-v7 Stream-4DGS 管线
    ├── run_causal_4dgs.py               # v8-v15 Causal Online 4DGS (nuScenes)
    ├── run_offline_omnire_bench.py      # 6 场景官方 OmniRe 离线天花板基准
    ├── run_pandaset_v16.py              # v16 PandaSet 1080p 零鬼影因果在线 4DGS
    ├── run_gen_refiner_ab.py            # Route A (Wan2.1-1.3B) vs Route B (Difix3D+) A/B 评测
    └── platforms/                       # Colab / RunPod / AutoDL 一键云端启动脚本
```

---

## 致谢与参考开源项目

- [DGGT (Xiaomi EV / Tsinghua AIR)](https://github.com/xiaomi-research/dggt)
- [OmniRe / DriveStudio](https://github.com/ziyc/drivestudio)
- [NVIDIA Difix3D+](https://github.com/nv-tlabs/Difix3D)
- [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
