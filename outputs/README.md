# 实验产出与评测归档（`outputs/`）

本目录按**最终可视化成果（`final_showcase/`）**与**6 阶段量化基准指标（`benchmarks/`）**两块清晰归档；本地运行产出的大体积原始 MP4/关键帧已由 `.gitignore` 自动过滤，保持 Git 仓库轻量清爽。

---

## 1. 最终可视化成果（`final_showcase/`）

均已提交至仓库，可直接在线预览（每条动图均附带同目录 1MB 左右 H.264 轻量 `.mp4`）：

| 文件 | 内容说明 |
| :--- | :--- |
| `gif1_dggt_vs_online_4dgs.gif` / `.mp4` | **v1 前馈流式 DGGT vs v15 因果在线 4DGS**（nuScenes `001`）：从撕裂漂移到 33.88 dB 清晰街景 |
| `gif2_nuscenes_vs_pandaset_hd.gif` / `.mp4` | **nuScenes (32线) vs PandaSet (1080p + 64线 `v16` 零鬼影)**：原始传感器质量决定上限 |
| `gif3_front_vs_chase_holes.gif` / `.mp4` | **原轨迹前视（真值 vs 4DGS 30.02 dB）vs 第三人称追尾视角**：新视角盲区空洞的物理必然 |
| `gif4_wan21_vs_difix_2x2.gif` / `.mp4` | **PandaSet `002` 四宫格 A/B 大对决**：4DGS vs Difix3D+ vs Wan2.1 vs Wan2.1 + PBR 自车 |
| `gif5_difix_flicker_vs_wan21_blur.gif` / `.mp4` | **PandaSet `011` 细节对决**：Difix3D+（2D 锐利狂闪）vs Wan2.1（3D 丝滑变糊） |
| `tesla_fsd_v15_architecture.png` | **Tesla FSD v15 双阶段架构图**：云端离线 4DGS 造真值 → 车端 UVE + MeanFlow（36fps 零 4DGS） |

---

## 2. 六阶段量化基准指标（`benchmarks/`）

```text
outputs/benchmarks/
├── 01_baselines_dggt_omnire/      # Phase 1 (v1-v3): 前馈 DGGT vs 离线 OmniRe 基线（nuScenes 000/001/005）
├── 02_stream_4dgs_v4_v7/          # Phase 2 (v4-v7): Stream-4DGS 工程优化 + 2Hz 顿挫消除审计（v6_smoothness_audit.json）
├── 03_causal_4dgs_v10_v15/        # Phase 3 (v10-v15): 严格因果在线 4DGS 演进与 5 项指标腰斩审计（audit_vs_v10.json）
├── 04_offline_omnire_6scenes/     # Phase 4: 官方 DriveStudio/OmniRe 离线天花板（PandaSet 3 场景 + nuScenes 3 场景）
├── 05_pandaset_v16_online/        # Phase 5 (v16): PandaSet 1080p HD 零鬼影因果在线 4DGS 指标
└── 06_gen_refiner_ab/             # Phase 6: Route A (Wan2.1-1.3B) vs Route B (Difix3D+) 完整 A/B 评测指标
```

完整实验复盘与技术解读请阅读博文：[docs/blog_tesla_reality_view.md](../docs/blog_tesla_reality_view.md)。
