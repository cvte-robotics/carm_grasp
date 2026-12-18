# CARM 抓取控制 — 参数详解、数据结构与故障排查参考手册

## 1. 集中配置文件（`agent_control/scripts/operation/config.sh`）

`agent_control/scripts/operation/` 下的所有 `.sh` 脚本都会自动加载 `config.sh`。更换不同型号的眼在手 RGB-D 深度相机时，只需在 `config.sh` 中修改对应的图像话题与标定文件路径，上层技能与控制流程完全通用。所有配置既可通过环境变量临时覆盖（例如 `GRASP_Z_END="" bash agent_control/scripts/operation/grasp.sh --label cube`），也可直接在 `.sh` 命令末尾追加同名 CLI 参数覆盖。

| 配置变量名 | 说明 / 类型 | 对应 Python 参数 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `ARM_IP` | 默认 `10.42.0.101` | `--ip` | CARM 控制器 IP（`ArmWrapper` 在 `aarch64` 架构下会自动切换为本地 `127.0.0.1`） |
| `ARM_INDEX` | 默认 `0` | `--arm_index` | 机械臂索引（多臂系统区分用） |
| `SPEED_LEVEL` | 默认 `50` | `--speed_level` | 运动速度等级 `1 ~ 100`（所有运动均在 `PF` 力位混合模式下执行） |
| `COLOR_IMG_TOPIC` | ROS2 话题名 | `--color_img_topic` | 眼在手 RGB-D 相机的彩色图像话题（按当前挂载相机型号在 `config.sh` 中指定） |
| `DEPTH_IMG_TOPIC` | ROS2 话题名 | `--depth_img_topic` | 与彩色图对齐的深度图像话题（默认深度图无畸变） |
| `CAM_PARAMS_PATH` | JSON 路径 | `--cam_params_path` | 当前相机的内参 `[fx,fy,cx,cy]`、畸变与 `depth_scale` 文件路径 |
| `CALIB_HANDEYE_PATH` | JSON 路径 | `--calib_handeye_path` | 当前相机的眼在手上标定矩阵 `T_armend_cam` 文件路径 |
| `CALIB_GRIPPER_PATH` | JSON 路径 | `--calib_gripper_path` | 夹爪相对相机的几何标定 `width`、`thickness`、`T_cam_gripper` 文件路径 |
| `SERVER_HOST` / `SERVER_PORT` | 默认 `127.0.0.1` / `8765` | `--server_host` / `--server_port` | `lm_segmentor_server.py` 分割服务端地址与端口 |
| `DETECT_POSE_LIST` | `[[0.18,0.16,0.38],[0.22,0.0,0.38],[0.18,-0.16,0.38]]` | `--detect_pose_list` | 多视角巡检笛卡尔位姿列表（兼容不同机械臂构型，支持 `[x,y,z]`、`[x,y,z,rz]`、`[tx,ty,tz,qx,qy,qz,qw]`） |
| `MIN_Z_END` | 默认 `0.22` | `--min_z_end` | 末端法兰在基座系下的**防撞最低 Z 下限**（单位 `m`） |
| `GRASP_Z_END` | 默认 `"0.23"` | `--grasp_z_end` | 抓取时末端法兰固定 Z 高度（单位 `m`）；**设为空字符串 `""` 时切换为按深度与物体高度自适应计算** |
| `GRASP_SINK_RATIO` | 默认 `0.5` | `--grasp_sink_ratio` | 自适应下探占物体实测高度的比例（默认 `0.5`，即下探物体高度的一半） |
| `MIN_GRASP_SINK_M` | 默认 `0.005` | `--min_grasp_sink_m` | 自适应最小下探深度（默认 `5 mm`；测得局部桌面高度时同时保证爪尖距桌面至少留 `2 mm` 间隙） |
| `MAX_GRASP_SINK_M` | 默认 `0.035` | `--max_grasp_sink_m` | 自适应最大下探深度上限 / 夹爪内腔深度上限（默认 `3.5 cm`，防止抓立瓶等高物体时夹爪根部顶到物体顶面） |
| `PLACE_Z_END` | 默认 `0.23` | `--place_z_end` | `place.sh` 仅传 `--place_xy` 时的默认末端法兰 Z 高度（单位 `m`） |
| `OBS_Z_OFFSET` | 默认 `0.15` | `--obs_z_offset` | 二次定位观测时爪尖位于物体正上方的高度偏移（`0.15 m` = 15 cm） |
| `PROMPT_PADDING_M` | 默认 `0.035` | `--prompt_padding_m` | 3D 物体粗定位框沿正交边向外扩展生成 2D SAM2 提示框的余量（单位 `m`） |
| `OPEN_GRIPPER_DIST` | 默认 `0.070` | `--open_gripper_dist` | 观测、接近与释放时的夹爪张开距离（单位 `m`；若物体较宽会自动扩至不超过 `0.080 m`） |
| `GRIP_FORCE` | 默认 `30.0` | `--grip_force` | 夹爪夹持力（单位 `N`） |
| `RUNTIME_DIR` | `agent_control/runtime` | `--runtime_dir` | 保存 `scene_objects.json`、`active_target.json` 与可视化调试 `.png` 的目录 |

### 夹爪闭合距离自动计算规则（无需手工配置闭合开度）

程序在定位/二次定位时，过 3D 抓取点沿夹爪两指闭合方向与物体轮廓求交，得到抓取点处的物体实测宽度 `grasp_width_m`，并按以下公式自动计算闭合目标距离：
`close_gripper_dist = max(0.0, grasp_width_m - 0.005)`（即在抓取点宽度基础上向内收紧 `0.5 cm`，配合 `GRIP_FORCE` 稳固夹持；若 `grasp_width_m > 0.080 m` 超出夹爪最大行程则会提前报错中止）。

### 从“初期安全悬空联调”切换到“真实桌面深度自适应抓取”的方法

默认配置 `MIN_Z_END=0.22` 与 `GRASP_Z_END="0.23"` 会让夹爪停在桌面上方数厘米的安全高度空抓，便于首次上电安全验证平面 `XY` 对准精度。
当用户确认平面定位无误、准备真实下探抓取时（需经用户确认）：
1. 用 `get_state.sh` 确认当前夹爪恰好贴近桌面而不接触桌面时的法兰 `Z` 值，在 `config.sh` 中将 `MIN_Z_END` 下调至略高于桌面的安全防撞值（例如留 `2~3 mm` 余量）。
2. 将 `GRASP_Z_END` 设为空字符串 `GRASP_Z_END=""`，此时 `grasp.py` 会自动根据二次定位点云测得的物体顶面高度 `z_obj` 与物体相对局部桌面的高度 `height_m` 自适应计算下探量与法兰高度：
   `adaptive_sink = clip(GRASP_SINK_RATIO * height_m, MIN_GRASP_SINK_M, MAX_GRASP_SINK_M)`（有局部桌面参考时额外限制 `<= height_m - 0.002`），
   `z_end_grasp = max(z_obj + gripper_tip_z_in_end - adaptive_sink, MIN_Z_END)`。

---

## 2. 各 Python 模块完整命令行参数

### `move.py`（对应 `get_state.sh`、`move.sh`、`gripper.sh`）
* `--mode {state,move,gripper}`：子操作模式。
* `--xyz '[x, y, z]'`：目标末端法兰坐标（基座系，单位 `m`）。
* `--rz <rad>` 或 `--rz_deg <deg>`：绕竖直轴旋转角（可选，默认 `atan2(y, x)`）。
* `--joints '[j0,j1,j2,j3,j4,j5]'`：直接按关节角（弧度）移动；传入全零 `'[0, 0, 0, 0, 0, 0]'` 即可回零位。
* `--gripper_dist <m>`：夹爪开度 `0.0 ~ 0.08`（可单独控制，也可与 `--xyz` / `--joints` 同时传入）。
* `--move_line {0,1}`：启用笛卡尔直线插补移动。
* `--approach_offset <m>`：`> 0` 时先移动到 `z + approach_offset`，再竖直直线下降到 `z`。
* `--dry_run {0,1}`：仅做安全边界校验并打印目标矩阵 `T_base_end`，不连接真机。

### `segment.py`（对应 `capture_rgbd.sh`、`detect_single.sh`、`scan_scene.sh`）
* `--mode {capture,single,scan}`：单帧采图 / 单视角识别 / 多视角巡检融合。
* `--detect_pose_list '[pose0, pose1, ...]'`：`scan` 模式下的多视角笛卡尔位姿列表，每项支持 `[x,y,z]`、`[x,y,z,rz]` 或 `[tx,ty,tz,qx,qy,qz,qw]`。
* `--merge_dist_m <m>`：多视角同一物体去重合并阈值（默认 `0.05` m，保留抓取点更靠近图像中心的观测）。
* `--rgb_path`、`--depth_path`、`--meta_path`：供 `--mode single` 对离线保存的图像做免真机识别与 3D 定位测试。

### `grasp.py`（对应 `grasp.sh`、`grasp_select.sh`、`grasp_observe.sh`、`grasp_relocalize.sh`、`grasp_execute.sh`）
* `--mode {select,observe,relocalize,execute,full}`：支持 4 步拆解单步运行或 `full` 一键闭环。
* `--label <名称>`（兼容 `--grasp_label`）：目标物体名称（大小写不敏感精确匹配优先，无精确匹配时回退子串匹配）。
* `--approx_xy '[x, y]'`：同名物体消歧用的大致平面位置；未传时自动选择**距基座原点最远**（`hypot(x, y)` 最大）的同名物体。
* `--target_xyz '[x, y, z]'` 与 `--target_rz <rad>`：跳过 `scene_objects.json` 直接手动指定目标粗定位坐标。
* `--grasp_tighten_m <m>`：闭合夹爪时相对抓取点物体轮廓宽度的收紧量（默认 `0.005` m = `0.5 cm`）。
* `--skip_relocalize {0,1}`：`full` 模式下跳过二次定位直接抓取（用于一次定位 vs 二次定位精度对比）。
* `--stop_after_relocalize {0,1}`：`full` 模式下执行完 `select -> observe -> relocalize` 并保存 `relocalize_vis.png` 后停住，不下探。
* `--max_relocalize_shift_m <m>`：二次定位平面修正量安全上限（默认 `0.10` m），若超过该阈值自动中止报错，防止误抓分割错误的桌面背景。
* `--dry_run {0,1}`：离线校验目标筛选、无遮挡观测位偏移、预测提示框像素坐标、自适应闭合开度及下探高度规划。

### `place.py`（对应 `place.sh`）
* `--xyz '[x, y, z]'` 或 `--place_xy '[x, y]'`（高度自动采用 `--place_z_end`）。
* `--rz <rad>`、`--rz_deg <deg>` 或 `--keep_current_rz {0,1}`（保持当前夹持朝向不旋转）。
* `--approach_z_offset <m>`（默认 `0.10`）、`--retreat_z_offset <m>`（默认 `0.10`）。
* `--dry_run {0,1}`：离线校验放置位姿与安全边界。

---

## 3. 运行期状态文件与调试图说明（`agent_control/runtime/`）

### `scene_objects.json` 结构示例（由 `scan_scene.sh` / `detect_single.sh` 生成）

> **有效性状态字段 `"valid"`**：每次执行 `scan_scene.sh` 或 `detect_single.sh` 会写入 `"valid": true`；一旦执行物理抓取动作（`grasp.sh` 或 `grasp_execute.sh`，非 `--dry_run`），程序会自动将 `"valid"` 置为 `false` 并记录 `invalidated_reason`。处于 `"valid": false` 时任何新的抓取请求都会被拒绝，必须先重新执行扫描/识别。

```json
{
  "valid": true,
  "timestamp": "2026-12-19 00:30:00",
  "count": 1,
  "objects": [
    {
      "object_id": 0,
      "label": "bottle",
      "score": 0.94,
      "xyz_base": [0.2612, -0.0415, 0.0585],
      "z_top": 0.0601,
      "z_bottom": 0.0042,
      "z_table": 0.0042,
      "has_table_ref": true,
      "height_m": 0.0559,
      "grasp_width_m": 0.0418,
      "rz": -0.158,
      "rz_deg": -9.05,
      "size_xy": [0.065, 0.042],
      "distance_xy_from_base": 0.26448,
      "grasp_pixel": [312, 228],
      "rect_pts_3d_base": [[...], [...], [...], [...]],
      "polygon": [[u0, v0], ...]
    }
  ]
}
```

### `relocalize_vis.png` 调试图颜色图例（由 `grasp_relocalize.sh` / `grasp.sh` 生成）
* **橙蓝色矩形框**：由首次粗定位 3D 包络框（正交边外扩 `PROMPT_PADDING_M`）重投影到观测位相机画面的 SAM2 提示框。
* **黄色十字（`+`）**：首次粗定位 3D 中心点在当前观测相机画面中的投影位置。
* **绿色半透明掩码与轮廓线**：服务端 SAM2 `segment_bbox` 返回的精细实例轮廓。
* **红色实心圆点（白边）**：二次定位更新后的新抓取像素点（标题栏同时标注 `dXY` 平面修正毫米数）。

---

## 4. 常见故障排查

1. **连接 `ws://127.0.0.1:8765` 报 `ConnectionError` / `Websocket error`**
   * 分割服务端未启动。请运行 `bash agent_control/scripts/segment/lm_segmentor_server.sh`（需配置 `QWEN_API_KEY` 并在装有 `ultralytics` 与 `sam2_b.pt` 的环境中运行）。
2. **相机采图报 `get frame timeout` / `not enough frames`**
   * RGB-D 相机的 ROS2 驱动未启动、话题名与 `config.sh` 中的 `COLOR_IMG_TOPIC` / `DEPTH_IMG_TOPIC` 不匹配，或 `ROS_DOMAIN_ID` 不一致。执行 `ros2 topic list` 核对当前发布的彩色与深度图像话题。
3. **报 `target z=... is below safety floor min_z_end=...`**
   * 请求的末端高度低于防撞下限 `MIN_Z_END`（默认 `0.22` m）。如需真实贴近桌面作业，请先向用户确认桌面高度安全余量后再修改 `config.sh` 中的 `MIN_Z_END`。
4. **报 `Object width at grasp point (...) exceeds max gripper stroke (0.0800m)`**
   * 目标物体在抓取点处的轮廓宽度超过夹爪最大开口 `8.0 cm`，无法夹持；请检查分割掩码是否误把两个相邻物体连在一起，或更换可夹持的目标。
5. **报 `No object matching label='...' in scene. Available labels: [...]`**
   * 报错信息中会列出当前 `scene_objects.json` 内检测到的所有物体标签名称，请使用列表中的实际标签名（如 `"water bottle"`），或重新执行 `scan_scene.sh` 刷新桌面状态。
6. **报 `Previous scene detection results in ... are INVALIDATED`**
   * 前一次物理抓取已执行，旧检测定位结果因可能发生碰撞移位已被强制置为失效。请先运行 `scan_scene.sh` 或 `detect_single.sh` 重新识别桌面物体后再执行抓取。
7. **报 `Secondary localization XY shift=... exceeds safety threshold`**
   * 提示框内可能包含了相邻杂物或桌面背景纹理导致 SAM2 掩码偏移过大。请打开查看 `agent_control/runtime/relocalize_vis.png`，适当减小 `--prompt_padding_m`（例如 `0.02`）或重新扫描桌面。
