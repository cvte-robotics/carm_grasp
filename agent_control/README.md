# CARM 机械臂 Agent 控制与人工调试模块 (`agent_control`)

本模块面向 **CARM 机械臂（全程默认运行于 `PF` 力位混合防撞模式）+ Eye-in-Hand 深度相机（默认 Orbbec Gemini 305）**，提供一套**既方便人工通过 `.sh` 脚本逐步联调，又方便 AI Agent（Antigravity / Workbuddy 等）直接理解与编排**的桌面视觉抓取控制接口。

---

## 1. 坐标系、控制模式与 4 自由度约定

- **控制模式**：机械臂连接后默认切换至 **`PF`（力位混合模式，`ControlMode.PF`）**，而非刚性 `POSITION` 模式，防止调试或作业接触时碰坏机械臂末端与夹爪。
- **机械臂基座坐标系（Base Frame）**：位置与距离单位均为 **米 (`m`)**，角度为 **弧度 (`rad`)**（命令行也支持 `--rz_deg` 度数输入）。
- **末端 4 自由度模型 `(x, y, z, rz)`**：
  - 末端 `Z` 轴固定竖直向下（指向基座 `[0, 0, -1]`）。
  - `rz` 为末端 `X` 轴在基座 `X-Y` 平面内相对基座 `+X` 轴的旋转角。
  - **默认朝向规则**：当未指定 `rz` 时，默认 `rz = atan2(y, x)`，即末端 `X` 轴指向末端位置在基座 `X-Y` 平面上的径向投影方向。
  - **抓取角对齐规则**：读取夹爪几何标定 `gripper_body.json`（`T_cam_gripper`）与手眼标定 `calib_handeye.json`（`T_end_cam`）自动确定夹爪两指张开轴在末端坐标系中的方位，使**夹爪张开方向始终对齐物体外包旋转矩形的短边**。
- **回零位方式**：无需单独开关，直接向 `move.sh` 传入全零关节角 `--joints '[0, 0, 0, 0, 0, 0]'` 即可自然回到零位。
- **夹爪自由度 `gripper_dist`**：两指间距，范围 `0.0 ~ 0.08 m`。抓取闭合距离无需手工设定，程序直接根据抓取点处沿夹爪闭合方向的物体轮廓宽度向内收紧 `0.5 cm`（`max(0.0, grasp_width_m - 0.005)`）自动确定。

---

## 2. 安全高度与集中配置（联调必看）

所有硬件路径、相机话题、笛卡尔观测位姿与安全阈值统一集中在 [scripts/operation/config.sh](./scripts/operation/config.sh)：

| 配置变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `COLOR_IMG_TOPIC` / `DEPTH_IMG_TOPIC` | `/gemini305/color/image_raw` / `/gemini305/depth/image_raw` | Gemini 305 ROS2 图像话题 |
| `CAM_PARAMS_PATH` / `CALIB_HANDEYE_PATH` / `CALIB_GRIPPER_PATH` | `demo/data/calib/g305/*.json` | Gemini 305 内参、手眼、夹爪几何标定文件 |
| `DETECT_POSE_LIST` | `[[0.18, 0.16, 0.38], [0.22, 0.00, 0.38], [0.18, -0.16, 0.38]]` | 多视角巡检笛卡尔位姿列表（兼容不同机械臂构型，支持 3D/4D/7D 四元数位姿） |
| `MIN_Z_END` | `0.22` m | **末端防撞最低 Z 下限**（初期设为较大安全值；真机确认桌面高度后可下调，如 `0.178`） |
| `GRASP_Z_END` | `"0.23"` m | **抓取末端 Z 高度**（初期设为较大安全值；设为空 `""` 时自动根据二次定位物体高度自适应计算下探量，并受 `MIN_Z_END` 保护） |
| `GRASP_SINK_RATIO` / `MAX_GRASP_SINK_M` | `0.5` / `0.035` m | **自适应下探比例与夹爪内腔上限**：默认下探物体高度的 `0.5` 倍，且不超过 `3.5 cm`（防夹爪根部顶撞高瓶子顶面） |
| `PLACE_Z_END` | `0.23` m | 仅指定 `--place_xy` 时的默认放置末端 Z 高度 |
| `OBS_Z_OFFSET` | `0.15` m | 二次定位观测时爪尖位于物体正上方的高度（15cm） |

---

## 3. 操作脚本清单（高层操作 + 原子调试子操作）

> **前置服务**：使用视觉识别或二次定位前，需先在安装了 `ultralytics` / `torch` 的环境中启动分割 WebSocket 服务：
> ```bash
> bash agent_control/scripts/segment/lm_segmentor_server.sh
> ```

所有操作脚本位于 `agent_control/scripts/operation/`，执行完毕均在终端末尾打印 `===AGENT_RESULT_JSON_BEGIN=== ... ===AGENT_RESULT_JSON_END===` 包裹的 JSON 结果，中间状态与可视化图像保存在 `agent_control/runtime/`。

### A. Agent 常用高层任务操作

1. **多视角扫描桌面物体**：
   ```bash
   bash agent_control/scripts/operation/scan_scene.sh
   ```
   - 按 `DETECT_POSE_LIST` 依次前往多个笛卡尔观测位采集滤波后的 RGB-D，在基座系 3D 点云下解算位置并融合去重，生成 `agent_control/runtime/scene_objects.json` 及 `scan_view_*.png`。

2. **闭环两阶段抓取指定物体**：
   ```bash
   # 抓取桌面上的 bottle（若有多个 bottle 且未传 --approx_xy，自动抓距离基座最远的一个）
   bash agent_control/scripts/operation/grasp.sh --label "bottle"

   # 若有多个同名物体且指定大概平面位置 [x, y]
   bash agent_control/scripts/operation/grasp.sh --label "bottle" --approx_xy '[0.26, -0.08]'
   ```
   > **注意**：一旦执行物理抓取（非 `--dry_run`），抓取过程中可能碰动其他物体，程序会自动将 `scene_objects.json` 标记为失效（`"valid": false`）。进行下一次抓取前，必须先重新执行 `scan_scene.sh` 或 `detect_single.sh`。

3. **放置物体到目标位置**：
   ```bash
   bash agent_control/scripts/operation/place.sh --xyz '[0.25, 0.15, 0.23]'
   # 或仅传平面位置 (Z 使用 config.sh 的 PLACE_Z_END)
   bash agent_control/scripts/operation/place.sh --place_xy '[0.25, 0.15]'
   ```

4. **基础移动 / 控制夹爪 / 待机复位**：
   ```bash
   bash agent_control/scripts/operation/move.sh --xyz '[0.25, 0.0, 0.30]'
   bash agent_control/scripts/operation/move.sh --xyz '[0.25, 0.05, 0.28]' --rz_deg 30 --gripper_dist 0.06
   bash agent_control/scripts/operation/gripper.sh --gripper_dist 0.07
   # 抓取+放置完成后不一定需要回零位: 可直接保持撤离高度、回到初始中心检测位姿, 或按需回零位
   bash agent_control/scripts/operation/move.sh --xyz '[0.22, 0.00, 0.38]'          # 回到中心检测位姿
   bash agent_control/scripts/operation/move.sh --joints '[0, 0, 0, 0, 0, 0]'      # 回零位
   ```

### B. 人工联调 / Agent 细粒度排障原子子操作

| 脚本 | 对应命令模式 | 典型调试用途 |
| :--- | :--- | :--- |
| `get_state.sh` | `move.py --mode state` | 读取当前末端 `[x, y, z, rz]`、关节角、夹爪开度 |
| `capture_rgbd.sh` | `segment.py --mode capture` | 机械臂不动，采集多帧滤波去畸变的 RGB-D + 当前 `T_base_end` 存入 `runtime/capture_*` |
| `detect_single.sh` | `segment.py --mode single` | 机械臂不动，对当前单帧（或 `--rgb_path`/`--depth_path` 离线帧）做 3D 点云识别定位 |
| `grasp_select.sh` | `grasp.py --mode select` | 仅测试从 `scene_objects.json` 筛选目标（同名选最远/按位置选），写入 `active_target.json` |
| `grasp_observe.sh` | `grasp.py --mode observe` | 仅移动到“上方 15cm + 横向偏移”观测位并停住，人工检查物体在视野中是否远离夹爪无遮挡 |
| `grasp_relocalize.sh` | `grasp.py --mode relocalize` | 在观测位拍图执行 SAM2 提示框二次精定位，查看 `runtime/relocalize_vis.png` 核验框与新抓取点 |
| `grasp_execute.sh` | `grasp.py --mode execute` | 确认 `active_target.json` 精定位无误后，单独触发平移、下探、合爪、抬升物理动作 |
