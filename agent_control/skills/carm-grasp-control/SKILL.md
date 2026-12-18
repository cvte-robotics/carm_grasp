---
name: carm-grasp-control
description: >-
  操控 CARM 机械臂（PF 力位混合防撞模式）与眼在手上（Eye-in-Hand）的 RGB-D 深度相机，
  执行桌面物体多视角识别与 3D 点云定位、4 自由度末端移动、夹爪开合控制、基于 SAM2 提示框二次精定位的闭环抓取，
  以及指定位置安全放置。当用户要求查看/识别桌面上有什么物体、移动机械臂或夹爪、按名称或大致位置抓取物体、
  放置物体到目标位置，或单步调试手眼抓取流程时，请使用本技能。
---

# CARM 机械臂桌面感知与闭环抓取控制

本技能封装了 CARM 机械臂桌面 4 自由度控制（`x, y, z, rz` + 夹爪距离 `gripper_dist`，全程默认运行于 **`PF` 力位混合防撞模式**）、眼在手上（Eye-in-Hand）RGB-D 相机采集以及 Qwen + SAM2 WebSocket 分割服务的高层与单步调试操作。

## 1. 坐标系、控制模式与安全红线

* **控制模式**：所有运动脚本默认启用 CARM 的 **`PF`（力位混合模式）**，防止接触碰撞损坏机械臂末端及夹爪。
* **单位约定**：所有位置坐标 `[x, y, z]` 与夹爪开口距离 `gripper_dist` 均采用**机械臂基座坐标系**，单位为**米（`m`）**；角度支持 `--rz`（**弧度**）或 `--rz_deg`（**角度**）。
* **4 自由度末端约定**：
  * 末端坐标系 `Z` 轴固定竖直向下（基座系 `[0, 0, -1]`）。
  * 当未指定 `--rz` / `--rz_deg` 时，末端 `X` 轴默认指向末端位置在基座 `X-Y` 平面上的径向投影方向 `atan2(y, x)`。
  * 在识别与抓取中，`rz` 会自动读取 [config.sh](../../scripts/operation/config.sh) 中配置的夹爪标定文件（`CALIB_GRIPPER_PATH`）与手眼标定文件（`CALIB_HANDEYE_PATH`）进行解算，确保**夹爪两指张开方向对齐物体外包旋转矩形的短边**。
* **回零位方式**：向 [move.sh](../../scripts/operation/move.sh) 传入全零关节角 `--joints '[0, 0, 0, 0, 0, 0]'` 即可自然回到零位。
* **夹爪行程与自适应闭合宽度**：
  * 物理行程 `0.0 <= gripper_dist <= 0.08` m（常用张开：`0.070` m）。
  * **闭合距离自动计算**：抓取时无需人工设置闭合距离，程序直接根据抓取点处沿夹爪闭合方向的物体轮廓实测宽度 `grasp_width_m`，向内收紧 `0.5 cm`（即 `max(0.0, grasp_width_m - 0.005)`）得到目标闭合距离。
* **安全守则与定位失效规则（必须遵守）**：
  * 全局相机参数、安全高度与抓取配置统一集中在 [config.sh](../../scripts/operation/config.sh)（防撞下限 `MIN_Z_END`、抓取高度 `GRASP_Z_END`、放置高度 `PLACE_Z_END`、笛卡尔巡检位姿 `DETECT_POSE_LIST`、水平半径范围 `[0.10, 0.45]` m）。
  * **未经用户明确确认，严禁私自调低 `MIN_Z_END` 或通过 `--min_z_end` 传入更小的高度值。**
  * **抓取后定位结果强制失效**：一旦执行物理抓取动作（`grasp.sh` 或 `grasp_execute.sh`），抓取过程中可能碰动相邻物体，程序会自动将过往的 `scene_objects.json` 与 `active_target.json` 标记为**失效（`"valid": false`）**。因此在连续抓取多个物体或进行下一次抓取前，**必须先重新执行 `scan_scene.sh`（或 `detect_single.sh`）重新计算桌面物体位置**，严禁复用抓取前的旧检测结果。
  * 测试陌生坐标或验证规划时，可先附加 `--dry_run 1` 进行离线工作空间与位姿校验，确认无误后再驱动真机。

## 2. 视觉任务前置检查

涉及图像分割的操作（`scan_scene.sh`、`detect_single.sh`、`grasp.sh`、`grasp_relocalize.sh`）依赖以下两项服务：
1. **ROS2 RGB-D 相机节点已发布话题**：检查 [config.sh](../../scripts/operation/config.sh) 中配置的 `COLOR_IMG_TOPIC` 与 `DEPTH_IMG_TOPIC`（默认 `ROS_DOMAIN_ID=1`）是否正常发布。
2. **分割 WebSocket 服务端已监听 `127.0.0.1:8765`**（由 `config.sh` 中 `SERVER_HOST` / `SERVER_PORT` 指定）。
   * 调用视觉脚本前先检查对应端口是否已监听；若未启动，可在后台启动 [lm_segmentor_server.sh](../../scripts/segment/lm_segmentor_server.sh) 或提示用户在 `PoseEstimation` 虚拟环境中启动该服务。

## 3. 仓库位置确认与标准工作流（高层复合操作）

* **仓库根目录确认**：仓库所在路径不预设固定位置。若当前会话的工作目录尚未确定或不在包含 `agent_control/` 的仓库根目录下，请先根据上下文或**向用户确认仓库根目录路径 `<REPO_ROOT>`**，随后在 `<REPO_ROOT>` 下执行下方脚本。
* 每个脚本结束时都会输出由 `===AGENT_RESULT_JSON_BEGIN===` 与 `===AGENT_RESULT_JSON_END===` 包裹的 JSON 结果，成功时退出码为 `0`。

### 工作流 A：标准桌面看-抓-放任务（`扫描 -> 抓取 -> 放置 -> [可选复位]`）

1. **多视角笛卡尔位姿扫描桌面物体并融合 3D 定位**：
   ```bash
   bash agent_control/scripts/operation/scan_scene.sh
   ```
   * 机械臂依次前往 `DETECT_POSE_LIST` 中的笛卡尔观测位姿（构型无关）采集滤波后的 RGB-D，在基座系 3D 点云下解算物体位置、高度与抓取点处宽度，融合去重后生成 `agent_control/runtime/scene_objects.json` 及各视角标注图 `agent_control/runtime/scan_view_*.png`。
   * 读取返回 JSON 中的 `objects` 列表（必要时可用看图工具检查 `scan_view_*.png` 核实物体识别情况）。

2. **按物体名称执行两阶段闭环抓取**：
   ```bash
   # 无重名物体，或存在多个同名物体时自动抓距离基座最远的一个：
   bash agent_control/scripts/operation/grasp.sh --label "bottle"

   # 存在多个同名物体且需按大致平面位置 [x, y]（单位 m）指定目标：
   bash agent_control/scripts/operation/grasp.sh --label "bottle" --approx_xy '[0.26, -0.08]'
   ```
   * 脚本内部自动完成 4 步闭环：
     1. **目标筛选（Select）**：从 `scene_objects.json` 匹配标签（同名且未指定 `--approx_xy` 时选距基座最远者）。
     2. **无遮挡偏移观测（Observe）**：移动至“物体正上方 `15 cm` + 手眼标定反解的 `XY` 横向偏移”处，使物体在相机画面中沿夹爪伸出方向远离夹爪，避免夹爪遮挡。
     3. **SAM2 二次精定位（Relocalize）**：将粗定位 3D 框（沿正交边外扩余量）重投影为当前图像的 2D 提示框，调用服务端 `segment_bbox`（纯 SAM2 分割，不调大模型）得到新轮廓，结合深度图 3D 点云重算 `(x', y', z')`、高度及抓取点轮廓宽度（**严格保持首次定位的 `rz` 不更新**），并保存对比图 `agent_control/runtime/relocalize_vis.png`。
     4. **执行抓取（Execute）**：先水平平移至物体正上方，再按物体高度自适应竖直下探、按“抓取点轮廓宽度收紧 `0.5 cm`”闭合夹爪、竖直直线抬升，并**自动将本次抓取前的桌面检测缓存标记为失效**。

3. **将物体安全放置到目标位置**：
   ```bash
   # 仅传平面坐标 XY（高度自动使用 config.sh 中的安全放置高度 PLACE_Z_END）：
   bash agent_control/scripts/operation/place.sh --place_xy '[0.25, 0.15]'

   # 或指定完整三维末端放置位置与可选旋转角：
   bash agent_control/scripts/operation/place.sh --xyz '[0.25, 0.15, 0.23]' --rz_deg 45
   ```
   * 自动执行：原地安全抬升（防横向扫碰其他桌面物体）→ 移动到放置点正上方 → 竖直直线下降 → 张开夹爪释放 → 竖直直线抬升撤离。

4. **（可选）后续待机位选择与连续抓取重扫**：
   * `place.sh` 完成后机械臂已自动竖直抬升停在放置点上方的安全撤离高度，**不一定需要回零位**。
   * **若还需继续抓取下一个物体**：由于前一次抓取已使旧检测结果失效，必须先重新执行步骤 1 的 `scan_scene.sh`（或在回到中心观测位 `[0.22, 0.00, 0.38]` 后执行 `detect_single.sh`）重新识别定位，再发起下一次抓取。
   * 若仅需待机观察，可回到初始检测观测位（例如 `DETECT_POSE_LIST` 的中心观测位）：
     ```bash
     bash agent_control/scripts/operation/move.sh --xyz '[0.22, 0.00, 0.38]'
     ```
   * 仅当全部任务结束或用户明确要求回零时，再传入全零关节角回零位：
     ```bash
     bash agent_control/scripts/operation/move.sh --joints '[0, 0, 0, 0, 0, 0]'
     ```

### 工作流 B：直接控制机械臂末端与夹爪

* **查询当前机械臂 4D 位姿、6 轴关节角与夹爪开度**：
  ```bash
  bash agent_control/scripts/operation/get_state.sh
  ```
* **移动末端到指定 `[x, y, z]`（可选 `--rz` / `--rz_deg` 与 `--gripper_dist`）或指定关节角**：
  ```bash
  bash agent_control/scripts/operation/move.sh --xyz '[0.25, 0.0, 0.30]'
  bash agent_control/scripts/operation/move.sh --xyz '[0.25, 0.05, 0.28]' --rz_deg 30 --gripper_dist 0.06
  bash agent_control/scripts/operation/move.sh --joints '[0, 0, 0, 0, 0, 0]'
  ```
* **单独控制夹爪张开/闭合距离**：
  ```bash
  bash agent_control/scripts/operation/gripper.sh --gripper_dist 0.07
  ```

## 4. 单步调试与视觉核验子操作

当人工联调手眼精度、排查抓取偏差，或用户要求“先停在观测位/二次定位完先让我看一眼再抓”时，请调用以下原子子操作脚本：

| 阶段 | 脚本路径 | 功能说明与输出产物 |
| :--- | :--- | :--- |
| 单帧采图 | [capture_rgbd.sh](../../scripts/operation/capture_rgbd.sh) | 机械臂不动，保存多帧滤波后的 RGB-D（仅彩色图去畸变）及位姿 -> `runtime/capture_color.png`、`capture_depth.png`、`capture_meta.json` |
| 单视角识别 | [detect_single.sh](../../scripts/operation/detect_single.sh) | 机械臂不动，识别当前视角物体（支持 `--rgb_path` / `--depth_path` 离线回放）-> `runtime/single_view_vis.png` |
| 抓取 1/4：选目标 | [grasp_select.sh](../../scripts/operation/grasp_select.sh) | `--label "<名称>" [--approx_xy '[x,y]']` -> 选中结果写入 `runtime/active_target.json` |
| 抓取 2/4：去观测位 | [grasp_observe.sh](../../scripts/operation/grasp_observe.sh) | 读取 `active_target.json`，移动到上方 `15 cm + XY 偏移` 处停住（可配合 `capture_rgbd.sh` 检查是否被夹爪遮挡） |
| 抓取 3/4：二次定位 | [grasp_relocalize.sh](../../scripts/operation/grasp_relocalize.sh) | 3D->2D 提示框 + SAM2 分割 + 深度重算 `(x',y',z')` 与抓取宽度（不更新 `rz`）-> **查看 `runtime/relocalize_vis.png`** 核验提示框与红色新抓取点 |
| 抓取 4/4：物理抓取 | [grasp_execute.sh](../../scripts/operation/grasp_execute.sh) | 读取 `active_target.json` 中的精定位坐标与轮廓宽度，执行平移正上方 -> 下探 -> 合爪 -> 抬升 |

* **半程暂停快捷参数**：执行 `bash agent_control/scripts/operation/grasp.sh --label "cube" --stop_after_relocalize 1` 可在完成前 3 步（二次定位）后自动暂停退出，查看 `agent_control/runtime/relocalize_vis.png` 确认无误后，再运行 `bash agent_control/scripts/operation/grasp_execute.sh` 完成下探抓取。

## 5. 结果校验与详细参考手册

* **每次调用后的校验准则**：
  1. 解析输出末尾 `===AGENT_RESULT_JSON_BEGIN===` 与 `===AGENT_RESULT_JSON_END===` 之间的 JSON，确认 `"ok": true`。
  2. 执行二次定位后，关注 `relocalize.shift_xy_mm`（平面修正毫米数）与 `gripper_plan.close_gripper_dist`；若修正量较大（例如 `> 40 mm`）或正在排查抓取精度，主动读取查看 `agent_control/runtime/relocalize_vis.png`。
* **完整命令行参数表、`config.sh` 相机话题与抓取高度模式切换、JSON 数据结构与故障排查指南**：请按需阅读 [references/operations_reference.md](./references/operations_reference.md)。
