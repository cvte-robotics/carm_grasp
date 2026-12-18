# carm_grasp

基于 CARM 机械臂、ROS2 和 RGB-D 相机的抓取示例工程，覆盖机械臂控制、相机与手眼标定、夹爪标定、动作模板录制回放、基于 AprilTag 的 2D / 3D 抓取示例，以及面向 AI Agent 与人工联调的无标记桌面视觉抓取模块（`agent_control`）。

<div align="center">
  <table>
    <tr>
      <td align="center"><img src="docs/grasp_2d.gif" height="480"></td>
      <td width="40"></td>
      <td align="center"><img src="docs/grasp_3d.gif" height="480"></td>
    </tr>
    <tr>
      <td align="center"><sub>2D抓取</sub></td>
      <td></td>
      <td align="center"><sub>3D抓取</sub></td>
    </tr>
  </table>
</div>

> **注意：**
> - `examples/benchmark` 中的 2D / 3D 抓取示例假设目标表面可稳定检测到 AprilTag；若需识别并抓取无标记日常桌面物体（支持人工 `.sh` 联调与 AI Agent 调用），请参见 [agent_control/README.md](./agent_control/README.md)。
> - 3D 抓取与 `agent_control` 均依赖 RGB-D 图像、手眼标定和夹爪几何模型（可通过本仓库标定流程生成）。
---

## 硬件支持

| 硬件 | 说明 |
|------|------|
| **CARM 机械臂** | 自研多轴机械臂（关节数动态获取），支持 Position / MIT / TEACH / PF 控制模式，支持多机械臂系统（通过 `arm_index` 区分） |
| **Intel RealSense D405** | RGB-D 相机（眼在手），彩色 + 深度对齐 |
| **Orbbec Gemini 305** | RGB-D 相机（眼在手），彩色 + 深度对齐 |

---

## 所需物料

| 物料 | 说明 | 图例 |
|------|------|------|
| **标定板** | AprilTag 标定板（≥4 个 tag，推荐 6×6），用于相机内参标定和手眼标定<br/>图片路径：`docs/calib_board.png` | <img src="docs/real_calib_board.jpg" width="400"> |
| **夹爪标定工具** | 中心贴有 AprilTag（ID=0）（4×4 cm）的平板，用于标定夹爪→相机位姿<br/>3D打印文件路径：`docs/obj_calib_gripper.stl`<br/>图片路径：`docs/apriltag0.png` | <img src="docs/real_obj_calib_gripper0.jpg" width="400"> |
| **抓取物体** | 贴有 AprilTag（ID=0）（4.5×4.5 cm）的方块，用于抓取演示<br/>3D打印文件路径：`docs/obj_with_apriltag.stl`<br/>图片路径：`docs/apriltag0.png` | <img src="docs/real_obj_tag.jpg" width="400">
| **相机支架** | 将相机固定在机械臂末端，确保相机 Z 轴与末端 Z 轴夹角 < 45° | <img src="docs/cam_bracket.jpg" width="400"> |

---
## 环境准备

在运行任何脚本之前，请确保以下硬件和软件环境已就绪。

### 1. 机械臂连接

- 给 CARM 机械臂上电，确认机械臂与控制 PC 在同一局域网。
- 默认 IP 地址为 `10.42.0.101`，可通过 `ping 10.42.0.101` 验证连通性。
- 若 IP 不同，所有 Python 脚本中 `ArmWrapper` 的 `ip` 参数需对应修改。

### 2. 相机驱动与话题验证

根据你的相机型号启动对应驱动，确保 ROS2 话题正常发布：

| 相机 | 彩色话题（参考） | 深度话题（参考） |
|------|-----------------|-----------------|
| Intel RealSense D405 | `/realsense/d405/color/image_rect_raw` | `/realsense/d405/aligned_depth_to_color/image_raw` |
| Orbbec Gemini 305 | `/gemini305/color/image_raw` | `/gemini305/depth/image_raw` |

> 实际话题名取决于你的驱动配置，请用 `ros2 topic list` 确认。

验证步骤：
```bash
# 1. 确认 ROS2 环境已 source（Foxy 或 Humble 二选一）
source /opt/ros/humble/setup.bash

# 2. 查看话题列表，确认彩色/深度/CameraInfo( 可选 ) 话题存在
ros2 topic list | grep -E "color|depth|camera_info"

# 3. 用 rqt_image_view 预览图像，确认画面正常
ros2 run rqt_image_view rqt_image_view
```

### 3. ROS_DOMAIN_ID 设置

如果同一网络中有多台 ROS2 设备，需设置 `ROS_DOMAIN_ID` 隔离通信。所有 shell 脚本默认设为 `1`，请根据实际网络环境修改：

```bash
export ROS_DOMAIN_ID=1   # 0-101，确保所有设备一致
```

### 4. 相机安装要求

- 相机通过支架固定于机械臂末端（eye-in-hand 配置）。
- 确保相机 Z 轴与末端 Z 轴夹角 < 45°，以获得良好的深度观测角度。
- 安装完毕后，相机相对于末端的位置不应再发生变化（否则需重新手眼标定）。

### 5. 工作区布局建议

```
        ┌──────────────┐      ┌─────────────┐
        │   机械臂基座   │-----│  [放置区]     │
        └──────┬───────┘      └─────────────┘
               │
        ┌──────┴───────┐
        │   操作区域    │
        │              │
        │  [抓取物体]   │
        └──────────────┘
```

- 抓取物体和放置区域应在机械臂的工作空间内。
- 标定时将标定板平放于操作区域，确保机械臂能到达标定板的多个视角。

---
## 依赖

| 组件 | 版本 | 用途 |
|------|------|------|
| [apriltag2](https://github.com/cvte-robotics/apriltag2) | — | AprilTag 检测与位姿估计 |
| [carm](https://pypi.org/project/carm/) | — | CARM 机械臂 Python SDK |
| ROS2 (Foxy / Humble) | — | `rclpy`、`cv_bridge`、`message_filters`、`tf2_ros` |
| numpy | 1.24.4 | 数值计算 |
| opencv-python | 4.7.0.72 | 图像处理、相机标定、手眼标定 |
| open3d | 0.19.0 | 点云处理与可视化 |
| mmengine | — | 配置文件读写 |
| transforms3d | — | 三维刚体变换（四元数/旋转矩阵/欧拉角互转） |

### 安装示例

```bash
# Python 依赖
pip install numpy==1.24.4 opencv-python==4.7.0.72 open3d==0.19.0 mmengine transforms3d

# CARM SDK
pip install carm
```

> `apriltag2` 的安装方式取决于你的环境，请按项目的 README.md 说明配置。

---

## 目录结构

```
carm_grasp/
├── core/                          # 核心库：机械臂封装、视觉匹配、ROS2 工具、几何变换
│   ├── arm_wrapper.py             #    CARM 机械臂 SDK 统一封装
│   ├── arm_utils.py               #    夹爪几何模型 (GripperBody) 与碰撞检测 (CollisionDetector)
│   ├── arm_ros_utils.py           #    机械臂 ROS2 工具：位姿发布、Marker 可视化、ArmNode
│   ├── cam_ros_utils.py           #    相机 ROS2 节点：多话题时间同步订阅 (CamNode)
│   ├── vision_utils.py            #    视觉工具：点云生成、2D/3D AprilTag 匹配器、投影变换
│   └── utils.py                   #    通用工具：彩色打印、键盘读取、标定文件读写、TF 工具
│
├── examples/
│   ├── common/
│   │   ├── src/                   # 基础能力示例
│   │   │   ├── action_record.py   #   动作模板录制
│   │   │   ├── action_play.py     #   动作模板回放
│   │   │   ├── auto_collect.py    #   自动采集（按模板依次执行并保存机械臂状态+图像）
│   │   │   ├── arm_node.py        #   机械臂 ROS2 状态发布节点
│   │   │   ├── calib_camera.py    #   相机内参标定（基于 AprilTag 标定板）
│   │   │   ├── calib_gripper.py   #   夹爪标定（夹爪→相机位姿）
│   │   │   ├── calib_handeye.py   #   手眼标定（AX=XB）
│   │   │   ├── collect_handeye.py #   手动采集手眼标定图像与机械臂位姿
│   │   │   └── verify_handeye.py  #   手眼标定验证工具
│   │   └── scripts/               # 对应 shell 启动脚本
│   │
│   ├── benchmark/
│   │   ├── src/                   # 抓取基准示例
│   │   │   ├── create_tmpl_grasp_2d.py  # 创建 2D 抓取模板
│   │   │   ├── test_tmpl_grasp_2d.py    # 测试 2D 视觉伺服抓取
│   │   │   ├── create_tmpl_grasp_3d.py  # 创建 3D 抓取模板
│   │   │   └── test_tmpl_grasp_3d.py    # 测试 3D 视觉伺服抓取
│   │   └── scripts/               # 对应 shell 启动脚本
│   │
│   └── extra/                     # 扩展示例
│       ├── src/
│       │   ├── mono/              # 单目 AprilTag 定位
│       │   │   ├── record_tag_trajectory.py   # 多目标示教轨迹录制
│       │   │   ├── replay_tag_trajectory.py   # 视觉对齐后回放探针动作
│       │   │   ├── collect_pose_pair.py       # 采集参考/目标状态对
│       │   │   ├── verify_pose_delta.py       # 验证单个位姿增量
│       │   │   └── view_board_pose_error.py   # 查看标定板定位误差
│       │   └── rgbd/              # RGB-D AprilTag 与深度平面融合定位
│       │       ├── collect_pose_pair.py
│       │       ├── verify_pose_delta.py
│       │       ├── view_board_pose_error.py
│       │       └── rgbd_board_locator.py      # RGB-D 标定板定位模块
│       └── scripts/               # mono/、rgbd/ 下的同名 shell 启动脚本
│
├── demo/                          # 开箱即用演示（预配置好的脚本 + 示例数据）
│   ├── data/
│   │   ├── action/                #   预录制动作模板（标定用 / 采集用）
│   │   ├── calib/                 #   标定结果（D405 / G305 相机参数、手眼矩阵、夹爪模型）
│   │   │                          #   ⚠ 仅供格式参考，实际使用需用自己的硬件重新标定
│   │   ├── collect/               #   采集数据样例
│   │   ├── benchmark/             #   抓取模板样例（grasp_2d / grasp_3d）
│   │   ├── extra/                 #   扩展示例的录制模板
│   │   └── agent_control/         #   Agent 控制模块的离线测试样例数据
│   └── scripts/                   #   可直接运行的启动脚本（action_record、auto_collect、标定、测试）
│
├── agent_control/                 # AI Agent 控制与无标记桌面视觉抓取模块（详见 agent_control/README.md）
│   ├── src/
│   │   ├── segment/               #   Qwen + SAM2 开放词汇分割 WebSocket 服务端与客户端
│   │   └── operation/             #   4 自由度 PF 模式运动、多视角 3D 点云定位、两阶段闭环抓取与放置
│   ├── scripts/                   #   分割服务与高层/原子操作 shell 脚本（config.sh 集中配置）
│   ├── skills/carm-grasp-control/ #   面向 AI Agent 的控制技能（SKILL.md）与研究人员提示词模板
│   └── README.md                  #   agent_control 模块完整说明
│
├── docs/                          # README 图片、动画、标定板及 3D 打印模型
├── rviz/                          # RViz 配置文件
├── scripts/                       # 通用脚本（open_rviz.sh）
└── results/                       # 调试/运行结果输出
```

---

## 工作流程

> 每个标定任务的实际流程是：**录制轨迹 → 自动采集 → 执行标定**。相机标定和手眼标定需要分别录制不同的采集轨迹。

```mermaid
flowchart TD
    subgraph camera_calib ["相机标定（可跳过，如果已知内参）"]
        A1["① 录制相机标定采集轨迹<br/>action_record.py"] --> A2["② 自动采集标定板图像<br/>auto_collect.py"]
        A2 --> A3["③ 相机内参标定<br/>calib_camera.py → cam_params.json"]
    end
    subgraph handeye_calib ["手眼标定（可跳过，如果已知手眼矩阵）"]
        B1["④ 录制手眼标定采集轨迹<br/>action_record.py"] --> B2["⑤ 自动采集图像+位姿<br/>auto_collect.py"]
        B2 --> B3["⑥ 手眼标定<br/>calib_handeye.py → calib_handeye.json"]
    end
    A3 --> B1
    B3 --> V["⑦ 验证手眼标定（可选）<br/>verify_handeye.py"]
    V --> C["⑧ 夹爪标定（仅 3D 抓取需要）<br/>calib_gripper.py → gripper_body.json"]
    C --> D{选择抓取模式}
    D -->|2D| E["⑨ 创建 2D 抓取模板<br/>create_tmpl_grasp_2d.py"]
    D -->|3D| F["⑨ 创建 3D 抓取模板<br/>create_tmpl_grasp_3d.py"]
    E --> G["⑩ 测试 2D 抓取<br/>test_tmpl_grasp_2d.py"]
    F --> H["⑩ 测试 3D 抓取<br/>test_tmpl_grasp_3d.py"]
```

### 前置步骤（标定）

#### 相机内参标定（步骤 ① → ② → ③）

1. **录制采集轨迹** — 运行 `action_record.py`，在拖动模式下将机械臂移动到标定板的不同视角，按 `s` 保存各姿态。需确保标定板在图像中占比适中、角度多样、覆盖视野的各个区域。保存的模板写入 `calib_camera` 目录。
2. **自动采集图像** — 运行 `auto_collect.py`（相机标定配置），机械臂自动依次执行上一步录制的模板，在每个位姿采集彩色图像。
3. **执行标定** — 运行 `calib_camera.py`，读取图像执行针孔模型标定，生成 `cam_params.json`。

<p align="center"><img src="docs/auto_collect.gif" width="640"></p>

> **标定板参数说明**：`calib_board_info` 格式为 `[tag_size, space_size, tag_rows, tag_cols]`，单位均为米。例如 `[0.0352, 0.01056, 6, 6]` 表示单个 tag 边长 35.2mm，tag 间距 10.56mm，共 6×6 个 tag。请根据你实际打印的标定板测量并替换。

#### 手眼标定（步骤 ④ → ⑤ → ⑥）

1. **录制采集轨迹** — 再次运行 `action_record.py`，录制一组新的轨迹模板。注意：手眼标定的轨迹需要让标定板始终在视野内，且末端姿态变化足够丰富（平移 + 旋转），保存到 `calib_handeye` 目录。
2. **自动采集** — 运行 `auto_collect.py`（手眼标定配置），同时采集彩色图、深度图和机械臂末端位姿。
3. **执行标定** — 运行 `calib_handeye.py`，求解 $AX = XB$ 得到末端到相机的变换矩阵 $T_{end}^{cam}$，生成 `calib_handeye.json`。

> 也可运行 `collect_handeye.py`，拖动机械臂并在图像窗口中按 `s`，直接成对保存彩色图像、末端位姿和对应动作模板；按 `p` 切换 POSITION / TEACH 模式，按 `Esc` 完成并写入 `arm_pose.json`。

#### 手眼标定验证（步骤 ⑦，可选）

使用 `verify_handeye.py` 以交互方式验证眼在手标定结果 $T_{end}^{cam}$ 的准确性。保持标定板相对基座固定，运行后通过图像窗口按键操作：
- `i`：记录参考图像、机械臂末端位姿与标定板位姿 $T_{cam}^{board}$；
- `c`：移动机械臂后，根据参考状态与当前末端位姿预测标定板位姿，与当前图像定位结果比较，输出旋转/平移误差，并保存角点对比图（蓝色为实测角点，红色为预测角点）；
- `m`：切换机械臂 POSITION / TEACH 控制模式；
- `Esc`：退出。

调试图像保存到 `results/calib/verify_handeye`（`init.png`、`curr.png`、`diff.png`）。

```bash
bash examples/common/scripts/verify_handeye.sh
```

#### 夹爪标定（步骤 ⑧）

使末端朝下，张开夹爪并对准夹爪上的 AprilTag（ID=0）平面，用 `calib_gripper.py` 采集 RGB-D 图像估计夹爪位姿，生成 `gripper_body.json`。

<p align="center">
  <img src="docs/real_obj_calib_gripper1.jpg" height="300">
  <img src="docs/calib_gripper.png" height="300">
</p>

### 抓取模式

#### 2D 抓取（3 自由度：$x, y, \theta$）

适用于物体放置在水平面（与机械臂基座的XOY平面平行）上、仅需平面定位的场景（目前不允许视野里仅允许存在一个贴了 apriltag 的物体）。

<p align="center"><img src="docs/grasp_2d.gif" height="480"></p>

**模板录制** (`create_tmpl_grasp_2d.py`) — 录制 5 个状态：抓取位姿、近距检测位姿（×2）、远距检测位姿（×2），保存物体在图像中的 2D 位姿和末端状态。

| 状态 | 说明 | 示意图 |
|------|------|--------|
| grasp | 抓取位姿：末端朝下，夹爪张开至刚好能抓取物体 | <img src="docs/grasp_2d_grasp.jpg" height="240"> |
| near / next_near | 近距检测位姿：略高于抓取位姿，末端朝下，夹爪张开至最大 | <img src="docs/grasp_2d_near.jpg" height="200"> <img src="docs/grasp_2d_near_next.jpg" height="200"> |
| far / next_far | 远距检测位姿：末端朝下，夹爪张开至最大 | <img src="docs/grasp_2d_far.jpg" height="200"> <img src="docs/grasp_2d_far_next.jpg" height="200"> |

**视觉伺服抓取** (`test_tmpl_grasp_2d.py`)：
- 使用「虚拟相机」归一化坐标系，在 near/far 模板之间线性插值 Jacobian 比值
- 迭代调整末端位姿直到物体在图像中的观测与模板一致（平移 < 1mm，旋转 < 2°），再执行抓取

#### 3D 抓取（6 自由度）

适用于物体在空间中具有任意位姿的场景。

<p align="center"><img src="docs/grasp_3d.gif" height="480"></p>

**模板录制** (`create_tmpl_grasp_3d.py`) — 录制 2 个状态：抓取位姿和预备位姿，保存物体在相机坐标系中的 3D 位姿 $T_{cam}^{model}$。

| 状态 | 说明 | 示意图 |
|------|------|--------|
| grasp | 抓取位姿：末端朝下，夹爪张开至刚好能抓取物体 | <img src="docs/grasp_2d_grasp.jpg" height="240"> |
| ready | 预备位姿：略高于抓取位姿，便于过渡到抓取位姿 | <img src="docs/grasp_2d_near.jpg" height="240"> |

**视觉伺服抓取** (`test_tmpl_grasp_3d.py`)：
1. **Match** — 匹配物体，获取初始 $T_{cam}^{model}$
2. **Compute & Move** — 计算预备位姿使物体在相机中的位姿与模板一致，移动机械臂
3. **Refine** — 迭代细化（track → 重算预备位姿 → 移动），最多 2 轮
4. **Grasp** — 执行最终抓取位姿 → 闭合夹爪 → 抬高
5. 包含基于夹爪几何模型的简易碰撞检测（夹爪投影到深度图判断干涉）

---

## core 模块 API 概览

### `arm_wrapper.py` — ArmWrapper

CARm 机械臂 SDK 的统一封装类。

```python
from core.arm_wrapper import ArmWrapper

arm = ArmWrapper(ip="10.42.0.101", control_mode=ArmWrapper.ControlMode.POSITION, speed_level=50, arm_index=0)

# 控制模式
arm.set_control_mode(ArmWrapper.ControlMode.PF)   # POSITION / MIT / TEACH / PF

# 运动控制
arm.set_joints(arm.zero_joints)                    # 关节角控制（关节数动态获取）
arm.set_pose(T_base_end)                           # 末端位姿控制 (4×4)
arm.set_gripper_dist(0.05)                         # 夹爪开度 (m)
joints_list = arm.inverse_kinematics([T_base_end]) # 批量逆运动学；无解项返回空列表

# 状态查询
T = arm.get_pose()                                 # 末端位姿
joints = arm.get_joints()                          # 关节角
dist = arm.get_gripper_dist()                      # 夹爪距离
arm.set_speed_level(80)                            # 速度 1-100
```

### `arm_utils.py` — GripperBody / CollisionDetector

- **GripperBody**：用两个矩形面片建模夹爪几何体，支持从 AprilTag 角点初始化夹爪→相机位姿，以及计算任意目标坐标系下的夹爪 3D 顶点。
- **CollisionDetector**：将夹爪投影到参考深度图，通过比较投影深度与真实深度检测碰撞（仅适用于 eye-in-hand）。

### `cam_ros_utils.py` — CamNode

多话题时间同步的 ROS2 相机节点，基于 `message_filters.ApproximateTimeSynchronizer`。

```python
cam_node = CamNode(
    img_topic_list=["/color/image_raw", "/depth/image_raw"],
    reliability=1  # 0=SYSTEM_DEFAULT, 1=RELIABLE, 2=BEST_EFFORT
)
imgs = cam_node.get_frames()  # 获取一帧同步图像
```

### `arm_ros_utils.py` — ArmNode / TargetArmNode

- **ArmNode**：发布实际机械臂末端位姿、关节角和夹爪 Marker。
- **TargetArmNode**：发布规划中的目标末端位姿和夹爪 Marker，用于在 RViz 中预览。
- `pose_to_msg()`、`pose_to_transform_stamped()`：将 4×4 位姿矩阵转换为 ROS2 位姿或 TF 消息。

### `vision_utils.py` — 视觉匹配与工具

| 类/函数 | 说明 |
|---------|------|
| `TagMatcher2D` | 2D AprilTag 匹配器，输出标签 ID、角点、归一化平面位姿 $(nx, ny, \theta)$ |
| `TagMatcher3D` | 3D AprilTag 匹配器，输出标签 ID、角点、$T_{cam}^{tag}$，支持 match/track 两种模式 |
| `rgbd_to_point_cloud()` | RGB-D → 彩色点云 (Open3D) |
| `depth_to_point_cloud()` | 深度图 → 点云 |
| `depth_mean_filter()` | 多帧深度图均值滤波（按观测次数加权） |
| `compute_locate_error()` | 计算定位误差（位置 mm + 角度 deg），支持对称物体 |
| `compute_projective_transformation()` | 计算虚拟相机投影变换矩阵 |
| `compute_tag_pose_2d()` | 从 AprilTag 2D 角点计算平面位姿 |
| `compute_tag_mask()` | 生成标签区域掩码 |

### `utils.py` — 通用工具

| 函数 | 说明 |
|------|------|
| `read_cam_params()` | 读取相机内参 JSON |
| `read_calib_handeye()` | 读取手眼标定结果 JSON |
| `read_rgbd_params()` | 读取 RGB-D 相机参数（内参 + 深度缩放） |
| `inv_tf()` | 求位姿矩阵的逆 |
| `wait_key()` | 等待按键（支持 debug 模式暂停） |
| `KeyboardReader` | 非阻塞键盘读取类 |
| `reset_empty_str()` | 空字符串转 None，路径规范化 |

---

## 快速开始

> **说明**：`demo/` 目录提供了预配置的 shell 脚本和示例数据，适合快速体验。`examples/` 目录是参考实现源码。首次使用时，建议先阅读 `demo/scripts/*.sh` 中的参数配置，根据实际硬件修改话题名、`ROS_DOMAIN_ID` 等参数。

### 前置要求

- 已完成 [环境准备](#环境准备) 中的所有步骤。
- 机械臂可通过 `carm` 正常连接（默认 IP：`10.42.0.101`）。
- 相机驱动已启动，ROS2 话题正常发布（用 `ros2 topic list` 验证）。
- 根据实际设备修改对应 `.sh` 中的话题名、`ROS_DOMAIN_ID`。
- shell 脚本同时写了 `source /opt/ros/foxy/setup.bash` 和 `source /opt/ros/humble/setup.bash`，请**注释掉不需要的那一行**。

---

### 完整操作步骤

> 如果你已有标定文件，可直接跳到第 9 步。也可直接使用 `demo/data/calib/` 下的预置标定结果快速体验。

#### 第一阶段：相机内参标定（步骤 ①–③）

```bash
cd demo/scripts

# ① 录制相机标定用的采集轨迹
#    修改 action_record.sh：将 tmpl_dir 指向 calib_camera 目录
#    （拖动机械臂到标定板的不同视角，按 s 保存）
./action_record.sh

# ② 自动采集标定板图像
#    修改 auto_collect.sh：
#      - 注释掉手眼标定的配置，启用相机标定的配置
#      - 确认 img_topic_list 仅包含彩色话题
#      - data_dir 指向 calib_camera 目录
./auto_collect.sh

# ③ 执行相机标定 → 生成 cam_params.json
#    修改 calib_camera.sh：确认 calib_board_info 的 tag 尺寸与实际一致
./calib_camera.sh
```

#### 第二阶段：手眼标定（步骤 ④–⑥）

```bash
cd demo/scripts

# ④ 录制手眼标定用的采集轨迹
#    修改 action_record.sh：将 tmpl_dir 指向 calib_handeye 目录
#    （轨迹需要让标定板始终在视野内，末端姿态变化足够丰富）
./action_record.sh

# ⑤ 自动采集图像 + 机械臂位姿
#    修改 auto_collect.sh：
#      - 启用手眼标定的配置（彩色 + 深度话题）
#      - data_dir 指向 calib_handeye 目录
./auto_collect.sh

# ⑥ 执行手眼标定 → 生成 calib_handeye.json
#    修改 calib_handeye.sh：确认 cam_params_path 指向上一步生成的 cam_params.json
./calib_handeye.sh
```

#### 验证手眼标定（步骤 ⑦，可选）

```bash
# ⑦ 验证手眼标定结果
#    修改 verify_handeye.sh：确认 cam_params_path、calib_handeye_path、color_img_topic 等参数
bash examples/common/scripts/verify_handeye.sh
```

> 验证模式会驱动机械臂移动到使相机观测与模板一致的目标位姿，观察末端是否准确抵达标定板上的预期位置，以检验手眼标定精度。

#### 第三阶段：夹爪标定（步骤 ⑧，仅 3D 抓取需要）

```bash
cd demo/scripts

# ⑧ 夹爪标定 → 生成 gripper_body.json
#    修改 calib_gripper.sh：确认话题名、cam_params_path、calib_gripper_path
./calib_gripper.sh
```

#### 验证标定结果

```bash
# 启动 RViz 检查 TF 树和点云对齐情况（项目根目录执行）
bash scripts/open_rviz.sh

# 另开终端，启动机械臂状态发布节点（观察 arm_end→camera 的 TF）
bash examples/common/scripts/arm_node.sh
```

> 在 RViz 中检查：
> - TF 树中 `base_link → arm_end → camera_link` 的变换是否合理（相机应位于末端附近）。
> - 点云与机械臂模型的相对位置是否一致。

#### 第四阶段：2D 抓取（步骤 ⑨–⑩）

```bash
# ⑨ 创建 2D 抓取模板
#    修改 examples/benchmark/scripts/create_tmpl_grasp_2d.sh：确认话题名、cam_params_path、tmpl_dir
bash examples/benchmark/scripts/create_tmpl_grasp_2d.sh
#    交互录制：g→抓取位姿, n→near, b→next_near, f→far, d→next_far

# ⑩ 测试 2D 抓取
#    修改 demo/scripts/test_tmpl_grasp_2d.sh：
#      - 确认话题名、cam_params_path、calib_handeye_path、tmpl_dir
#      - 填入 detect_pose 和 place_pose（获取方法见下文）
bash demo/scripts/test_tmpl_grasp_2d.sh
```

#### 第四阶段：3D 抓取（步骤 ⑨–⑩）

```bash
# ⑨ 创建 3D 抓取模板
#    修改 examples/benchmark/scripts/create_tmpl_grasp_3d.sh：确认话题名、cam_params_path、calib_handeye_path、tmpl_dir
bash examples/benchmark/scripts/create_tmpl_grasp_3d.sh
#    交互录制：g→抓取位姿, r→预备位姿（同时匹配 T_cam_model）

# ⑩ 测试 3D 抓取
#    修改 demo/scripts/test_tmpl_grasp_3d.sh：
#      - 确认话题名、cam_params_path、calib_handeye_path、calib_gripper_path、tmpl_dir
#      - 填入 detect_pose 和 place_pose
bash demo/scripts/test_tmpl_grasp_3d.sh
```

---

### 如何获取 detect_pose / place_pose

这两个参数是机械臂末端在基座坐标系下的位姿 `[tx, ty, tz, qx, qy, qz, qw]`，需要根据实际工位设置。获取方法：

1. **启动 arm_node**（在另一个终端）：
   ```bash
   bash examples/common/scripts/arm_node.sh
   ```
2. **拖动机械臂**到检测位置（能看到目标物体的安全高度），按 `v` 键打印当前末端位姿。
3. **复制终端输出**的位姿数组，填入 `test_tmpl_grasp_*.sh` 的 `detect_pose` 变量。
4. 同理，拖动到放置位置，获取 `place_pose`。

---

### 动作录制与回放

```bash
./action_record.sh    # 录制通用动作模板
./action_play.sh      # 回放动作模板
```

---

### 常见问题

| 问题 | 排查方向 |
|------|----------|
| 抓取位姿明显不对 | 优先检查 `calib_handeye.json`、`cam_params.json` 和话题配置是否与当前相机匹配 |
| AprilTag 检测不到 | 检查光照是否均匀、tag 与相机平面夹角是否 < 60°、tag 在图像中像素尺寸是否 > 20px |
| 相机标定重投影误差过大（> 1px） | 增加有效图像数量（≥15 张）、确保标定板覆盖视野各区域、避免运动模糊 |
| 手眼标定结果异常 | 检查 `arm_pose.json` 中图片编号与图像文件名是否对齐、确认 `eye_in_hand=true` |
| 深度图全黑或噪声大 | 检查深度话题名是否正确、物体是否在相机有效深度范围内（D405: ~7cm–50cm） |
| 夹爪标定位置偏差 | 确保 AprilTag（ID=0）平面平整、深度图质量良好、夹爪实际尺寸与 `gripper_size` 一致 |
| `./xxx.sh: No such file or directory` | 创建模板脚本在 `examples/benchmark/scripts/`，测试脚本在 `demo/scripts/`，注意区分 |
| 2D / 3D 抓取脚本均依赖手眼标定结果 | 3D 抓取额外依赖 `gripper_body.json`，请确保所有依赖文件路径正确 |
| shell 脚本 ROS2 环境报错 | 确认已注释掉不适用的 ROS2 版本（Foxy 或 Humble 只保留一个 `source` 行） |
| 机械臂连接失败 | `ping 10.42.0.101` 检查网络、确认机械臂已上电、检查防火墙设置 |
| `demo/data/` 下的预置标定结果不可用 | 预置数据仅供格式参考，实际使用时必须用你自己的硬件重新标定 |

---

## Agent 控制与无标记桌面抓取（agent_control）

完成上述相机内参、手眼标定与夹爪标定后，可使用 [`agent_control`](./agent_control/README.md) 模块对**无 AprilTag 标记的日常桌面物体**进行开放词汇检测、两阶段闭环抓取与放置。该模块既支持人工通过 `.sh` 脚本逐步联调，也支持 AI Agent（如 Antigravity、Workbuddy 等）直接编排调用：

- **4 自由度 `PF` 防撞运动控制**：机械臂默认运行于 `PF`（力位混合）模式以保护末端与夹爪，封装末端 `(x, y, z, rz)` 4 自由度移动与夹爪开度调节，支持根据夹爪几何标定自动将两指张开方向对齐物体短边。
- **开放词汇多视角 3D 感知**：结合 Qwen + SAM2 WebSocket 分割服务与基座系 3D 点云解算，支持按笛卡尔位姿列表（`DETECT_POSE_LIST`）多视角扫描桌面并融合去重。
- **两阶段闭环精定位抓取与放置**：移动到目标上方无遮挡偏移观测位后，结合深度前景连通域、骨架正样本/桌面负样本提示点与 SAM2 进行二次精定位（含先验评分校验与 Qwen 回退）；支持按物体 3D 高度自适应计算下探深度、按抓取点轮廓宽度自动计算夹爪闭合距离，并在物理抓取后自动将旧检测缓存标记为失效以防碰撞误抓。
- **双模操作接口与 Agent Skill**：所有高层任务（`scan_scene.sh`、`grasp.sh`、`place.sh`、`move.sh`）与原子调试子操作均输出结构化 JSON 结果，并在 `agent_control/skills/carm-grasp-control/` 下提供完整的 Agent 技能定义与研究人员提示词模板。

详细配置、脚本清单与联调流程请参见 **[agent_control/README.md](./agent_control/README.md)**。

---

## 许可

MIT License — 详见 [LICENSE](./LICENSE)。

---

## 脚本参考

### common — 基础能力

#### arm_node.py

用途：持续发布机械臂位姿、关节角、夹爪 Marker，以及从 `frame_id` 到 `pc_frame_id` 的 TF，方便在 RViz 中观察状态。

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--calib_handeye_path`：手眼标定文件路径（可选，不提供则不发布夹爪 Marker 和相机 TF）。
- `--calib_gripper_path`：夹爪标定文件路径（可选，不提供则不发布夹爪 Marker）。
- `--frame_id`：机械臂基座坐标系名称（可选，默认 `base_link`）。
- `--pc_frame_id`：相机点云坐标系名称（可选，不提供则不发布相机 TF）。

交互按键：

- `q`：退出。
- `v`：打印当前关节角、末端位姿和夹爪距离。
- `a`：对齐末端 Z 轴到基座 -Z 方向。
- `c`：对齐相机 Z 轴到基座 -Z 方向（需要提供 `calib_handeye_path`）。
- `,` / `.`：缩小 / 放大夹爪开口。

运行方式：

```bash
bash examples/common/scripts/arm_node.sh
```

#### action_record.py

用途：录制非视觉动作模板（又名"动作录制"）。通过拖动或位置控制模式将机械臂移动到目标位姿，按 `s` 保存当前状态为模板。每个模板保存为一个 JSON 文件，包含：

- `T_base_end`
- `joints`
- `gripper_dist`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--tmpl_dir`：模板保存目录。

交互按键：

- `q`：退出。
- `z`：切换到位置控制模式。
- `x`：切换到拖动模式。
- `a`：对齐末端 Z 轴到基座 -Z。
- `.`：切换到下一个模板编号。
- `,`：切换到上一个模板编号。
- `e`：执行当前编号对应的模板。
- `s`：保存当前机械臂状态为模板。
- `d`：删除当前模板。

说明：

- 录制的模板可以单独用于动作回放（搭配 `action_play.py`），也可以作为 `auto_collect.py` 的采集轨迹输入。
- `demo/scripts/action_record.sh` 默认将 `tmpl_dir` 指向 `demo/data/action/calib_handeye/`，演示了为手眼标定准备采集轨迹的用法。你也可以将其指向其他目录（如 `demo/data/action/calib_camera/`），用于相机标定或其他采集任务。
- **与 `auto_collect.py` 搭配使用**：先用 `action_record.py` 录制一组覆盖标定板不同视角的机械臂位姿模板，再用 `auto_collect.py` 自动执行这些模板并在每个位姿处采集图像和机械臂数据。这是手眼标定与相机标定数据采集的推荐工作流。

运行方式：

```bash
bash examples/common/scripts/action_record.sh
```

#### action_play.py

用途：顺序读取模板目录中的 `0.json`、`1.json`、`2.json`...，循环回放模板里的关节角和夹爪开口（又名"动作回放"）。可单独使用，也可用于验证 `action_record.py` 录制的模板是否正确。

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--tmpl_dir`：模板目录。
- `--debug`：开启后，每个模板执行前都会等待确认。

行为说明：

- 启动后会先切换到 `PF` 控制模式。
- 每轮回放开始前固定等待一次确认。
- 默认 shell 脚本 `demo/scripts/action_play.sh` 指向 `demo/data/action/calib_handeye/`。

运行方式：

```bash
bash examples/common/scripts/action_play.sh
```

#### auto_collect.py

用途：读取 `action_record.py` 录制的一组动作模板，自动依次执行每个模板，并在每个位姿处采集同步图像和机械臂位姿。是手眼标定、相机标定及其他批量数据采集任务的核心自动化工具。

> **典型工作流**：`action_record.py`（录制采集轨迹）→ `auto_collect.py`（自动采集数据）→ `calib_handeye.py` / `calib_camera.py`（执行标定）

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--tmpl_dir`：动作模板目录（通常由 `action_record.py` 录制生成）。
- `--img_topic_list`：需要采集的图像话题列表，可传入多路图像（如彩色+深度）。
- `--data_dir`：结果保存目录。
- `--enable_loop`：执行完全部模板后重新从头采集。
- `--debug`：开启后，每个模板执行前等待确认。

输出内容：

- `data_dir/cam0/<idx>.png`、`data_dir/cam1/<idx>.png` ...
- `data_dir/arm_pose.json`

说明：

- 机械臂会先打开夹爪，再切换到 `PF` 控制模式执行模板。
- `arm_pose.json` 中会记录 `eye_in_hand=true`，后续 `calib_handeye.py` 会读取这个信息。
- `demo/scripts/auto_collect.sh` 内置了两套配置（注释切换）：
	- **手眼标定采集**：模板目录指向 `demo/data/action/calib_handeye/`，采集彩色+深度图，结果写入 `demo/data/collect/<camera>/calib_handeye/`。
	- **相机标定采集**：模板目录指向 `demo/data/action/calib_camera/`，仅采集彩色图，结果写入 `demo/data/collect/<camera>/calib_camera/`。
- 你也可以用 `action_record.py` 为任意采集任务录制自定义模板，然后交给 `auto_collect.py` 批量执行。

运行方式：

```bash
bash examples/common/scripts/auto_collect.sh
```

#### collect_handeye.py

用途：交互式采集手眼标定数据。每次保存都会同步记录当前彩色图像、机械臂末端位姿和动作模板，适合直接拖动机械臂选择标定视角。

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--color_img_topic`：彩色图像话题。
- `--data_dir`：结果保存目录；若目录已存在，程序会在确认后清空并重新采集。
- `--eye_in_hand`：将采集结果标记为眼在手数据。

输出内容：

- `data_dir/cam0/<idx>.png`
- `data_dir/arm_pose.json`
- `data_dir/action/<idx>.json`

交互按键：

- `s`：保存当前图像、末端位姿和动作模板。
- `p`：切换 POSITION / TEACH 控制模式。
- `Esc`：结束采集并写入 `arm_pose.json`。

运行方式：

```bash
bash examples/common/scripts/collect_handeye.sh
```

#### calib_camera.py

用途：读取图像目录中的标定板图片，执行针孔相机标定。

主要参数：

- `--calib_board_info`：标定板信息，格式为 `[tag_size, space_size, tag_rows, tag_cols]`。
- `--img_dir`：图像目录。

输入要求：

- 图像目录中读取 `*.png`。
- 至少需要 10 张有效图像。
- 每张有效图像里至少要能得到足够的 AprilTag 角点用于标定。

输出内容：

- 在 `img_dir` 的父目录下生成 `cam_params.json`。

质量判断：

- 终端会输出每张图像的重投影误差（reprojection error），一般 **< 0.5 px** 为优秀，**< 1.0 px** 可接受。
- 若误差过大，检查标定板参数是否与实物一致、图像是否清晰、标定板是否覆盖了视野的各个区域。

运行方式：

```bash
bash examples/common/scripts/calib_camera.sh
```

#### calib_handeye.py

用途：读取机械臂位姿和对应图像，定位标定板后执行手眼标定。

主要参数：

- `--cam_params_path`：相机参数文件路径。
- `--calib_board_info`：标定板信息，格式为 `[tag_size, space_size, tag_rows, tag_cols]`。
- `--img_dir`：图像目录。
- `--arm_pose_path`：机械臂末端位姿文件路径。

输入要求：

- `arm_pose.json` 与图像文件名编号要对应。
- `arm_pose.json` 里的 `eye_in_hand` 会决定输出 `T_armend_cam` 还是 `T_armbase_cam`。

输出内容：

- 在 `arm_pose.json` 同目录下生成 `calib_handeye.json`。

质量判断：

- 终端会输出手眼标定的平移向量和旋转矩阵，平移量应接近实际相机安装位置（通常在 5–15 cm 量级）。
- 建议在 RViz 中验证：启动 `arm_node.sh` + RViz，检查 `base_link → arm_end → camera_link` 的 TF 变换是否合理。

运行方式：

```bash
bash examples/common/scripts/calib_handeye.sh
```

#### verify_handeye.py

用途：交互式验证眼在手手眼标定结果 $T_{end}^{cam}$ 的准确性。保持标定板相对基座固定，通过图像窗口按键操作（`i` 记录参考状态、`c` 对比验证、`m` 切换 POSITION/TEACH 模式、`Esc` 退出）。

依赖：

- `data/calib/cam_params.json`
- `data/calib/calib_handeye.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--cam_params_path`：相机参数文件路径。
- `--calib_handeye_path`：手眼标定文件路径。
- `--calib_board_info`：标定板信息，格式为 `[tag_size, space_size, tag_rows, tag_cols]`。
- `--color_img_topic`：彩色图像话题。
- `--debug_dir`：调试图像保存目录（留空默认 `results/calib/verify_handeye`）。

运行方式：

```bash
bash examples/common/scripts/verify_handeye.sh
```

#### calib_gripper.py

用途：根据 AprilTag 平面和深度图估计夹爪在相机坐标系下的位姿，并生成指定的 `gripper_body.json`。

依赖：

- `data/calib/cam_params.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--cam_params_path`：包含内参、畸变参数和深度缩放的 RGB-D 相机参数文件。
- `--calib_gripper_path`：夹爪标定结果的保存路径。
- `--color_img_topic`：彩色图像话题。
- `--depth_img_topic`：深度图像话题。
- `--gripper_size`：夹爪宽度和厚度，格式为 `[width, thickness]`，单位为米。

交互按键：

- `q`：退出。
- `a`：调整末端姿态，使末端朝下。
- `,` / `.`：缩小 / 放大夹爪开口。
- `t`：采集当前 RGB-D 数据并估计夹爪位姿。
- `s`：保存标定结果到 `calib_gripper_path`。

说明：

- 当前实现会检测 AprilTag `id=0` 所在平面来估计夹爪坐标系。
- `gripper_size` 描述两片夹爪接触面的宽度和厚度，保存结果同时包含 `T_cam_gripper`。

运行方式：

```bash
bash examples/common/scripts/calib_gripper.sh
```

### benchmark — 抓取基准

#### create_tmpl_grasp_2d.py

用途：录制 2D 抓取模板。脚本保存抓取状态，以及 near / next_near / far / next_far 四组带目标观测的状态，用于后续根据图像中的目标 2D 位姿修正机械臂运动。

依赖：

- `data/calib/cam_params.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--color_img_topic`：彩色图像话题。
- `--tmpl_dir`：模板目录。

输出内容：

- `grasp/state.json`
- `near/state.json`
- `next_near/state.json`
- `far/state.json`
- `next_far/state.json`
- 每个状态目录下保存 `color.png`
- 对带视觉观测的状态额外保存 `tag.png`

其中：

- `grasp/state.json` 包含 `T_base_end` 和 `gripper_dist`。
- `near / next_near / far / next_far` 还会额外保存 `obj_pose_2d`。

交互按键：

- `a`：调整末端朝向。
- `g`：保存抓取位姿模板。
- `n`：保存 `near`。
- `b`：保存 `next_near`。
- `f`：保存 `far`。
- `d`：保存 `next_far`。

运行方式：

```bash
bash examples/benchmark/scripts/create_tmpl_grasp_2d.sh
```

推荐录制顺序：

1. 将机械臂移动到最终抓取位姿，按 `g` 保存 `grasp`。
2. 抬高到较近观察位姿，且画面中能看到目标，按 `n` 保存 `near`。
3. 在 `near` 位姿基础上做一小段平面内移动，按 `b` 保存 `next_near`。
4. 移动到更远的观察位姿，按 `f` 保存 `far`。
5. 在 `far` 位姿基础上再做一小段平面内移动，按 `d` 保存 `next_far`。

#### test_tmpl_grasp_2d.py

用途：读取 2D 模板，检测图像中的目标 2D 位姿，计算末端修正量，逐步逼近目标并完成抓取与放置。

依赖：

- `data/calib/cam_params.json`
- `data/calib/calib_handeye.json`
- `tmpl_dir/grasp/state.json`
- `tmpl_dir/near/state.json`
- `tmpl_dir/next_near/state.json`
- `tmpl_dir/far/state.json`
- `tmpl_dir/next_far/state.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--color_img_topic`：彩色图像话题。
- `--tmpl_dir`：模板目录。
- `--detect_pose`：检测位姿，格式为 `[tx, ty, tz, qx, qy, qz, qw]`。
- `--place_pose`：放置位姿，格式为 `[tx, ty, tz, qx, qy, qz, qw]`。
- `--debug`：开启后，每一步都会等待确认。

说明：

- `detect_pose` 和 `place_pose` 不是从模板目录读取，而是通过命令行参数传入。
- 你可以直接修改 `examples/benchmark/scripts/test_tmpl_grasp_2d.sh` 里的默认 JSON 字符串，也可以先用 `arm_node.py` 的 `v` 按键打印当前位姿后再填入。

默认流程：

1. 张开夹爪并移动到检测位姿。
2. 反复检测 AprilTag，迭代修正末端位姿。
3. 进入抓取位姿并合拢夹爪。
4. 抬升物体。
5. 移动到放置位姿并释放。

运行方式：

```bash
bash examples/benchmark/scripts/test_tmpl_grasp_2d.sh
```

#### create_tmpl_grasp_3d.py

用途：录制 3D 抓取所需模板。当前实现实际会保存抓取位姿和预备位姿，并在预备位姿下执行一次 3D 匹配，记录 `T_cam_model`。

依赖：

- `data/calib/cam_params.json`
- `data/calib/calib_handeye.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--color_img_topic`：彩色图像话题。
- `--depth_img_topic`：深度图像话题。
- `--tmpl_dir`：模板目录。

输出内容：

- `grasp.json`
- `ready.json`
- `grasp-color.png`
- `grasp-depth.png`
- `ready-color.png`
- `ready-depth.png`

交互按键：

- `q`：退出。
- `,` / `.`：缩小 / 放大夹爪开口。
- `a`：对齐末端 Z 轴到下方。
- `c`：对齐相机 Z 轴到下方。
- `g`：保存抓取位姿和夹爪距离。
- `r`：保存预备位姿、夹爪距离，并执行一次 3D 匹配得到 `T_cam_model`。

说明：

- 检测位姿与放置位姿仍然需要在测试阶段通过 `--detect_pose` 和 `--place_pose` 单独提供。

运行方式：

```bash
bash examples/benchmark/scripts/create_tmpl_grasp_3d.sh
```

推荐录制顺序：

1. 将机械臂移动到实际抓取位姿，按 `g` 保存 `grasp.json`。
2. 将机械臂移动到抓取前的预备位姿，确保画面与深度稳定，按 `r` 保存 `ready.json`。

#### test_tmpl_grasp_3d.py

用途：读取 3D 抓取模板和夹爪模型，通过 3D 匹配与跟踪计算预备位姿和抓取位姿，完成完整的 6D 抓取流程。

依赖：

- `data/calib/cam_params.json`
- `data/calib/calib_handeye.json`
- `data/calib/gripper_body.json`
- `tmpl_dir/grasp.json`
- `tmpl_dir/ready.json`

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--color_img_topic`：彩色图像话题。
- `--depth_img_topic`：深度图像话题。
- `--tmpl_dir`：模板目录。
- `--detect_pose`：检测位姿，格式为 `[tx, ty, tz, qx, qy, qz, qw]`。
- `--place_pose`：放置位姿，格式为 `[tx, ty, tz, qx, qy, qz, qw]`。
- `--debug`：开启后，每一步都会等待确认，并将内部调试等级提升到 3。

默认流程：

1. 打开夹爪并移动到检测位姿。
2. 通过 3D 匹配定位物体。
3. 计算并移动到预备位姿。
4. 进行最多 2 轮 3D 跟踪细化。
5. 计算抓取位姿并执行直线抓取。
6. 合拢夹爪、抬升物体。
7. 移动到放置位姿并释放。

说明：

- `detect_pose` 和 `place_pose` 同样通过命令行参数提供，不从模板目录读取。
- 默认 shell 脚本 `examples/benchmark/scripts/test_tmpl_grasp_3d.sh` 已给出示例值，请按实际工位修改。

运行方式：

```bash
bash examples/benchmark/scripts/test_tmpl_grasp_3d.sh
```

### extra — 扩展示例

#### record_tag_trajectory.py / replay_tag_trajectory.py

用途：录制并复现一组相对于 AprilTag 标定板参考位姿的机械臂动作。`mono/record_tag_trajectory.py` 保存参考观测和多个目标末端位姿；`mono/replay_tag_trajectory.py` 重新定位标定板、对齐参考位姿并进行两次细化，将示教目标迁移到当前场景，依次执行探针接近与退回动作。

`record_tag_trajectory.py` 主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--cam_params_path`：相机参数文件路径。
- `--calib_board_info`：标定板信息 `[tag_size, space_size, tag_rows, tag_cols, start_id]`。
- `--color_img_topic`：彩色图像话题。
- `--tmpl_dir`：模板保存目录。

录制按键与输出：

- `r`：保存 `reference/state.json` 和 `reference/color.png`，包含参考末端位姿、标定板到相机的变换、关节角度和关节力矩。
- `t`：保存当前目标到 `<idx>/target/state.json` 和 `<idx>/target/color.png`；目标状态包含末端位姿、关节角度和关节力矩。
- `n`：目标编号加 1，编号从 `00` 开始。
- `a`：对齐末端 Z 轴到基座 -Z；`q` 退出。

`replay_tag_trajectory.py` 在上述参数之外还需要：

- `--calib_handeye_path`：手眼标定文件路径。
- `--debug`：开启后在各运动步骤等待确认。

每轮由用户设置检测位姿：`p` 切换位置模式，`t` 切换示教模式，`q` 结束模式选择并进入执行。每个目标沿局部 Z 轴生成 -25 mm 和 -5 mm 两个位姿，以非直线运动依次接近、前探、退回；逆解失败时尝试保持 150 mm 探针针尖位置的候选姿态。

运行方式：

```bash
bash examples/extra/scripts/mono/record_tag_trajectory.sh
bash examples/extra/scripts/mono/replay_tag_trajectory.sh
```

模板目录由启动脚本中的 `tmpl_dir` 设置。目标编号应从 `00` 开始连续保存。

#### move_arm.py

用途：通过 `--target_joints`（JSON 关节角数组，单位 rad）或 `--target_pose`（仅接受 7 个数值的 JSON 数组 `[tx, ty, tz, qx, qy, qz, qw]`，平移单位 m）执行一次机械臂运动。位姿表示末端到基座的变换，两个目标参数必须且只能提供一个；`--arm_index` 默认 0，`--speed_level` 默认 20。

```bash
bash examples/extra/scripts/move_arm.sh
```

在启动脚本中配置目标，并通过 `target_args` 选择关节角度或末端位姿。

#### collect_pose_pair.py / verify_pose_delta.py

用途：采集参考/目标状态对，验证单个末端位姿增量的执行误差。单目版本位于 `src/mono/`，RGB-D 版本位于 `src/rgbd/`，同名文件通过目录区分。

采集时按 `r` 保存参考状态，按 `t` 保存目标状态；两组数据分别写入 `<tmpl_dir>/reference/` 和 `<tmpl_dir>/target/`，包含 `state.json`、`color.png`，RGB-D 版本额外保存 `depth.png`。验证脚本读取两个末端位姿，计算 `inv(ref_T_base_end) @ tgt_T_base_end`，调用参考对齐流程并进行六次细化，然后执行增量，通过目标标定板观测输出相机坐标系及基座坐标系下的位置和旋转误差，同时比较关节力矩。

```bash
bash examples/extra/scripts/mono/collect_pose_pair.sh
bash examples/extra/scripts/mono/verify_pose_delta.sh
bash examples/extra/scripts/rgbd/collect_pose_pair.sh
bash examples/extra/scripts/rgbd/verify_pose_delta.sh
```

#### view_board_pose_error.py（单目 / RGB-D）

用途：按 `v` 定位标定板，查看当前观测相对 `--ref_state_path` 指定状态以及上一次成功检查的误差，按 `q` 退出。脚本读取机械臂位姿，不执行运动或保存模板。位置误差单位为 mm，旋转误差单位为 deg。

```bash
bash examples/extra/scripts/mono/view_board_pose_error.sh
bash examples/extra/scripts/rgbd/view_board_pose_error.sh
```

RGB-D 脚本通过 `rgbd_board_locator.py` 中的 `RGBDLocator` 融合 AprilTag 角点与深度平面；相机参数需包含 `depth_scale`，深度图需与去畸变后的彩色图共享像素坐标及内参。`collect_pose_pair.py` 和 `verify_pose_delta.py` 支持 `--ref_use_depth true|false` 与 `--tgt_use_depth true|false`，对应 RGB-D 启动脚本中的 `ref_use_depth`、`tgt_use_depth` 配置；关闭时该定位器仅使用 RGB。`verify_pose_delta.py` 还要求通过 `--log_dir` 指定日志保存目录，启动脚本默认使用模板目录。日志名称由 `ref_use_depth` 和 `ref_calib_board_info` 的行列数决定：6×6 参考板启用深度时为 `rgbd-6x6.log`，关闭深度时为 `rgb-6x6.log`；目录自动创建，日志追加写入。定位模块没有独立启动脚本。

#### create_collect_actions.py

用途：自动生成用于 `auto_collect.py` 的机械臂动作模板。脚本在以 `target_point` 为球心、指定半径的半球面上采样相机位姿，通过手眼标定矩阵 $T_{end}^{cam}$ 转换为机械臂末端位姿，再利用逆运动学过滤不可达位姿。可选使用 Open3D 可视化所有可达位姿和相机视线。

> **典型工作流**：`create_collect_actions.py`（自动生成采集模板）→ `auto_collect.py`（自动采集数据）→ 数据处理或标定

主要参数：

- `--arm_index`：机械臂索引，用于区分多机械臂系统（默认 0）。
- `--ip`：机械臂 IP 地址（默认 `10.42.0.101`）。
- `--calib_handeye_path`：手眼标定文件路径（必须包含 $T_{end}^{cam}$，eye-in-hand）。
- `--tmpl_dir`：保存 action 模板 JSON 的目录。
- `--target_point`：基座坐标系下相机需要指向的点 `[x, y, z]`，默认 `[0.3, 0, 0]`。
- `--radius`：相机光心到 `target_point` 的球面半径（单位：米），可设置多个值。
- `--max_angle_deg`：相机光心方向与 `view_axis` 的最大夹角（单位：度）。
- `--num_polar` / `--num_azimuth`：极角和方位角方向的采样数量。
- `--view_axis`：相机光心所在半球的参考轴，默认基座 `+Z`。
- `--project_axis`：选择相机 O-X 或 O-Y 轴的 XOY 平面投影方向（`x` 或 `y`）。
- `--min_otc_angle_deg`：基座 XOY 平面中角 O-T-C 的最小允许值。
- `--gripper_dist`：写入 action 模板的夹爪距离（单位：米）。
- `--arm_ip` / `--speed_level`：机械臂 IP 地址和速度等级。
- `--overwrite`：允许覆盖已有的同名 JSON 文件。
- `--visualize` / `--vis_frame_size`：启用 Open3D 可视化并设置坐标系尺寸。

输出内容：

- `tmpl_dir/0.json`、`tmpl_dir/1.json` ...
- 每个模板包含 `T_base_end`、`joints`、`gripper_dist`、`T_base_cam`、`src_candidate_idx`。

运行方式：

```bash
bash examples/extra/scripts/create_collect_actions.sh
```
