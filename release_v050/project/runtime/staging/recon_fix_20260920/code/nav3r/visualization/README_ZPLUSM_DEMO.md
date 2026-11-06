# Nav3R zplusm 三维重建 Demo

这个 Demo 面向第一次接触三维重建的使用者。界面形式对齐 STream3R Demo：上传视频或多张图片，填写可选的导航指令，点击一次按钮，在网页中查看三维点云，并下载重建结果与 Nav-R1 场景输入包。

## 它实际运行了什么

1. 从视频中抽帧，或读取上传的多张图片。
2. Nav3R 首次推理，估计每一帧的相机位置。
3. MVSplat 从图像对生成一批较可靠的稀疏三维点。
4. 稀疏点被投影回每一帧，形成三个提示通道：
   - 稀疏深度；
   - 有效位置掩码；
   - 连续置信度。
5. zplusm 权重使用局部置信度融合模块进行第二次推理，补全并细化场景。
6. 根据输出置信度过滤噪点，生成可交互查看的彩色点云。

Demo 固定使用交付版本 `20260723/model/model.safetensors`，即 Phase3am、seed 42、step 400 的 zplusm 权重。它不是把旧权重路径简单换成新文件：模型结构固定为 6 通道，并真正传入连续置信度。

## 启动

在仓库根目录运行：

```bash
python demo_nav3r.py
```

在当前 Windows 电脑上，启动器会自动执行以下操作：

1. 不在本机安装 Gradio、CUDA 或模型依赖；
2. 在远程 L40S 上启动 Nav3R 服务；
3. 建立加密的 SSH 隧道；
4. 自动打开本机的 `http://127.0.0.1:7860`。

请在使用网页时保持 PowerShell 窗口开启；按 `Ctrl+C` 只会关闭本机隧道。可以先做一次不打开浏览器的连通性检查：

```bash
python demo_nav3r.py --check --no-browser
```

在已经装好全部依赖和 CUDA 的 Linux 远程机上，也可以直接运行：

```bash
bash scripts/run_nav3r_zplusm_demo.sh
```

启动器默认让服务只监听远程机的 `127.0.0.1`。如需手动建立 SSH 端口转发：

```bash
ssh -L 7860:127.0.0.1:7860 <user>@<server> -p <ssh-port>
```

随后在本机浏览器打开 `http://127.0.0.1:7860`。如需修改本机浏览器访问端口：

```bash
python demo_nav3r.py --port 7871
```

只有在已经配置防火墙或其他访问保护时，才建议使用 `--server-name 0.0.0.0`。

## 怎样拍摄输入

- 围绕同一片场景缓慢移动，不要原地快速甩动镜头。
- 相邻画面要保留足够多的相同物体。
- 尽量避免严重运动模糊、镜面反射、纯白墙和快速移动的人。
- 默认从输入中均匀选择最多 8 帧，和当前交付配置的 `max_views=8` 一致。
- 第一次测试可直接点击“载入仓库示例”。

## 输出文件

- `nav3r_reconstruction.glb`：适合直接在网页或三维软件中查看，包含彩色点云；启用“显示相机位置”时也包含相机。
- `nav3r_reconstruction.ply`：通用彩色点云文件，适合用 CloudCompare、MeshLab 或 Open3D 分析。
- `stage1_sparse.ply`：MVSplat 生成的稀疏先验，主要用于判断第一阶段是否提供了可靠提示。
- `summary_nav3r.json`：保存本次运行的选帧、提示覆盖率、点数和配置，位于 `nav3r/visualization/runs/` 对应运行目录。
- `navr1_scene_input.npz`：给导航模块准备的真实 RGB、点云、置信度、相机位姿和内参。
- `navr1_scene_manifest.json`：记录坐标系、张量形状、指令、权重版本和来源。
- `navr1_navigation_plan.json`：把已经观察过的相机轨迹转换成 `MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP` 四动作格式。

## 目前“重建 + 导航”拼到了哪一步

现在已经接通的是数据与动作契约：

```text
图片/视频 → zplusm 重建 → 真实场景包 → Nav-R1 四动作格式
```

`navr1_navigation_plan.json` 是沿已观察相机轨迹生成的几何动作预览，文件中固定写有：

```json
"is_navr1_policy_output": false
```

它用于验证坐标、轨迹和动作接口，不是语义导航模型根据“去找红色椅子”之类指令作出的决策。

官方 Hugging Face 权重已经只下载并解压到远程机。检查发现它含约 1.79 亿参数，但参数结构与 GitHub 当前公开的 `NavR1Policy` 完全不同，不能直接加载。正式语义导航仍需要作者提供与 checkpoint 对应的模型定义、配置和特征预处理代码；不能用 `strict=False` 跳过主体参数来伪装成已经接入。

## 和正式指标测试的区别

正式 Raw Acc / Raw Completeness 测试使用数据集提供的真实相机内外参，策略名为 `input_both`。普通用户上传的视频没有这些标注，所以 Demo 先用模型估计相机，再运行 MVSplat 和 zplusm。

因此：

- Demo 适合展示完整工作流、查看实际场景重建和定位问题；
- Demo 的肉眼效果不能直接解释为正式 Raw Acc / Raw Completeness；
- 若要报告定量成绩，仍应运行仓库中固化的官方评测流程。

## 常见问题

### 第一次点击为什么很慢

zplusm 权重约 4.7 GB，同时还要加载 MVSplat。第一次运行包含磁盘读取、GPU 权重搬运和 CUDA 初始化，后续运行会复用内存中的模型。

### 显存不足怎么办

先把“最多使用帧数”降到 4 或 6，把“MVSplat 最多图像对”降到 2；保留 `causal` 模式。不要先降低图像分辨率，因为交付权重按当前分辨率和流程验证过。

### 点云有很多漂浮噪点怎么办

先检查输入帧是否模糊、是否有足够视角重叠。然后可以提高“输出置信度过滤百分位”，例如从 50 提到 70。这个参数只影响展示和导出时保留哪些点，不会重新训练模型。
