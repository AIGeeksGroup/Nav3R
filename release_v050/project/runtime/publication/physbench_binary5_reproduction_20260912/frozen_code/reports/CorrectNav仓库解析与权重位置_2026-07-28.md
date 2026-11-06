# CorrectNav 仓库解析与权重位置说明

日期：2026-07-28  
仓库：<https://github.com/owlet914/CorrectNav>  
源码提交：`f719e7fd77dd115572b9829ff4d43956b9c75467`

## 1. 直接结论

CorrectNav 的模型权重不在 GitHub 仓库中，也没有通过 Git LFS 随仓库保存。
README 给出的官方权重下载位置是北京大学网盘：

<https://disk.pku.edu.cn/link/AAFD453AC93DEE4A5F8C84C14CC73D0AC1>

分享页标题为 `correctnav-ckpt`，允许匿名访问，页面没有要求分享密码。本次只克隆了
源码，没有进入网盘下载流程，因此没有在本机生成权重文件。

评测脚本没有规定一个固定的权重文件夹，而是在
`eval_vln_r2r_6.py` 中留下占位符：

```python
pretrained = "YOUR MODEL PATH"
model_name = "correctnav"
tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained,
    None,
    model_name,
    torch_dtype="bfloat16",
    device_map="auto",
)
```

因此，下载权重后应把 `pretrained` 改成权重目录，例如远程机上的：

```text
/root/userdata/Nav3R/CorrectNav/weights/<官方权重目录>
```

这只是建议的远程存放位置，不是仓库写死的路径。

## 2. 代码期望什么形式的权重

因为调用时 `model_base=None`、`model_name="correctnav"`，
`CorrectNav/model/builder.py` 会进入完整 CorrectNav 模型加载分支：

```python
AutoTokenizer.from_pretrained(model_path)
LlavaQwenForCausalLM.from_pretrained(model_path)
```

这说明代码期望 `pretrained` 指向一个 Hugging Face/LLaVA 风格的完整模型目录，
通常需要模型配置、tokenizer 和模型分片，而不是只提供一个孤立的
`pytorch_model.bin`。

目前只能确认官方分享名称是 `correctnav-ckpt`。具体模型分片文件名必须等后续在
远程机查看分享目录或下载后确认，不能在未下载权重时凭空认定。

训练脚本使用另一种路径变量：

```bash
PREV_STAGE_CHECKPOINT="/path/to/model_checkpoint"
```

它表示继续训练的起始模型目录。训练输出默认写入：

```text
./work_dirs/${MID_RUN_NAME}/
```

Trainer 会在其中生成 `checkpoint-<step>` 一类目录。

## 3. CorrectNav 做什么

CorrectNav 是一个端到端的视觉—语言—动作导航模型，输入是：

- 单目 RGB 观察历史；
- 自然语言导航指令。

输出是未来几步的文本动作：

- `Move forward`；
- `Turn left`；
- `Turn right`；
- `Stop`。

评测代码中的动作含义是：

- 前进：0.25 米；
- 左/右转：30 度；
- 模型一次生成一个动作序列，代码执行其中前 4 个动作，再重新观察和推理。

论文描述的模型主体是：

```text
RGB 视频
→ SigLIP 视觉编码器
→ 两层 MLP 投影器
→ Qwen2 大语言模型
→ 文本形式的导航动作序列
```

初始化模型是 LLaVA-Video 7B。

## 4. Self-correction Flywheel

CorrectNav 的核心贡献不是增加一个额外纠错模块，而是改变训练数据循环：

1. 先在 R2R-CE/RxR-CE 训练集上运行当前模型；
2. 收集模型走错的轨迹；
3. 比较错误轨迹与真实轨迹，定位开始偏离的位置；
4. 从偏离点构造“如何回到正确路线”的动作数据；
5. 使用关键帧生成地标描述和视觉问答，补充感知纠错数据；
6. 把这些纠错数据用于继续训练；
7. 再次运行模型，发现新的错误，进入下一轮循环。

通俗地说，它让模型反复做“错题本”：不是丢弃走错的轨迹，而是专门学习自己
为什么走错、从哪里开始错、之后怎样回到正确路线。

## 5. 主要代码结构

- `CorrectNav/model/`：LLaVA/Qwen 模型、视觉编码器和权重加载；
- `CorrectNav/train/`：混合数据监督微调与 DeepSpeed 训练；
- `data/`：轨迹采集、纠错数据生成、视频转换；
- `eval_vln_r2r_6.py`：Habitat R2R-CE 闭环评测；
- `scripts/eval.sh`：默认并行启动 8 个评测进程；
- `scripts/train_mixed.sh`：8 GPU 混合数据训练入口；
- `config_utils.py`：R2R/RxR Habitat 配置和指标；
- `site_assets/`：论文展示图片和视频，不是模型权重。

## 6. 与 Nav3R zplusm 应如何衔接

CorrectNav 与此前 Nav-R1 方案的输入方式不同：

- CorrectNav 直接读取 RGB 视频历史；
- 它的公开推理接口不读取点云、深度、相机内参或位姿；
- zplusm 输出的点云不能直接塞进 CorrectNav 的 `from_pretrained` 或
  `model.generate` 接口。

比较合理的联合方式是：

```text
原始 RGB 历史 ──────────────→ CorrectNav 语义导航与动作预测
        │
        └→ zplusm 三维重建 → 障碍/空间/安全检查 → 修正或约束动作执行
```

也就是说，CorrectNav 负责“根据指令想往哪里走”，zplusm 负责“检查三维空间里
能不能安全这样走”。这比强行把点云转换成语言模型输入更符合两个仓库的原始接口。

## 7. 当前代码需要注意的问题

- `eval_vln_r2r_6.py` 中权重路径仍是 `YOUR MODEL PATH`；
- 日志和 JSON 输出含硬编码目录 `/LLaVA-NeXT/vln_eval`；
- README 训练配置写最多 12 帧，论文实现说明写推理使用 16 帧，需要统一口径；
- 推理提示要求预测 6 步，但代码只执行输出中的前 4 个动作；
- 如果模型输出不足 4 个逗号分隔项，或某项没有匹配到动作，当前代码的异常处理
  不够稳健；
- 正式运行还需要 Habitat-Lab、Habitat-Sim、MP3D 和 VLN-CE 数据，不能只靠权重。

## 8. 本机下载检查

- GitHub 仓库没有 `.gitattributes`，没有 Git LFS 权重指针；
- 没有发现 `.pth`、`.pt`、`.bin`、`.ckpt` 或 `.safetensors` 模型文件；
- 本机仓库约 174 MB，主要空间来自 `site_assets/` 中的演示 MP4/GIF；
- 当前源码工作树保持干净。
