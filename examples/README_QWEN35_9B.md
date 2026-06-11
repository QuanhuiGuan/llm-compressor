# Qwen3.5-9B FP4 量化快速指南

## 🎯 推荐方案

针对 **Qwen3.5-9B** 的 **FP4 量化**，推荐使用 **NVFP4A16** 方案：

- ✅ **最高精度保持** (权重 FP4 + 激活 FP16)
- ✅ **无需校准数据** (data-free PTQ，快速量化)
- ✅ **vLLM 完全支持**
- ✅ **内存节省 50%** (~18GB → ~9GB)

---

## 🚀 快速开始

### 步骤 1: 准备环境

```bash
# 激活虚拟环境
conda activate compress

# 切换到工作目录
cd /data1/guanquanhui/project/llm-compressor/examples

# 检查依赖（如缺失则安装）
pip install transformers>=5.5 -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install compressed-tensors -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install datasets -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### 步骤 2: 运行量化

我为你准备了两个脚本：

#### 选项 A: 单一方案量化（推荐）

```bash
# 使用 3 号显卡运行 NVFP4A16 量化
CUDA_VISIBLE_DEVICES=3 python qwen3.5_9b_nvfp4a16_quantization.py
```

**预计时间**: 10-20 分钟  
**输出**: `./Qwen3.5-9B-NVFP4A16/`

#### 选项 B: 多方案对比（深入了解）

```bash
# 对比 NVFP4A16, MXFP4A16, NVFP4 三种方案
CUDA_VISIBLE_DEVICES=3 python qwen3.5_9b_comparison.py
```

**预计时间**: 1-2 小时  
**输出**: 三个模型目录 + 性能对比报告

---

## 📋 量化输出

量化完成后，你会得到：

```
Qwen3.5-9B-NVFP4A16/
├── config.json                    # 模型配置
├── quantization_config.json       # 量化配置
├── model-00001-of-0000X.safetensors  # 量化后的权重
├── tokenizer.json                 # 分词器
└── ...
```

模型大小对比：
- **原始模型**: ~18GB (FP16)
- **量化后**: ~9GB (NVFP4A16)
- **节省**: 50%

---

## 🧪 验证量化模型

### 方法 1: 使用脚本自带测试

脚本会自动运行测试，输出示例：

```
测试 1: 中文对话
输入: 你好，请用一句话介绍你自己
输出: 我是来自阿里云的大规模语言模型，我叫通义千问。

测试 2: 简单数学
输入: 计算 17 * 24 = ?
输出: 17 * 24 = 408
```

### 方法 2: 使用 vLLM 推理

```bash
# 安装 vLLM
pip install vllm -i https://pypi.tuna.tsinghua.edu.cn/simple/

# Python 代码测试
python << EOF
from vllm import LLM

# 加载量化模型
model = LLM(
    "./Qwen3.5-9B-NVFP4A16",
    gpu_memory_utilization=0.9,
    tensor_parallel_size=1
)

# 生成测试
prompts = ["你好，介绍一下自己", "计算 25 * 16 = ?"]
outputs = model.generate(prompts, max_tokens=100)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Output: {output.outputs[0].text}\n")
EOF
```

### 方法 3: 精度评估（可选）

使用 `lm-eval` 评估量化精度：

```bash
# 安装 lm-eval
pip install lm-eval==0.4.3 -i https://pypi.tuna.tsinghua.edu.cn/simple/

# 评估 GSM-8K (数学推理)
lm_eval --model vllm \
  --model_args pretrained="./Qwen3.5-9B-NVFP4A16",add_bos_token=true \
  --tasks gsm8k \
  --num_fewshot 5 \
  --limit 250 \
  --batch_size auto

# 评估 MMLU (通用知识)
lm_eval --model vllm \
  --model_args pretrained="./Qwen3.5-9B-NVFP4A16",add_bos_token=true \
  --tasks mmlu \
  --num_fewshot 5 \
  --limit 100 \
  --batch_size auto
```

---

## 🔧 自定义配置

如果需要调整量化参数，编辑脚本中的配置部分：

```python
# qwen3.5_9b_nvfp4a16_quantization.py

# 修改模型 ID（如使用本地路径）
MODEL_ID = "/path/to/local/Qwen3.5-9B"

# 修改设备
DEVICE = "cuda:0"  # 改为其他 GPU

# 修改量化方案
recipe = QuantizationModifier(
    targets="Linear",
    scheme="MXFP4A16",  # 改为 MXFP4A16 或 NVFP4
    ignore=["lm_head"],
)
```

---

## 📊 方案对比表

| 方案 | 权重 | 激活 | 模型大小 | 精度 | 校准数据 | 量化时间 |
|------|------|------|---------|------|---------|---------|
| **NVFP4A16** ⭐ | FP4 | FP16 | ~9GB | ★★★★★ | 不需要 | ~15分钟 |
| MXFP4A16 | FP4 | FP16 | ~9GB | ★★★★ | 不需要 | ~15分钟 |
| NVFP4 W4A4 | FP4 | FP4 | ~5GB | ★★★ | 需要 | ~30分钟 |

---

## ❓ 常见问题

### Q1: 量化失败，提示 OOM (Out of Memory)

**A**: 量化过程需要临时内存，峰值约为原模型的 1.3-1.5 倍。

**解决方案**:
```bash
# 方法 1: 使用更大显存的 GPU
CUDA_VISIBLE_DEVICES=0 python qwen3.5_9b_nvfp4a16_quantization.py

# 方法 2: 使用 CPU offloading（在脚本中添加）
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",  # 改为 auto，自动 CPU/GPU 混合
    trust_remote_code=True
)
```

### Q2: 量化后精度下降明显怎么办？

**A**: 尝试以下方案：

1. **使用 W4A4 + GPTQ**（精度更高，但需要更多时间）
   ```bash
   # 参考文件: quantization_w4a4_fp4/llama3_gptq_example.py
   # 修改为 Qwen3.5-9B
   ```

2. **使用 AWQ 算法**（INT4 但精度好）
   ```bash
   # 参考文件: awq/qwen3_moe_example.py
   # 修改为 Qwen3.5-9B
   ```

3. **增加校准样本**（仅对 W4A4 方案有效）

### Q3: 不同 FP4 格式的区别？

| 格式 | group_size | 硬件要求 | 兼容性 |
|------|-----------|---------|--------|
| NVFP4 | 16 | Blackwell 最佳 | vLLM ✅ |
| MXFP4 | 32 | 通用 GPU | vLLM ✅ |

- **NVFP4**: NVIDIA 专有格式，group_size 更小 (16)，理论精度更高
- **MXFP4**: 开放标准，group_size 为 32，通用性更好

### Q4: 如何在旧 GPU 上使用 NVFP4A16？

**A**: vLLM 会自动检测硬件能力：

- **Blackwell GPU (SM100)**: 权重 FP4 + 激活 FP4 计算
- **其他 GPU**: 权重 FP4 + 激活 FP16 计算（仍有性能提升）

两种情况下模型文件相同，只是推理行为不同。

### Q5: 如何选择适合我的方案？

```
精度最重要 → NVFP4A16 (本指南推荐)
         ↓
   硬件兼容性 → MXFP4A16
         ↓
   内存极限 → NVFP4 W4A4
```

---

## 📚 相关文档

- **完整分析报告**: `llm-compressor量化方案分析报告.md`
- **项目文档**: [LLM Compressor Docs](https://docs.vllm.ai/projects/llm-compressor/)
- **vLLM 文档**: [vLLM Quantization](https://docs.vllm.ai/en/latest/quantization/)

---

## 📧 问题反馈

如有问题，请：
1. 检查脚本输出的错误信息
2. 查看 `llm-compressor量化方案分析报告.md` 的常见问题章节
3. 在项目 GitHub 提 issue: https://github.com/vllm-project/llm-compressor

---

**祝量化顺利！🎉**
