# LLM-Compressor 量化方案分析报告

**项目路径**: `/data1/guanquanhui/project/llm-compressor`  
**目标模型**: Qwen3.5-9B  
**目标精度**: FP4  
**生成时间**: 2026-06-11

---

## 📊 目录结构概览

项目提供了多种量化方案，主要分类如下：

```
examples/
├── quantization_w4a16/          # 4-bit 权重 + 16-bit 激活 (INT4)
├── quantization_w4a16_fp4/      # 4-bit 权重 + 16-bit 激活 (FP4)
│   ├── nvfp4/                   # NVIDIA FP4 格式
│   └── mxfp4/                   # MX (Microscaling) FP4 格式
├── quantization_w4a4_fp4/       # 4-bit 权重 + 4-bit 激活 (FP4)
├── quantization_w4a4_mxfp4/     # 4-bit 权重 + 4-bit 激活 (MXFP4)
├── awq/                         # AWQ 算法 (Activation-aware Weight Quantization)
├── autoround/                   # AutoRound 算法
└── ...
```

---

## 🎯 FP4 量化方案对比

### 1. **W4A16 FP4 (权重4位+激活16位) - ⭐推荐用于高精度需求**

#### 方案 1.1: NVFP4A16 (NVIDIA FP4)
- **文件**: `quantization_w4a16_fp4/nvfp4/qwen3.5_example.py`
- **适用硬件**: NVIDIA Blackwell GPU (SM100+)
- **量化方式**: PTQ (Post-Training Quantization)
- **配置**:
  ```python
  scheme="NVFP4A16"
  group_size=16  # 每16个权重共享一个scale
  ```
- **优点**:
  - 最高精度保持
  - 推理速度快（在 Blackwell GPU 上）
  - 无需校准数据（data-free PTQ）
- **缺点**:
  - 仅在 Blackwell GPU 上支持激活量化
  - 在旧GPU上退化为权重量化
- **内存节省**: ~50% (权重从 FP16 到 FP4)

#### 方案 1.2: MXFP4A16 (Microscaling FP4)
- **文件**: `quantization_w4a16_fp4/mxfp4/qwen3.5_example.py`
- **适用硬件**: 通用 GPU
- **量化方式**: PTQ
- **配置**:
  ```python
  scheme="MXFP4A16"
  group_size=32  # 每32个权重共享一个scale
  ```
- **优点**:
  - 通用性好，不依赖特定硬件
  - 精度高
  - vLLM 已支持 (v0.14.0+)
- **缺点**:
  - group_size 较大 (32 vs 16)，精度略低于 NVFP4
- **内存节省**: ~50%

---

### 2. **W4A4 FP4 (权重4位+激活4位) - 极致内存优化**

#### 方案 2.1: NVFP4 W4A4 (无算法优化)
- **文件**: `quantization_w4a4_fp4/llama3_example.py`
- **算法**: 简单 PTQ
- **配置**:
  ```python
  scheme="NVFP4"
  NUM_CALIBRATION_SAMPLES=20  # 仅需少量样本
  ```
- **优点**:
  - 最大内存节省
  - 速度最快（理论上）
  - 校准样本少
- **缺点**:
  - 精度损失最大
  - 需要 Blackwell GPU 才能用激活量化

#### 方案 2.2: NVFP4 W4A4 + GPTQ (算法优化)
- **文件**: `quantization_w4a4_fp4/llama3_gptq_example.py`
- **算法**: GPTQ (需要校准数据)
- **配置**:
  ```python
  GPTQModifier(...)
  NUM_CALIBRATION_SAMPLES=512  # 需要更多样本
  group_size=16
  ```
- **优点**:
  - 相比简单PTQ精度更高
  - 内存节省最大
- **缺点**:
  - 量化时间更长
  - 需要更多校准数据

#### 方案 2.3: NVFP4 W4A4 + Qwen3.5 优化
- **文件**: `quantization_w4a4_fp4/qwen3_5_example.py`
- **特点**: 针对 Qwen3.5 MoE 架构优化
- **配置**:
  ```python
  ignore=[
      "re:.*lm_head",
      "re:visual.*",
      "re:.*mlp.gate$",           # 跳过 MoE gate
      "re:.*shared_expert_gate$",
      "re:.*linear_attn.*",       # 跳过 linear attention
  ]
  moe_calibrate_all_experts=True  # 校准所有专家
  ```

---

### 3. **AWQ 算法 (W4A16 INT4)**
- **文件**: `awq/qwen3_moe_example.py`
- **算法**: Activation-aware Weight Quantization
- **配置**:
  ```python
  AWQModifier(
      ignore=["lm_head", "re:.*mlp.gate$"],
      scheme="W4A16",  # INT4 而非 FP4
      targets=["Linear"],
  )
  ```
- **优点**:
  - 精度通常优于 GPTQ
  - 适合 instruction-tuned 模型
- **缺点**:
  - 不是 FP4，是 INT4

---

## 🏆 针对 Qwen3.5-9B 的推荐方案

### **最佳方案（精度优先）**: NVFP4A16

**推荐理由**:
1. ✅ **精度最高**: W4A16 保留 FP16 激活精度
2. ✅ **无需大量校准**: data-free PTQ，运行快
3. ✅ **vLLM 兼容**: 完全支持
4. ✅ **适合 3 号显卡**: 在非 Blackwell GPU 上自动退化为权重量化，仍保持高精度

**完整示例文件**: 
```bash
/data1/guanquanhui/project/llm-compressor/examples/quantization_w4a16_fp4/nvfp4/qwen3.5_example.py
```

**配置修改**（适配 Qwen3.5-9B）:

```python
from compressed_tensors.offload import dispatch_model
from transformers import AutoTokenizer, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# 修改模型 ID
MODEL_ID = "Qwen/Qwen3.5-9B"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, 
    dtype="auto", 
    device_map="cuda:3",  # 指定 3 号显卡
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# 配置量化
recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4A16",
    ignore=["lm_head"],  # Qwen3.5-9B 是非 MoE，无需额外 ignore
)

# 应用量化（data-free PTQ）
oneshot(model=model, recipe=recipe)

# 测试生成
print("\n========== SAMPLE GENERATION ==============")
dispatch_model(model)
messages = [{"role": "user", "content": "你好，请介绍一下你自己"}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text=prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(output[0], skip_special_tokens=True))
print("==========================================\n")

# 保存
SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-NVFP4A16"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

---

### **替代方案 1（通用GPU）**: MXFP4A16

如果需要更好的硬件兼容性：

**文件**: `quantization_w4a16_fp4/mxfp4/qwen3.5_example.py`

**区别**:
```python
scheme="MXFP4A16"  # 替代 NVFP4A16
# group_size 自动为 32
```

---

### **替代方案 2（极致压缩）**: NVFP4 W4A4

如果内存极度受限，需要最大压缩：

**文件**: `quantization_w4a4_fp4/qwen3_6_example.py` (可参考)

**配置**:
```python
scheme="NVFP4"  # W4A4
NUM_CALIBRATION_SAMPLES=20
MAX_SEQUENCE_LENGTH=2048

# 需要提供校准数据集
ds = load_dataset("HuggingFaceH4/ultrachat_200k", 
                  split=f"train_sft[:{NUM_CALIBRATION_SAMPLES}]")
```

**权衡**:
- ✅ 内存节省 ~75%
- ❌ 精度损失明显
- ❌ 在旧 GPU 上无法使用激活量化

---

## 📋 量化方案对比表

| 方案 | 权重精度 | 激活精度 | 内存节省 | 精度保持 | 校准需求 | vLLM 支持 | 推荐度 |
|------|---------|---------|---------|---------|---------|----------|--------|
| **NVFP4A16** | FP4 | FP16 | ~50% | ⭐⭐⭐⭐⭐ | 无 | ✅ | ⭐⭐⭐⭐⭐ |
| MXFP4A16 | FP4 | FP16 | ~50% | ⭐⭐⭐⭐ | 无 | ✅ | ⭐⭐⭐⭐ |
| NVFP4 W4A4 | FP4 | FP4 | ~75% | ⭐⭐⭐ | 少量 | ✅* | ⭐⭐⭐ |
| NVFP4+GPTQ | FP4 | FP4 | ~75% | ⭐⭐⭐⭐ | 中等 | ✅* | ⭐⭐⭐ |
| W4A16 INT4 | INT4 | FP16 | ~50% | ⭐⭐⭐⭐ | 多 | ✅ | ⭐⭐⭐ |

*: W4A4 激活量化仅在 Blackwell GPU (SM100) 上支持

---

## 🚀 快速开始指南

### 步骤 1: 激活环境
```bash
conda activate compress
cd /data1/guanquanhui/project/llm-compressor/examples
```

### 步骤 2: 创建量化脚本
```bash
cp quantization_w4a16_fp4/nvfp4/qwen3.5_example.py qwen3.5_9b_nvfp4a16.py
```

### 步骤 3: 修改脚本
```bash
# 编辑 qwen3.5_9b_nvfp4a16.py
# 1. 修改 MODEL_ID = "Qwen/Qwen3.5-9B"
# 2. 添加 device_map="cuda:3"
```

### 步骤 4: 检查依赖
```bash
pip install transformers>=5.5 -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install compressed-tensors -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install datasets -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

### 步骤 5: 运行量化
```bash
CUDA_VISIBLE_DEVICES=3 python qwen3.5_9b_nvfp4a16.py
```

### 步骤 6: 验证模型
```bash
# 使用 vLLM 加载量化后的模型
pip install vllm -i https://pypi.tuna.tsinghua.edu.cn/simple/

python -c "
from vllm import LLM
model = LLM('./Qwen3.5-9B-NVFP4A16', gpu_memory_utilization=0.9)
output = model.generate('你好', max_tokens=50)
print(output[0].outputs[0].text)
"
```

---

## 💡 关键配置说明

### 1. **ignore 列表**
不同模型架构需要跳过不同的层：

```python
# 标准 Transformer (Qwen3.5-9B)
ignore=["lm_head"]

# MoE 模型 (Qwen3.5-122B)
ignore=[
    "lm_head",
    "re:.*mlp.gate$",           # MoE routing gate
    "re:.*shared_expert_gate$",
]

# 多模态模型 (Qwen3-VL)
ignore=[
    "lm_head",
    "re:visual.*",              # 视觉编码器
    "re:.*linear_attn.*",       # Linear attention
]
```

### 2. **FP4 格式对比**

#### NVFP4 (NVIDIA FP4)
- **编码**: 1 符号位 + 3 指数位
- **group_size**: 16
- **scale_dtype**: FP8_E4M3
- **优势**: 硬件加速，group size 小

#### MXFP4 (Microscaling FP4)  
- **编码**: MX 标准
- **group_size**: 32
- **优势**: 通用标准，硬件兼容性好

### 3. **校准数据选择**

| 模型类型 | 推荐数据集 | 样本数 | 序列长度 |
|---------|-----------|-------|---------|
| 通用对话 | ultrachat_200k | 20-256 | 2048 |
| 代码模型 | code_instructions | 256 | 2048 |
| 思维链模型 | Magpie-Reasoning | 256 | 4096 |
| 数学模型 | MetaMathQA | 256 | 2048 |

---

## ⚠️ 常见问题

### Q1: Qwen3.5-9B 是 MoE 模型吗？
**A**: 否。Qwen3.5-9B 是标准 Transformer，不需要 MoE 特殊处理。Qwen3.5-122B 才是 MoE。

### Q2: 我的 GPU 不是 Blackwell，能用 NVFP4 吗？
**A**: 可以。vLLM 会自动检测，在旧 GPU 上只使用权重量化（NVFP4A16 变为权重 FP4 + 激活 FP16 计算）。

### Q3: FP4 和 INT4 哪个精度更好？
**A**: 通常 FP4 > INT4，因为浮点格式能更好地表示大动态范围。

### Q4: 量化需要多少显存？
**A**: 
- Qwen3.5-9B FP16: ~18GB
- 量化过程峰值: ~24GB
- 量化后模型: ~9GB (W4A16)

### Q5: 如何评估量化后精度？
```bash
# 使用 lm-eval 评估
pip install lm-eval==0.4.3 -i https://pypi.tuna.tsinghua.edu.cn/simple/

lm_eval --model vllm \
  --model_args pretrained="./Qwen3.5-9B-NVFP4A16",add_bos_token=true \
  --tasks gsm8k,mmlu \
  --num_fewshot 5 \
  --batch_size auto
```

---

## 📚 参考资源

### 官方文档
- [LLM Compressor 文档](https://docs.vllm.ai/projects/llm-compressor/)
- [vLLM 量化支持](https://docs.vllm.ai/en/latest/quantization/supported_hardware.html)

### 相关论文
- **AWQ**: [Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- **GPTQ**: [Accurate Post-training Quantization](https://arxiv.org/abs/2210.17323)
- **NVFP4**: NVIDIA Blackwell Architecture White Paper

### 预量化模型
RedHat AI 提供的 Qwen3.5 量化模型：
- [Qwen3.5-122B-NVFP4](https://huggingface.co/RedHatAI/Qwen3.5-122B-A10B-NVFP4)
- [Qwen3.5-122B-FP8](https://huggingface.co/RedHatAI/Qwen3.5-122B-A10B-FP8-dynamic)

---

## 🎓 总结

对于 **Qwen3.5-9B + FP4** 的需求：

1. **推荐**: `NVFP4A16` - 最佳精度保持，无需校准
2. **备选**: `MXFP4A16` - 更好的硬件兼容性
3. **极限**: `NVFP4 W4A4 + GPTQ` - 最大压缩，需接受精度损失

**立即可用的示例文件**:
```
/data1/guanquanhui/project/llm-compressor/examples/quantization_w4a16_fp4/nvfp4/qwen3.5_example.py
```

只需修改模型ID和device_map即可直接运行！
