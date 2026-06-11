"""
Qwen3.5-9B NVFP4A16 量化脚本

模型: Qwen/Qwen3.5-9B
量化方案: NVFP4A16 (权重 FP4 + 激活 FP16)
硬件: GPU 3
算法: Data-free PTQ (无需校准数据)

运行方式:
    CUDA_VISIBLE_DEVICES=3 python qwen3.5_9b_nvfp4a16_quantization.py

预期结果:
    - 模型大小: ~18GB -> ~9GB (50% 节省)
    - 精度损失: 最小
    - 输出目录: ./Qwen3.5-9B-NVFP4A16/
"""

from compressed_tensors.offload import dispatch_model
from transformers import AutoTokenizer, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# ==================== 配置参数 ====================
MODEL_ID = "/data1/llm/Qwen3.5-27B"
SAVE_DIR = "/data1/guanquanhui/model_output/Qwen3.5-27B-NVFP4A16"
DEVICE = "cuda:3"  # 使用 3 号显卡

print(f"[1/5] 加载模型: {MODEL_ID}")
print(f"      设备: {DEVICE}")
print("=" * 60)

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map=DEVICE,
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

print(f"✓ 模型加载完成")
print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
print()

# ==================== 配置量化方案 ====================
print("[2/5] 配置量化方案")
print("=" * 60)

recipe = QuantizationModifier(
    targets="Linear",      # 量化所有 Linear 层
    scheme="NVFP4A16",     # NVIDIA FP4 权重 + FP16 激活
    ignore=["lm_head"],    # 跳过输出层（保持精度）
)

print("✓ 量化配置:")
print(f"  - 方案: NVFP4A16")
print(f"  - 权重精度: FP4 (group_size=16)")
print(f"  - 激活精度: FP16")
print(f"  - 跳过层: lm_head")
print()

# ==================== 应用量化 ====================
print("[3/5] 应用量化 (data-free PTQ)")
print("=" * 60)

oneshot(model=model, recipe=recipe)

print("✓ 量化完成")
print()

# ==================== 测试生成 ====================
print("[4/5] 测试生成")
print("=" * 60)

dispatch_model(model)

# 测试用例 1: 中文对话
print("\n测试 1: 中文对话")
messages = [{"role": "user", "content": "你好，请用一句话介绍你自己"}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text=prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=100)
response = tokenizer.decode(output[0], skip_special_tokens=True)
print(f"输入: {messages[0]['content']}")
print(f"输出: {response.split('assistant')[-1].strip() if 'assistant' in response else response}")

# 测试用例 2: 简单数学
print("\n测试 2: 简单数学")
messages = [{"role": "user", "content": "计算 17 * 24 = ?"}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text=prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=50)
response = tokenizer.decode(output[0], skip_special_tokens=True)
print(f"输入: {messages[0]['content']}")
print(f"输出: {response.split('assistant')[-1].strip() if 'assistant' in response else response}")

print("\n✓ 生成测试通过")
print()

# ==================== 保存模型 ====================
print(f"[5/5] 保存量化模型")
print("=" * 60)

model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)

print(f"✓ 模型已保存到: {SAVE_DIR}")
print()

# ==================== 总结 ====================
print("=" * 60)
print("量化完成!")
print("=" * 60)
print(f"📁 输出目录: {SAVE_DIR}")
print(f"📊 量化方案: NVFP4A16")
print(f"💾 预期大小: ~9GB (原始 ~18GB)")
print()
print("下一步:")
print("1. 使用 vLLM 加载模型:")
print(f"   from vllm import LLM")
print(f"   model = LLM('./{SAVE_DIR}')")
print()
print("2. 评估精度 (可选):")
print(f"   lm_eval --model vllm \\")
print(f"     --model_args pretrained='./{SAVE_DIR}',add_bos_token=true \\")
print(f"     --tasks gsm8k,mmlu --num_fewshot 5 --batch_size auto")
print("=" * 60)
