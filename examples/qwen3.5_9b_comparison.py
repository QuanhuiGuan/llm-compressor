"""
Qwen3.5-9B 多种 FP4 量化方案对比脚本

本脚本依次运行三种 FP4 量化方案并对比结果:
1. NVFP4A16 - 推荐方案 (权重 FP4 + 激活 FP16)
2. MXFP4A16 - 通用方案 (权重 FP4 + 激活 FP16)
3. NVFP4 W4A4 - 极限压缩 (权重 FP4 + 激活 FP4)

运行方式:
    CUDA_VISIBLE_DEVICES=3 python qwen3.5_9b_comparison.py

注意: 此脚本会运行 3 次量化，预计耗时 1-2 小时
"""

import os
import time
import torch
from compressed_tensors.offload import dispatch_model
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# ==================== 配置 ====================
MODEL_ID = "Qwen/Qwen3.5-9B"
DEVICE = "cuda:3"

# 测试问题
TEST_PROMPTS = [
    "你好，请用一句话介绍你自己",
    "计算 17 * 24 = ?",
    "请写一个 Python 函数计算斐波那契数列"
]

results = {}

def test_generation(model, tokenizer, scheme_name):
    """测试模型生成质量"""
    print(f"\n测试 {scheme_name} 的生成质量:")
    print("-" * 60)

    outputs = []
    for prompt in TEST_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text=text, return_tensors="pt").to(model.device)

        start_time = time.time()
        output = model.generate(**inputs, max_new_tokens=100)
        gen_time = time.time() - start_time

        response = tokenizer.decode(output[0], skip_special_tokens=True)
        response = response.split('assistant')[-1].strip() if 'assistant' in response else response

        outputs.append({
            "prompt": prompt,
            "response": response,
            "time": gen_time
        })

        print(f"Q: {prompt}")
        print(f"A: {response[:100]}...")
        print(f"   生成时间: {gen_time:.2f}s\n")

    return outputs

def get_model_size(save_dir):
    """计算模型目录大小"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(save_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size / (1024**3)  # GB

# ==================== 方案 1: NVFP4A16 ====================
print("=" * 80)
print("方案 1: NVFP4A16 (推荐)")
print("=" * 80)

start_time = time.time()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype="auto", device_map=DEVICE, trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4A16",
    ignore=["lm_head"],
)

oneshot(model=model, recipe=recipe)

dispatch_model(model)
outputs_nvfp4a16 = test_generation(model, tokenizer, "NVFP4A16")

save_dir = "Qwen3.5-9B-NVFP4A16"
model.save_pretrained(save_dir, save_compressed=True)
tokenizer.save_pretrained(save_dir)

results["NVFP4A16"] = {
    "time": time.time() - start_time,
    "size": get_model_size(save_dir),
    "outputs": outputs_nvfp4a16
}

del model
torch.cuda.empty_cache()

# ==================== 方案 2: MXFP4A16 ====================
print("\n" + "=" * 80)
print("方案 2: MXFP4A16 (通用)")
print("=" * 80)

start_time = time.time()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype="auto", device_map=DEVICE, trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="MXFP4A16",
    ignore=["lm_head"],
)

oneshot(model=model, recipe=recipe)

dispatch_model(model)
outputs_mxfp4a16 = test_generation(model, tokenizer, "MXFP4A16")

save_dir = "Qwen3.5-9B-MXFP4A16"
model.save_pretrained(save_dir, save_compressed=True)
tokenizer.save_pretrained(save_dir)

results["MXFP4A16"] = {
    "time": time.time() - start_time,
    "size": get_model_size(save_dir),
    "outputs": outputs_mxfp4a16
}

del model
torch.cuda.empty_cache()

# ==================== 方案 3: NVFP4 W4A4 ====================
print("\n" + "=" * 80)
print("方案 3: NVFP4 W4A4 (极限压缩)")
print("=" * 80)

start_time = time.time()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype="auto", device_map=DEVICE, trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# W4A4 需要校准数据
print("加载校准数据集...")
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
NUM_CALIBRATION_SAMPLES = 20
MAX_SEQUENCE_LENGTH = 2048

ds = load_dataset(DATASET_ID, split=f"train_sft[:{NUM_CALIBRATION_SAMPLES}]")
ds = ds.shuffle(seed=42)

def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
        )
    }

ds = ds.map(preprocess)

def tokenize(sample):
    return tokenizer(
        sample["text"],
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        add_special_tokens=False,
    )

ds = ds.map(tokenize, remove_columns=ds.column_names)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4",  # W4A4
    ignore=["lm_head"]
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

dispatch_model(model)
outputs_nvfp4 = test_generation(model, tokenizer, "NVFP4 W4A4")

save_dir = "Qwen3.5-9B-NVFP4"
model.save_pretrained(save_dir, save_compressed=True)
tokenizer.save_pretrained(save_dir)

results["NVFP4"] = {
    "time": time.time() - start_time,
    "size": get_model_size(save_dir),
    "outputs": outputs_nvfp4
}

del model
torch.cuda.empty_cache()

# ==================== 对比总结 ====================
print("\n" + "=" * 80)
print("对比总结")
print("=" * 80)

print("\n📊 性能指标:")
print(f"{'方案':<15} {'量化时间':<15} {'模型大小':<15} {'平均生成时间':<15}")
print("-" * 70)

for scheme, data in results.items():
    avg_time = sum(o["time"] for o in data["outputs"]) / len(data["outputs"])
    print(f"{scheme:<15} {data['time']:.1f}s{'':<9} {data['size']:.2f} GB{'':<7} {avg_time:.2f}s")

print("\n💡 推荐:")
print("  • 精度优先: NVFP4A16")
print("  • 通用硬件: MXFP4A16")
print("  • 内存受限: NVFP4 W4A4")

print("\n✓ 所有模型已保存，可以直接用 vLLM 加载测试")
