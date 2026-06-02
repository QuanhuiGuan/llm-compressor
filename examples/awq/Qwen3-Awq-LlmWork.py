# ================= 加载依赖 =================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from compressed_tensors.offload import get_device_map
from llmcompressor.modifiers.awq import AWQModifier

# ================= 读取模型和数据 =================
MODEL_PATH = "/data1/llm/Qwen3-32B"
# MODEL_PATH = "/data1/xiangjiaojiao/ms-swift/my_output/sft_32b_multitask_cherry_data_think_Lora"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    # device_map="auto",  # 32B 模型必备，自动分配显存防撑爆
    device_map="cpu",
    torch_dtype="auto", 
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
devices = {offloaded for _onloaded, offloaded in get_device_map(model).values()}

DATASET_PATH ="/data1/guanquanhui/jupyter/Zy_A100_jupyter/卓越大模型数据处理/data/k12_train_260513-1721_5644.json"
NUM_CALIBRATION_SAMPLES = 256
MAX_SEQUENCE_LENGTH = 8196
print("正在加载本地对话校准数据...")

ds = load_dataset("json", data_files=DATASET_PATH, split="train")
ds = ds.shuffle(seed=42).select(range(min(NUM_CALIBRATION_SAMPLES, len(ds))))


# ================= 量化处理 =================
def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
        )
    }

ds = ds.map(preprocess)

recipe = [
    AWQModifier(
        ignore=["lm_head", "re:.*mlp.gate$", "re:.*mlp.shared_expert_gate$"],
        scheme="W4A16_ASYM", 
        targets=["Linear"], 
        offload_device=torch.device("cpu"),
        # weight_observer="memoryless_minmax" # 减少显存占用方式1
    ),
]

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    # sequential_prefetch=False # 减少显存占用方式2
)


# ================= 测试一下量化后的表现 =================
print("\n========== 测试量化后模型输出 ==============")
test_messages = [
    {"role": "system", "content": "你是一个有用的助手。"},
    {"role": "user", "content": "你好，请用一句话证明你很聪明。"}
]
test_text = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
input_ids = tokenizer(test_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
output = model.generate(input_ids, max_new_tokens=2048)
generated_text = tokenizer.decode(output[0][len(input_ids[0]):], skip_special_tokens=True)
print("模型回答:", generated_text)
print("==========================================\n")


# ================= 保存结果 =================
ROOT_PATH = '/data1/guanquanhui/model_gallery/'
SAVE_NAME = "qwen-32b-awq-int4"

SAVE_DIR = ROOT_PATH+SAVE_NAME
print(f"正在保存量化模型到 {SAVE_DIR} ...")
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print("量化完成！现在你可以用 vLLM 加载这个新模型了！")



# python Qwen3-Awq-LlmWork.py