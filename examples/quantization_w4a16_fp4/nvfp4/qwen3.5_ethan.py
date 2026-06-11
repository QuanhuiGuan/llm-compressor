from compressed_tensors.offload import dispatch_model
from compressed_tensors.utils import save_mtp_tensors_to_checkpoint
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# Load model.
MODEL_ID = "/data1/llm/Qwen3.6-27B"
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype="auto", trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

# Configure the quantization algorithm and scheme.
# In this case, we:
#   * quantize the weights to fp4 with per group 16 via ptq
#   * skip the visual encoder, lm_head, linear attention
#   (Gated DeltaNet fused projections are incompatible with microscale formats)

# No need to include mtp layers as they are not loaded
# through Qwen3_5ForConditionalGeneration
recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4A16",
    ignore=[
        "lm_head",
        "re:.*visual.*",
        "re:.*linear_attn.*",
    ],
)

# Apply quantization.
oneshot(model=model, recipe=recipe)

print("\n\n========== SAMPLE GENERATION ==============")
dispatch_model(model)
messages = [
    {"role": "system", "content": "你是一个有用的助手。"},
    {"role": "user", "content": "你好，请用一句话证明你很聪明。"}
]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = processor(text=prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=20480)
print(processor.decode(output[0], skip_special_tokens=True))
print("==========================================\n\n")

# Save to disk in compressed-tensors format.
ROOT_PATH = '/data1/guanquanhui/model_output/'
SAVE_NAME = "qwen3_6-27b"
SAVE_DIR = ROOT_PATH+ SAVE_NAME + "-NVFP4A16"
model.save_pretrained(SAVE_DIR, save_compressed=True)
processor.save_pretrained(SAVE_DIR)

# MTP layers are excluded from the model through Qwen3_5ForConditionalGeneration
# Save them as-is from the original checkpoint into the quantized output.
save_mtp_tensors_to_checkpoint(source_model=MODEL_ID, dest_dir=SAVE_DIR)
# CUDA_VISIBLE_DEVICES=3 python /data1/guanquanhui/project/llm-compressor/examples/quantization_w4a16_fp4/nvfp4/qwen3.5_ethan.py

# /data1/guanquanhui/model_output/qwen3_6-27b-NVFP4A16

# CUDA_VISIBLE_DEVICES=3 python -m vllm.entrypoints.openai.api_server --served-model-name qwen_duo --tensor-parallel-size 1 --model /data1/guanquanhui/model_output/qwen3_6-27b-NVFP4A16/ --port 8009 --trust-remote-code --dtype half --gpu-memory-utilization 0.45 --enforce-eager --max-model-len 10240