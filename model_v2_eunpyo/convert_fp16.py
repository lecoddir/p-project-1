"""(선택) 원본 E5 가중치(model.safetensors, fp32)를 fp16으로 줄인다. 이미 model_fp16.safetensors가 있으면 필요 없다.
사용법: python convert_fp16.py <원본 model.safetensors 경로> <저장 경로>"""
import sys, numpy as np
from safetensors.numpy import load_file, save_file
t = load_file(sys.argv[1])
save_file({k: v.astype(np.float16) for k, v in t.items()}, sys.argv[2])
print('saved', sys.argv[2])
