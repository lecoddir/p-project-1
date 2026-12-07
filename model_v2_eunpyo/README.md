# model_v2_eunpyo

- E5 모델: Hugging Face `intfloat/multilingual-e5-small`의 `model.safetensors`와 토크나이저 파일을 받아 이 폴더의 `e5_model/`에 두고, 가중치를 fp16으로 변환해 `e5_model/model_fp16.safetensors`로 저장합니다(`e5np.py`가 이 파일 이름을 읽음).
- dev·test는 비공개 데이터라 포함하지 않았고, 결과 json(`results_v2*/`)에는 점수만 있습니다.
