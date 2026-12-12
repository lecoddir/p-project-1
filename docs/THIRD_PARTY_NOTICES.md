# 외부 기술과 고지
LinkToMap 팀의 소스와 Judge 계수는 [MIT License](../LICENSE)를 따른다. 연구 평가 자료와 팀원 비교 모델은 공개 배포 구성에서 제외했다. 아래 외부 저작물은 각각의 배포 조건을 따른다. 현재 Git 후보는 의존성·빌드 번들과 E5 바이너리를 포함하지 않는다. 재배포하는 빌드에 패키지별 저작권·허가문과 필요한 글꼴 고지를 동봉해야 한다.
| 직접 프런트 의존성 | 잠금 버전 | 패키지 표시 라이선스 |
|---|---|---|
| @dagrejs/dagre | 3.1.1 | MIT |
| @xyflow/react | 12.12.0 | MIT |
| katex | 0.19.0 | MIT |
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| react-markdown | 10.1.0 | MIT |
| rehype-katex | 7.0.1 | MIT |
| remark-gfm | 4.0.1 | MIT |
| remark-math | 6.0.0 | MIT |
| @types/react | 19.3.0 | MIT |
| @types/react-dom | 19.3.0 | MIT |
| @vitejs/plugin-react | 6.1.2 | MIT |
| typescript | 7.0.2 | Apache-2.0 |
| vite | 8.3.4 | MIT |

실제 설치판의 React, React DOM, React Flow, Dagre, KaTeX에 포함된 원문 허가 고지를 함께 보존한다. KaTeX가 생성하는 폰트와 전이 의존성은 바이너리·번들 배포 단계에서 라이선스 파일을 다시 대조한다.

- [react 원문](notices/react-LICENSE.txt)
- [react-dom 원문](notices/react-dom-LICENSE.txt)
- [@xyflow/react 원문](notices/xyflow-react-LICENSE.txt)
- [@dagrejs/dagre 원문](notices/dagrejs-dagre-LICENSE.txt)
- [katex 원문](notices/katex-LICENSE.txt)

Linux wheels는 deploy/linux/linux-wheels.lock에 버전·해시를 기록했다. FastAPI, Uvicorn, ONNX Runtime, NumPy, tokenizers, OpenAI SDK, argon2-cffi 등은 각 배포물의 LICENSE/NOTICE가 적용된다. 서비스 소스가 이 패키지의 권리를 이전하지 않는다. [ONNX Runtime](https://github.com/microsoft/onnxruntime) · [OpenAI Python](https://github.com/openai/openai-python) · [argon2-cffi](https://github.com/hynek/argon2-cffi)

intfloat/multilingual-e5-small의 모델 카드에는 MIT가 표시된다. 검증한 리비전은 614241f622f53c4eeff9890bdc4f31cfecc418b3이다. 자산은 공급처 또는 승인된 사본에서 별도로 받아 동결 SHA-256을 대조한다. [고정 모델 리비전](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
