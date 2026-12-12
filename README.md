# LinkToMap

**긴 AI 대화를 읽다가 “이 답은 어디에서 이어졌지?”라는 질문이 생길 때, 직접 참조한 문답을 한눈에 찾는 대화 맥락 지도입니다.**

가천대학교 AI P-실무프로젝트 1조 · **GASP v2.1 Full** · [프로젝트 Wiki](https://github.com/lecoddir/p-project-1/wiki)

![React](https://img.shields.io/badge/React-19-087EA4) ![TypeScript](https://img.shields.io/badge/TypeScript-7-3178C6) ![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688) ![ONNX Runtime](https://img.shields.io/badge/E5-ONNX%20Runtime-58449A)

**서비스 상태**　NAVER Cloud Platform 한국 VPC에 배포했습니다. 학교 발표·평가 기간에는 브라우저에서 바로 접속할 수 있습니다. [시연 서비스 열기](https://211.233.194.8)

## 대화를 읽는 방법

질문에 답하면 채팅 옆에 해당 문답이 노드로 나타납니다. 앞에서 정한 단가와 인원으로 금액을 계산하면 두 출처가 부모가 될 수 있습니다. 단어만 같은 독립 질문은 ROOT에서 새 가지로 시작할 수 있습니다. 노드나 검색 결과를 선택해 원문으로 돌아가고, 자동 연결이 기대와 다르면 이전 문답을 다시 골라 잠글 수 있습니다.

| 로그인 | 공개 회원가입 |
|---|---|
| ![최종 로그인 화면](docs/images/final-login.png) | ![아이디·비밀번호·확인만 입력하는 가입 화면](docs/images/final-signup.png) |

초대코드 없이 가입해 새 대화를 열 수 있습니다. 질문 입력란 위에 OpenAI 전송 및 서버 저장 안내가 표시됩니다. 개인정보나 민감정보는 입력하지 마세요. 대화·지도·첨부는 사용자별로 저장되며 로그아웃 후에도 다시 열 수 있습니다. 가입 정원은 15개 계정, 일일 AI 이용량은 사용자당 20단위입니다. [서비스 사용 안내](https://github.com/lecoddir/p-project-1/wiki/User-Guide)

| 복수 부모 자동 연결 | 연결 편집 및 확정 |
|---|---|
| ![배지 단가와 수량을 함께 참조한 세 번째 답변](docs/images/cloud-auto.png) | ![두 부모를 선택한 연결 설정 창](docs/images/cloud-editor.png) |

두 지도는 클라우드의 합성 시연 대화입니다. 서로 독립인 단가와 수량을 사용해 20,400원을 계산한 문답에 두 부모가 연결됐습니다. 사용자가 확정한 연결은 재로그인과 서버 재시작 후에도 유지됐습니다. [복원 화면](docs/images/cloud-restored.png) · [최종 질문 입력 화면](docs/images/final-composer.png)

## 서비스와 판단기

```mermaid
flowchart LR
  U["브라우저 · React Flow"] -->|HTTPS| N["Nginx"]
  N -->|Unix 소켓| A["FastAPI · 계정과 소유권 검사"]
  A --> B["답변 생성 · SSE"]
  B -->|완성된 문답| G["GASP · 검색과 관계 판단"]
  B --> O["OpenAI Responses API"]
  G --> O
  G --> E["로컬 E5 ONNX"]
  A --> S["SQLite · 첨부 저장소"]
  G --> S
```

답변을 완성한 뒤 관계를 분석합니다. 로컬 E5와 BM25가 질문·답변별 네 순위를 만들고 RRF가 후보를 합칩니다. GASP는 사용자 조건의 원출처와 자신의 선행 그래프를 확인하고 필요할 때 한 번 더 검증합니다. 외부 언어모델이 제안한 참조는 정확한 원문·ID 검증과 G03 조상 축약을 거쳐 부모로 저장됩니다. 구조화된 최종 응답, 보류·오류, 수동 잠금을 구분합니다. [판단 흐름](https://github.com/lecoddir/p-project-1/wiki/GASP-v2.1-Full) · [시스템 구조](https://github.com/lecoddir/p-project-1/wiki/System-Architecture)

## 연구 결과

고정 Q/A 평가셋 `linktomap-eval100-v1.0.0`의 **100세션·1,972문답**, 채점 **1,847문답·2,251간선**에서 GASP Full의 Micro F1은 **63.375646%**였습니다. Baseline B1의 **54.043127%**보다 **9.332519%p** 높았습니다. 초기 목표 0.80에는 미달했습니다. 추가 검증을 끄면 4.7766%p 낮아졌고, 원장·그래프 확장을 각각 끈 구성은 관측 F1이 더 높았습니다. 단일 반복 및 과거 Full 재사용에 따른 한계가 있습니다. [일곱 모델 비교](https://github.com/lecoddir/p-project-1/wiki/Experimental-Results) · [Ablation](https://github.com/lecoddir/p-project-1/wiki/Ablation-Study) · [실사용 평가](https://github.com/lecoddir/p-project-1/wiki/Real-world-Evaluation)

## 설치

Python 3.12와 Node 24.22.2를 사용했습니다. 프런트엔드는 frontend에서 npm ci와 타입 검사, Vite 빌드로 재현합니다. 백엔드는 고정 E5·tokenizer와 동결 모듈이 모두 있어야 시작합니다. 동결 모듈 3개와 Judge 계수는 소스에 포함됩니다. 저장소 루트에서 `python tools/prepare_e5.py`를 실행하면 공식 고정 리비전의 두 자산을 내려받아 지문을 확인합니다. 개발용 합성 모드는 명시적으로 --fake를 사용하고 운영 모드의 외부 API에는 비용이 발생합니다. 정확한 파일·명령·제한은 [설치 안내](deploy/README_NCP.md)에 있습니다.

## 팀과 출처

기존 저장소 소개를 남깁니다.

> # p-project-1
> P-실무프로젝트 1조 repository

팀원 모델은 비교 연구에 참여했습니다. 출시 서비스의 판단기는 GASP v2.1 Full입니다. 프로젝트 자체 소스와 Judge 계수에는 [MIT License](LICENSE)가 적용됩니다. 패키지별 라이선스와 권리 확인 경계는 [외부 기술 고지](docs/THIRD_PARTY_NOTICES.md), 검색·검증 기술의 학술 출처는 [참고문헌](https://github.com/lecoddir/p-project-1/wiki/References)에서 확인할 수 있습니다.
