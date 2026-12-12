# 설치와 운영

**공급 조건**. 이 소스는 Python 3.12 및 Node 24.22.2 기준이다. Linux 검증은 x86-64 Ubuntu 24.04와 cgroup v2를 사용했다. 동결 모듈 3개와 Judge 계수는 소스에 포함된다. 저장소 루트에서 `python3 tools/prepare_e5.py`를 실행하면 공식 고정 리비전에서 E5 자산 두 개를 받아 각각 SHA-256을 확인한다.

| backend 기준 파일 | 공급·검증 방법 |
|---|---|
| models/intfloat__multilingual-e5-small/onnx/model_qint8_avx512_vnni.onnx | 아래 고정 리비전의 ONNX, 118,346,824바이트. LFS 객체 SHA-256과 공식 동결값 일치 |
| models/intfloat__multilingual-e5-small/tokenizer.json | 같은 리비전, 17,082,730바이트. 다운로드 바이트와 공식 동결값 일치 |
| app/judge_weights.json | 기준 소스의 로컬 Judge 계수. 해당 파일과 7-D 자산 지문을 대조한다. 팀의 MIT License를 적용한다. |
| evaluation/__init__.py, evaluation/development_live.py, evaluation/live_smoke.py | 저장소에 동결된 원본 3개가 포함된다. backend/release_service/pins.json의 파일 SHA-256과 대조한다. 빈 파일·재작성·개행 변환도 거부된다. |

E5 공급처의 리비전은 **614241f622f53c4eeff9890bdc4f31cfecc418b3**이다. 모델 카드의 MIT 표기와 별도로 자산을 재배포하는 주체가 저작권·허가 고지를 보존해야 한다. 이 Git 소스에는 모델 바이너리와 tokenizer의 복사본이 없다. [고정 파일 목록](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)

공식 ONNX SHA-256은 `dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88`, tokenizer SHA-256은 `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39`이다.

## 빌드와 합성 점검

Linux에서 의존성 및 모델이 제공되면 다음 절차를 사용한다. 셸의 현재 디렉터리는 저장소 루트다. WHEELHOUSE에는 deploy/linux/linux-wheels.lock에 맞는 40개 Linux wheel을 준비한다. 가상환경과 설치 소유자는 운영 서비스 계정과 분리한다.

```bash
(cd frontend && npm ci --ignore-scripts --no-audit --no-fund && npm run typecheck && npm run build)
bash deploy/linux/install.sh
.venv/bin/python -B tests/platform_probe.py /tmp/linktomap-platform-result.json
```

마지막 명령은 실제 E5, 정확한 파일 지문, 세 프롬프트·스키마, Argon2id를 확인한다. 배포 작업 외부의 새 개인 디렉터리를 준비하고, 모의 서비스 설정은 운영 키 없이 주입한다. 재현에 사용한 초대 가입·로그인·HTTP·재시작 검사는 아래 명령이다. 비특권 systemd 사용자 세션에서 실행한다. 이 하니스는 임의 초대코드와 암호를 자체 생성한다.

```bash
result_dir=$(mktemp -d)
systemd-run --user --wait --collect --pipe -p Delegate=yes --working-directory="$PWD/backend" "$PWD/.venv/bin/python" -B "$PWD/tests/account_checks.py" "$result_dir"
```

대화형 합성 화면은 별도 테스트 환경에 서버 측 LTM_INVITE와 유효한 **synthetic=true** 시험 가격표를 주입한 뒤 `.venv/bin/python -B launch.py --fake --port 8821`로 연다. HTTP 주소는 해당 PC의 127.0.0.1:8821이다. 기본 합성 저장소는 출시 루트 상위 두 단계에서 service_data/8b3/synthetic을 사용하므로 전용 작업 디렉터리에서 실행한다. 명시한 테스트 초대 설정이 없으면 가입, 가격이 없거나 만료되면 AI 작업이 제한된다. Windows에서는 독립 Python 3.12 환경에 호환되는 고정 버전 의존성을 준비하고 `./release.ps1 -Fake -Python <python.exe>`를 사용한다. 이번 깨끗한 재현은 Linux에서 수행했다.

## HTTPS 운영과 복원

1. 서비스 담당자는 비특권 서비스 계정, Nginx 전용 소켓 그룹, 코드 읽기 전용 권한을 마련한다. 서비스 계정만 쓰는 데이터 볼륨과 운영자 전용 백업을 분리한다. 운영 볼륨의 실마운트·UUID·표식을 확인하고 최초 DB는 명시적인 provision으로 만든다.
2. deploy/linktomap.env.example의 변수 이름에 따라 루트 소유 0600 운영 설정을 준비한다. HTTPS Origin, 소켓, 인증서, 키, 초대코드, 승인 가격·만료·예산·공급자 청구 상계는 운영자가 별도로 설정한다. 실제 인증정보를 셸 명령 인자나 프런트 빌드에 넣지 않는다.
3. deploy/linux/render_proxy.py로 Nginx 설정을 생성해 nginx -t로 확인한다. 운영 단위 파일은 deploy/systemd/linktomap.service다. 프록시는 TCP 백엔드를 외부에 열지 않고 제한된 Unix 소켓으로 요청을 전달한다. 운영 서비스는 start.sh와 preflight.sh를 거친다.
4. AI 중지와 작업 종료·서비스 정지 후 backup.sh로 SQLite와 첨부를 묶어 백업하고 inventory 지문을 별도로 보관한다. restore.sh는 새 경로로 복원하고 모든 로그인 토큰을 폐기한다. 운영자는 최근 원장과 미정산 금액을 대조하기 전 AI를 재개할 수 없다.
5. 실제 OpenAI 연결에는 비용이 발생한다. 사용자·전체 동시 작업은 각각 1개, 일일 사용자 이용량은 20단위다. NCP 인프라와 OpenAI 사용료는 별개다. 공인 주소, 실제 VM 호환성 및 운영 인증서 검증 결과는 공개 배포 후 추가한다.

## 단기 시연용 공개 가입 및 비용 통제

서버에서 LTM_SIGNUP_MODE=open, LTM_MAX_USERS=15로 설정하면 아이디·비밀번호·확인만으로 등록한다. 전체 계정 수에는 비활성 계정도 포함한다. 기본 invite 모드는 기존 초대코드를 요구한다. 가입 한도는 기존 계정의 로그인에 영향을 주지 않는다.

공인 IPv4 사용 시 인증서를 받은 후 render_proxy.py에 --acme-webroot /var/www/linktomap-acme를 지정한다. 이 구성은 SNI가 없는 IP 접속도 처리하고 정확한 Host를 검사한다. HTTP-01 이외의 평문 요청은 고정 HTTPS 주소로 이동한다. 인증서 발급 전에는 challenge만 제공한다.

실제 호출 전 Standard 처리를 지정한다. 비용 원장은 실제 모델 문맥 상한 1,050,000토큰으로 호출별 비용을 예약한다. 별도 직렬화 입력 제한과 GASP 의미 입력 예산은 그대로 적용한다. 운영 단가에는 검증된 최대 적용 단가를 사용하므로 원장 정산값은 공급자 청구액보다 클 수 있다. 사용량이 없거나 발송이 불확실한 호출은 전액 예약이 남는다. 공개 전 운영자가 검증 예산, 총액, 가격 만료와 실제 잔액을 대조한다.
