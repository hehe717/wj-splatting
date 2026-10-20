# Verified 30 dB Gaussian block VAE

이 커밋의 기준 모델은 `ConditionalGeometryBlockVAE`이며, 검증된 실행은
`experiments/feed_forward_vae_flow_readiness_20261019/flow31/vae_repair32`의
`checkpoint_004000.pt`이다. 누적 3,000-step 모델에서 1,000회 추가 학습한 결과다.

## 기준 구조

```text
Gaussian 1,000,000개
  → Morton 정렬 → 32개씩 31,250블록
  → 블록당 [중심 3 + Gaussian 속성 32×22] = 707개 값
  → 공유 Encoder → 블록당 512차원 sampled latent
  → 공유 Decoder → 블록당 Gaussian 32개 → 전체 1,000,000개
```

- 두 씬 모두 latent는 `31,250 × 512`다. 32는 한 블록의 Gaussian 개수다.
- 기하 경로는 `320→320`, 중심 경로는 `3→4`, 나머지 latent 188차원은
  전체 점 속성에서 계산한다. Decoder는 latent와 좌표 변환용 origin/extent를 받는다.
- 실제 추가 학습의 배치는 8,192블록이다. 두 씬 target 각 2,048,
  source 각 1,024, 무작위 블록 2,048을 섞어 속성 복원 오차와 KL로 학습했다.
  전체 2K 렌더링은 평가에 사용했다.
- 이것은 고정 개수 블록 codec이다. `64³` 공간 latent나, 씬마다 N이 달랐던
  `8192³→512³`, `N×32` SC-VAE의 성공 결과로 해석하지 않는다.
  현재 goal.md의 64³ 목표는 별도 미완료다.

## 확인된 품질

DAZ apartment/street의 원본 2048×1152, SH1, 씬별 train 90뷰와 test 10뷰를
평가했다. 아래는 각 분할의 평균 PSNR이며 모든 개별 뷰가 30 dB 이상이라는 뜻은 아니다.

| 씬 | train 평균 | test 평균 |
|---|---:|---:|
| apartment | 31.905960 dB | 31.709468 dB |
| street | 30.813857 dB | 30.030271 dB |

기존 별도 프로세스가 encoder·teacher·학습 체크포인트 없이 decoder와 저장 latent로
200뷰를 재평가했고, 원래 평가와 뷰별 PSNR 차이가 0이었다.
이번 커밋 정리에서는 그 원본 행을 재집계하고 체크포인트·decoder·latent의 연결 및
이관 코드의 CPU 동등성을 씬당 대표 256블록에서 확인했다.
새 GPU 렌더링이나 학습은 실행하지 않았다.
새로운 씬 일반화나 이미지 조건 Flow 성공을 주장하지 않는다.

## 코드와 실행

- `codec_model.py`: 성공 모델의 Encoder/Decoder, 손실 helper, decoder export/load.
- `codec_sampling.py`: 실제 `vae_repair32` 추가 학습의 미니배치 구성.
  `codec_model.py`에 남아 있는 이전 후보의 `sample_batch` 대신 이 함수를 사용했다.
- `verify_codec.py`: 실제 체크포인트·decoder·양씬 cache를 사용하는 CPU 검증 진입점.
- `verified_30db.json`: 기준 산출물 경로·해시, 평가 및 이관 검증 근거.
- `block_model.py`: Morton 묶음 구성과 Gaussian 속성의 pack/unpack.

저장된 가중치와 데이터는 `experiments/`에 보존하며 Git에 포함하지 않는다.
기존 학습 실행 원문은 위 실행 폴더의 `train_repair.py`와 `sampling.py`다.
이 커밋의 CPU 검증은 다음과 같이 실행한다.

```powershell
$vaePython = 'C:/Users/nawon/miniconda3/python.exe'
& $vaePython src/feed_forward_vae/verify_codec.py --run experiments/feed_forward_vae_flow_readiness_20261019/flow31/vae_repair32 --out experiments/feed_forward_vae_commit_audit_20261021/codec_verification.json
```

`load_decoder(<run>/decoder_only.pt)`로 복원기를 읽고,
`decoder.decode(z, origin, extent)`로 저장된 latent에서 Gaussian을 복원할 수 있다.
체크포인트를 읽어 Encoder까지 사용할 때는 `ConditionalGeometryBlockVAE`에
`checkpoint_004000.pt`의 `model` state를 strict 로드한다.

## 과거 공간 VAE 구현 기록

아래 `model.py`·`train.py`의 공간 VAE 기록은 보존한 이전 실험이다.
위 30 dB 성공 block codec의 구조나 실행 결과와 구분한다.

### Spatial Gaussian VAE learning check

다른 `src/` 프로젝트를 import하지 않는 독립 실험이다. 최종 성능은 실행 폴더의
`metrics_<step>.json`과 `verification.json`으로 판단한다. 실행 여부를 성공으로 간주하지 않는다.

- Gaussian 100만 개 → 16³×128 공간 latent → Gaussian 100만 개.
- 공유 point MLP, 4-head pooling + mean/max, encoder/decoder 각각 3개 3D context block.
- posterior sampling으로 학습하고 posterior mean 및 sample 복원을 별도로 평가한다.
- decoder 입력은 latent와 공통 AABB뿐이다. Gaussian·개수표·encoder skip을 전달하지 않는다.
- 예측 개수에 largest-remainder 배분을 적용한다. 셀마다 최소 4개, 총합 정확히 100만 개.
- RGB L1/SSIM/LPIPS, teacher Z-depth/alpha, opacity-mass allocation CE, warmup KL 손실.
- `--stabilize-geometry` 실행은 깊이 정규화를 장면 대각선에서 셀 대각선으로 바꿔
  깊이 손실을 16배 강화하고, 큰 Gaussian에 부드러운 scale 벌점을 추가한다.
  초기 설계와 별도 실행으로 기록하며 모델 구조·출력 개수·해상도는 동일하다.
- Gaussian 순서는 감독하지 않으며 latent를 장면별 학습 파라미터로 대체하지 않는다.
- BF16 NN, FP32 geometry/pooling/KL, checkpoint로 activation 재계산. 고정 VRAM 상한 없음.
- 매우 평평한 teacher Gaussian의 covariance에는 QR 기반 Cholesky 인자를 사용해
  FP32 covariance 생성 시 생기는 양의 정부호 손실을 피한다.

## 데이터와 기준

합성 warmup은 벽·바닥·구의 두 무작위 Gaussian 장면, 각 100만 개, 512²이다.
DAZ는 apartment/street, 원본 2048×1152, train 90/test 10을 유지한다.
검증된 SH3 teacher PLY를 SH1으로 제한하고, 중심·회전·SH 및 카메라를 첫 train 카메라
좌표계로 함께 변환한다. 변환 전후 렌더 MSE를 검사한다.

MCMC teacher의 먼 이상점 때문에 원본 중심의 min/max AABB는 수백 m~수 km가 된다.
`prepare_bounds.py`는 train 점군 범위를 확대하며 모든 train 시점에서 원래 SH1 렌더와 비교한다.
뷰별 RGB MAE≤1e-4, GT 대비 PSNR 하락≤0.01dB인 범위를 선택하고 test 뷰는 이후 별도 감사한다.
범위 밖 Gaussian만 alpha=0인 자리표시자로 바꾼다. 출력/입력 슬롯 수와 원본 PLY는 유지한다.
이 범위는 codec 복원 실험용이며, 단일 영상에서 전체 공간 범위를 추정한 결과가 아니다.

프로젝트 POC 기준은 두 씬 각각 train 평균 PSNR≥26dB이다.
설계안의 추가 압축 기준인 teacher 대비 하락≤0.5dB는 별도로 보고한다.
가림·얇은 구조·얼굴 등의 시각 품질, test 뷰, 신규 장면 일반화와 구분한다.
이번 실험은 target codec 학습이며 DA3 초기 Gaussian 20% 혼합 및 Flow 학습은 포함하지 않는다.

## 실행

검증 Python: `C:/Users/nawon/miniconda3/python.exe`, PyTorch 2.11.0+cu128,
gsplat 1.5.3, lpips, scipy, Pillow, plyfile. Windows ABI 일치 CUDA 확장을 사용한다.

```powershell
$vaePython = 'C:/Users/nawon/miniconda3/python.exe'
& $vaePython src/feed_forward_vae/check.py
& $vaePython src/feed_forward_vae/train.py --dataset synthetic --out experiments/feed_forward_vae_train_20261016/synthetic_baseline --steps 1000
& $vaePython src/feed_forward_vae/train.py --dataset daz --prepare-only --out experiments/feed_forward_vae_train_20261016/teacher_sh1
& $vaePython src/feed_forward_vae/prepare_bounds.py --out experiments/feed_forward_vae_train_20261016/bounds_audit
& $vaePython src/feed_forward_vae/train.py --dataset daz --out experiments/feed_forward_vae_train_20261016/daz_scratch --prepared-bounds experiments/feed_forward_vae_train_20261016/bounds_audit --steps 2000 --lr 0.0001 --eval-every 200 --log-every 50
& $vaePython src/feed_forward_vae/train.py --dataset daz --out experiments/feed_forward_vae_train_20261016/daz_stabilized --prepared-bounds experiments/feed_forward_vae_train_20261016/bounds_audit --steps 2000 --lr 0.0001 --eval-every 200 --log-every 50 --stabilize-geometry
```

기존 실행에는 `--resume`을 사용한다. `--stop-after`는 동일 전체 스케줄에서 중간 checkpoint를
남기고 종료한다. `--evaluate-only --resume`으로 최종 전체 시점을 다시 평가할 수 있다.
`--pretrained <latest.pt>`는 새 run에서 가중치를 이전하고, feature 통계는 새 train 입력으로 다시 계산한다.
합성 pretrained를 높은 학습률로 바로 DAZ에 적용한 `daz_baseline`은 CUDA OOM으로 실패했다.
실패 로그도 보존하며 `daz_scratch`와 구분한다.

`daz_scratch`의 초기 renderer도 OOM이 발생했다. 현재 renderer는 카메라 투영을 한 번
계산한 뒤 필요한 경우 합성 작업 공간을 나누고 전체 영상을 재조립한다. 손실은 전체 2K에서
계산한다. `check_renderer.py`의 128² 합성 예제로 RGB·depth·alpha와 gradient 동등성을
확인했다. 이 검사와 DAZ 2K 전체 뷰의 검증 범위는 다르다.

`daz_stabilized`는 무작위 초기화에서 새로 학습한다. scale 벌점은
`0.02 * mean(relu(log(scale / (0.02 * cell_geometric_size))) ** 2)`이다.
하드 상한이나 Gaussian 제거를 적용하지 않는다. 두 손실 변경을 함께 시험하므로
각각의 기여도는 분리하지 못한다. 기존 DAZ 복원의 정체를 학습 문제와 표현 용량 문제로
곧바로 단정하지 않고, 복원 PSNR·깊이 오차·scale 통계를 함께 확인한다.

## 산출물

`config.json`, 실행/재개 코드 snapshot, `train.jsonl`, `status.json`, `render_input.json`,
`latest.pt`(모델·optimizer·RNG), `metrics_<step>.json`, `eval_<step>/` 렌더 이미지,
별도 posterior sample 평가, `verification.json` 및 저장된 scene latent.

```powershell
& $vaePython src/feed_forward_vae/verify.py experiments/feed_forward_vae_train_20261016/synthetic_baseline
& $vaePython src/feed_forward_vae/verify.py experiments/feed_forward_vae_train_20261016/daz_stabilized
& $vaePython src/feed_forward_vae/check_renderer.py --dataset daz --prepared-bounds experiments/feed_forward_vae_train_20261016/bounds_audit
& $vaePython src/feed_forward_vae/report.py
```

기존 SH3 teacher와 SH1 제한 teacher의 점수는 섞지 않는다. 입력 AABB와 teacher 전처리,
합성 512²와 DAZ 2K의 차이, 실패한 실행, 전체 GPU 피크와 PyTorch allocator 피크를 리포트에 표시한다.
과거 `error.json`이 남아 있어도 현재 실행의 종료 상태를 뜻하지 않으며 `status.json`과
현재 프로세스를 함께 확인한다. 기존 scratch device 피크는 OOM·재개 이력이 누적된 값이다.

리포트는 평가 파일이 있는 `daz_stabilized`를 우선 선택하고 기존 scratch 결과도 보존한다.
`--daz-run daz_scratch`로 주 평가 실행을 명시할 수 있다. 전체 평가 플래그, DAZ 각 장면
90/10뷰, 완료 상태의 step, 성공한 artifact 검증의 step 및 metrics/checkpoint hash가 일치해야
학습·평가·재로드 감사 완료로 표시한다. 합성 artifact 검증도 필요하다.
중간 3뷰 점수는 최종 POC 판정이 아니다. model/data/backend/runtime 코드 hash와
검증 시점의 일치도 확인한다. renderer strict 동등성 검사는 별도 상태로 표시한다.
렌더러 검사는 각 장면에서 100만 Gaussian·2K 전체 1뷰의 출력과 모든 속성 gradient를 비교한다.
모든 카메라나 임의 decoder 출력에 대한 전수 검증은 아니다.
현재 strict 검사는 미통과다. 추가 진단에서 apartment teacher는 stock 자체 반복 backward의
위치·회전 gradient도 16.1~22.2% 변했다. 최종 decoder 속성 gradient 차이는 7.5e-6 이하였지만
apartment alpha 오차 1.3173e-5는 기존 1e-5 기준을 넘었다. 허용오차를 바꾸지 않았다.
teacher는 학습 중 no_grad이므로 이 teacher backward 현상을 VAE 품질 미달 원인으로
단정하지 않는다. 상세 근거는 `renderer_conditioning_diagnosis.json`에 보존한다.
`verify.py`는 모든 평가 행을 대조하고 DAZ 장면당 대표 6뷰를 재렌더링하여 checkpoint와
latent 저장·복원 경로를 검사한다. 최종 평균 점수 자체는 전체 90/10뷰 평가에서 계산한다.
sample 평가는 한 번 샘플링한 장면당 train 3/test 3뷰이다. 리포트는 mean의 동일 시점만
다시 집계하여 비교한다. zero-latent 출력 변화는 latent 의존성의 근거이며 품질 통과와 다르다.
`completion_audit.json`은 PowerShell wrapper 반환코드 1, Python 본체 종료코드 미확인과
완료된 checkpoint·전체 평가·이미지 증거를 구분한다.
생성 HTML은 `reports/feed-forward-vae-training-20261016.html`이며 Chrome에서 열어
한글·그림·표와 화면 폭을 확인한 뒤 전달한다.

## Daz 30 dB 후속 실험

새 목표는 원본 2048×1152 RGB에 대한 장면별 평균 PSNR 30 dB이다.
기존 26 dB gate와 구분하며, 두 씬의 train 90뷰와 test 10뷰를 각각 보고한다.
중간 고정 3뷰 점수만으로 달성을 판정하지 않는다. 기존 완료된 Daz 실행은
apartment/street train 평균 13.733/15.246 dB로 아직 목표 미달이다.

후속 실험은 `experiments/feed_forward_vae_30db_20261016/`에 보존한다.
`--fp32-decoder`는 encoder의 BF16 계산을 유지하면서 decoder를 FP32로 계산한다.
`--geometry-weight`가 양수이면 원본 순서와 무관한 양방향 nearest-neighbor 위치,
log principal-scale, 정규화 covariance 손실을 추가한다. 대응점은 손실 계산에만
사용하며 decoder 입력으로 전달하지 않는다. 가까운 다른 표면의 대응은 모호할 수 있다.
`--geometry-covariance-weight`는 이 보조손실 내부의 covariance 계수만 바꾼다.
기본값은 `0.02`이며 유한한 0 이상의 값만 허용한다. 위치 계수 1과 log-scale 계수
`0.02`는 유지하고, 전체에는 `--geometry-weight`를 곱한다. 설정은 `geometry_warmup`에
기록되며 resume 시 일치해야 한다. 필드가 없는 기존 실행은 `0.02`로 해석한다.

`--asinh-covariance-features`는 encoder의 Cholesky off/diag ratio 세 값에 `asinh`를
적용하고, 실제 train 입력 전체의 평균·표준편차로 정규화한 보조 경로를 추가한다.
새 `3→64` projection은 0으로 초기화하여 기존 point MLP 첫 Linear 출력에 더한다.
기존 입력 경로와 decoder 입력은 유지하며, 새 통계 buffer와 projection은 checkpoint에
저장한다. 기본값은 꺼짐이며 필드가 없는 기존 config도 꺼짐으로 해석한다.

`--grid-size 32`는 공간 주소를 32³으로 늘리는 별도 용량 실험이다. 기본값은 16이다.
같은 폭의 pretrained 모델을 옮길 때 고정 `cells` buffer만 새 격자로 교체하고 모든
학습 가중치는 strict 로드한다. 정상 resume에는 동일 격자와 손실 설정이 필요하다.
기본 최소 4개/셀과 총 100만 개를 유지하므로 32³에서는 빈 셀의 고정 슬롯 비용도 증가한다.
`--min-per-cell`은 셀별 최소 출력 수를 정하는 양의 정수이며 기본값은 4다.
새 실행의 `--grid-size 48 --min-per-cell 1`은 총 100만 개를 유지하면서 최소 배분을
110,592개로 줄인다. 이 값은 architecture 설정으로 저장되며 resume에서도 일치해야 한다.
필드가 없는 기존 checkpoint는 4로 해석한다. decoder 입력과 state tensor는 그대로다.

```powershell
& $vaePython src/feed_forward_vae/train.py --dataset daz --out experiments/feed_forward_vae_30db_20261016/grid32_geometry --prepared-bounds experiments/feed_forward_vae_train_20261016/bounds_audit --pretrained experiments/feed_forward_vae_train_20261016/daz_stabilized/latest.pt --grid-size 32 --steps 6000 --stop-after 400 --lr 0.0001 --eval-every 200 --log-every 50 --stabilize-geometry --fp32-decoder --geometry-weight 0.1
& $vaePython src/feed_forward_vae/report_30db.py
```

`fp32_control`과 `geometry_warmup`의 200-step 비교는 개선을 입증하지 못했다.
`grid32_geometry`는 빈 셀의 도달 불가능한 nearest-neighbor 목표를 확인한 뒤
1200-step checkpoint를 보존하고 중단했다. CPU FP32 진단에서 빈 셀이 forward 위치 손실의
apartment 99.0%, street 97.9%를 차지했다(학습 encoder는 BF16이므로 수치가 완전히 같지는 않다).
`--mask-empty-geometry`는 teacher가 없는 셀의 출력을 양방향 대응에서 제외하고,
해당 출력의 평균 opacity²를 기하 보조 손실에 더한다. teacher의 점유 정보는 손실에만 쓰인다.
`grid32_occupied`는 위 checkpoint에서 모델 가중치만 옮겨 새 optimizer로 시작한 수정 실험이며,
step은 0부터 다시 센다. 이 실험 역시 아직 30 dB 달성을 뜻하지 않는다.
`grid32_occupied_g1`은 그 400-step 가중치에서 기하 손실 가중치만 1로 높인 연속 실험이다.
400 step의 고정 train 3뷰 평균은 apartment 17.143, street 14.948 dB였다.
`--transport-weight`가 양수이면 64개의 셀을 teacher opacity 질량에 비례해 뽑고,
각 셀에서 최대 128개 출력과 teacher 표본을 일대일 배정하는 위치 손실을 추가한다.
출력은 무복원, teacher는 opacity 비례 복원 추출하므로 일대일 조건은 표본 행에만 적용된다.
이는 작은 표본의 분포 감독이며 전체 100만 Gaussian의 일대일 대응을 보장하지 않는다.
대응과 점유 정보는 손실에만 쓰며 decoder의 입력·출력 수·해상도는 그대로다.
`grid32_transport`의 400-step 고정 train 평균은 17.045/14.923 dB로 개선을 입증하지 못했다.
이 결과를 보존하고, 더 높았던 train 평균을 보인 `grid32_occupied_g1`을 400부터 6000까지
재개한다. 연속 초기화 실험이므로 각각의 손실 변경 효과를 엄밀하게 분리한 비교는 아니다.
재개 시 CPU/CUDA/Python 난수 상태는 LPIPS 생성 이후에 복원한다. LPIPS 생성이 CPU 난수를
소비하므로 이전 순서로는 기하·transport 표본 추출이 중단 없는 실행과 달라질 수 있었다.

`--grid-power 2`는 정규화 경계 `t=i/grid_size`를
`0.5 + 0.5 * sign(2t-1) * (2t-1)^2`로 배치하는 고정 좌표 실험이다.
32³ 토큰·128 채널을 유지하면서 AABB 중심부의 물리 셀을 촘촘하게 만든다.
Encoder의 local 좌표·QR 정규화와 decoder의 중심·scale에는 같은 물리 셀 크기를 쓴다.
깊이·기하 보조 손실과 scale 벌점의 기준 크기는 기존 `extent / grid_size`를 유지한다.
기본 p=1은 기존 checkpoint의 출력과 정확히 일치하며, p=2도 학습 가중치를 strict 로드한다.
정적 분포 감사에서는 p=2의 상위 10셀 opacity 질량이 apartment 54.6→30.6%, street 14.8→6.6%로
줄었다. 이 수치는 화질 개선의 증거가 아니며, `grid32_power2`에서 원본 2K로 따로 검증한다.
`grid32_power2`는 `grid32_occupied_g1/checkpoint_001400.pt`에서 시작했다.
동시 GPU 실행 구간은 `shared_device_intervals.json`에 기록한다. 그 구간을 포함한 device peak는
장치 전체 사용량이며, 실행별 Torch peak와 구분해야 한다.
새 리포트는 `reports/feed-forward-vae-30db-20261016.html`이다.
`verify.py`에 train/test 30 dB gate가 별도로 기록된다. latent 단독 재로드 검증과
전체 뷰 평가를 마친 체크포인트만 최종 품질 판정에 사용할 수 있다.

`--position-anchor-steps 4000`은 위치를 `sigmoid(anchor * logit(query) + raw)`로 계산하고,
새 실행의 anchor를 1에서 시작해 완료 step 4000에 0까지 선형으로 줄이는 선택 실험이다.
기본값 0은 기존 구조와 state 키를 유지한다. 활성화하면 anchor는 학습 파라미터가 아닌
체크포인트 buffer이며, 디코더에 새 입력을 전달하지 않는다. `--pretrained`는 anchor를 1로
초기화하고, `--resume`은 저장된 값과 동일한 감쇠 일정을 이어간다. 평가에는 저장된 값을 쓴다.
CPU 단일 평면 실험에서 실제 학습률 1e-4의 4000-step 감쇠는 평면 두께와 점 분포를
함께 개선했다. 이는 Daz 품질 증거가 아니며, 원본 2K 렌더링에서 별도로 확인해야 한다.
