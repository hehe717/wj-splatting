# 핵심 아이디어
Flow-matching 아이디어와 3DGS 를 결합하는 것이 목표이다.

## 구조도
구조도와 수식은 [상세 방법론](details.md)을 참조한다. [DA3 초기화와 Gaussian별 λ 리포트](../../../reports/da3-gaussian-lambda-flow.html)에서 고정·보정 경로를 확인할 수 있다.

## Input images
- Input images 는 V개(1개 이상)를 받는다.
- 입력·렌더링·평가 해상도는 원본 2K인 2048×1152이다.
- 카메라 내부 파라미터 K는 제공받고, DA3에서 깊이와 pose를 추정한다.
- 첫 입력 카메라를 좌표계 기준으로 삼고 Flow 동안 카메라를 고정한다.

## Input gaussians
- DA3의 depth·pose로 위치를, RGB로 색을 초기화한 Gaussian 집합이다. 
- 총 G=500,000개를 사용한다.
- 초기값은 Input images 의 Depth 로부터 만든 가우시안 M개와, 비관측·가림 영역을 표현할 추가 G−M개로 구성한다. 
- 색상은 SH 1차를 사용한다.
- 비관측, 가림 영역을 표현할 추가 G-M 개의 초기값은 추후 [AI와 결정]한다

## Latent   
- Latent의 Input은 전체 Volume 에 정의된 가우시안들이다.
- VAE는 전체 장면을 공간 위치가 있는 여러 latent 토큰으로 압축한다.
- 속도 예측 시 공간 latent 토큰을 겹치지 않는 unit volume으로 나눈다. 각 unit volume은 여러 토큰을 포함하며, 토큰의 공간 주소와 블록 소속은 Flow 동안 고정한다.
- 랜덤 Gaussian 장면으로 사전학습한 뒤 목표 3DGS 장면으로 추가 학습한다. Flow 학습 전에는 VAE를 고정한다.

## Velocity 예측
- `[Self-Attention → Global Attention]` 블록을 $N_{\mathrm{layer}}$층 반복한 뒤 velocity head로 각 latent 토큰의 속도를 출력한다.
- Self-Attention은 같은 unit volume 내부 토큰 사이에서, Global Attention은 같은 장면의 모든 unit volume에 있는 전체 토큰 사이에서 수행한다.
- 현재 latent·초기 조건 특징·3D 공간 주소·시간·카메라 조건을 입력하고, 현재 latent와 같은 크기의 velocity를 예측한다. 정답 속도는 기존대로 목표 latent와 시작 latent의 차이다.
- $N_{\mathrm{layer}}$는 속도 예측기 한 번의 호출에 포함되는 층 수이며, Flow 적분 스텝 수 $S$와 별개다. 구체적인 층 수와 unit volume 크기는 아직 정하지 않는다.

## 최종 출력: 3DGS
- 전체 파이프라인의 최종 출력은 한 장면을 표현하는 G=500,000개의 Gaussian 집합이다.
- 각 Gaussian은 중심 $\mu_i$, 공분산 $\Sigma_i$, 불투명도 $\alpha_i$, SH 1차 색상 계수 $h_i$를 가진다.
- VAE encoder는 Gaussian을 latent로 압축하고, Flow 네트워크는 latent 속도를 예측한다.

