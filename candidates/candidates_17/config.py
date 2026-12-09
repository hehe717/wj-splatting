"""설정. reports/structure-png-revision.html 이 정하지 않은 값은 여기서 기본값을 고르고 전부 CLI(--이름 값)로 바꿀 수 있다.

preset: local(기본값 그대로, 작은 백본) / remote(80 GB, 큰 백본).
"""
import os
from dataclasses import dataclass

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass(frozen=True)
class Config:
    # ---- 데이터 ----
    data_root: str = "C:/Users/nawon/ws/3d_datasets/daz"
    scenes: str = "street_001,street_002"  # 쉼표 구분
    max_input_views: int = 0  # 씬마다 입력 뷰로 쓸 train 뷰 수 (0 = 전부, 그 외 균등 간격)
    cache_dir: str = os.path.join(_ROOT, "experiments", "structure_fm", "cache")
    backproj_stride: int = 4  # 조밀 점구름: train 뷰 역투영 간격(px)
    voxel_m: float = 0.01  # 조밀 점구름 voxel 평균 크기(m)

    # ---- 좌표계 (p_i) ----
    # 입력 뷰의 OpenCV 카메라 좌표(m) x → u = x / contract_scale_m → ‖u‖>1 이면 (2−1/‖u‖)·u/‖u‖ → p = 그 값 / p_std
    # 역변환: y = p·p_std, ‖y‖>1 이면 u = y/‖y‖ / (2−min(‖y‖, contract_max_norm)), x = u·contract_scale_m
    contract_scale_m: float = 4.0
    contract_max_norm: float = 1.95  # 역변환에서 ‖y‖ 상한 (2 에서 발산) → 최대 80 m
    p_std: float = 1.0  # p 표준화 상수. f 는 Encoder 끝의 affine 없는 LayerNorm 으로 이미 단위 분산

    # ---- 앵커 ⑪ ----
    N: int = 4096
    placement: str = "screen"  # screen: FPS 거리를 d(x) 로 나눔 / fps: 3D 균일
    placement_dmin_m: float = 0.3  # d(x) = max(‖x‖, dmin). ‖x‖ = 입력 카메라 중심까지 거리 (z<=0 인 점에서도 정의됨)
    kv: int = 32  # Encoder K/V: 앵커 셀(최근접 앵커가 그 앵커인 조밀 점)에서 뽑는 점 수
    ra_knn: int = 3  # 국소 스케일 R_a = 최근접 앵커 ra_knn 개 평균 거리(m)

    # ---- 1단계 AE ----
    df: int = 64
    ng: int = 32
    sh_degree: int = 1  # "SH=1" 을 SH 차수 1(계수 4개)로 읽음. 0 이면 시점 무관 색
    pe_freqs: int = 10  # L_f
    enc_width: int = 128
    enc_depth: int = 2
    enc_heads: int = 4
    dec_width: int = 256
    dec_depth: int = 4
    dec_heads: int = 8
    offset_max_ra: float = 2.0  # 중심 = p_i + tanh(·)·offset_max_ra·R_a
    scale_bias: float = -2.5  # 크기 = R_a·exp(clamp(o + scale_bias, max=scale_log_max))
    scale_log_max: float = 1.0
    opacity_bias: float = 2.0
    # 2-1절 섭동. 각 섭동을 perturb_prob 확률로 걸고, 세기는 U(0, max) 에서 뽑는다. 단위는 latent(p, f) 그대로
    sigma_p_max: float = 0.01
    sigma_f_max: float = 0.1
    rho_max: float = 0.2
    perturb_prob: float = 0.5
    # 렌더 손실 = w_l1·L1 + w_ssim·(1−SSIM) + w_lpips·LPIPS, 이미지 전체
    w_l1: float = 0.8
    w_ssim: float = 0.2
    w_lpips: float = 0.05
    lpips_net: str = "alex"  # 2K 전체 이미지 VGG LPIPS 는 로컬(9.8 GB 상한)에서 OOM → 로컬 alex, remote vgg
    views_per_step: int = 1  # 한 step 에 렌더하는 GT 뷰 수
    ae_steps: int = 20000
    ae_lr: float = 4e-4

    # ---- 2단계 FM ----
    backbone: str = "dinov3_vits16"
    D: int = 512
    fm_depth: int = 6
    fm_heads: int = 8
    dt: int = 256  # D_t
    S: int = 50  # 추론 Euler 걸음 수
    fm_w_p: float = 1.0  # velocity 손실의 p 채널 가중 (1, 1 이면 리포트의 ‖v̂ − (x₁ − x₀)‖² 평균)
    fm_w_f: float = 1.0
    batch_size: int = 1
    fm_steps: int = 50000
    fm_lr: float = 1e-4

    # ---- 공통 ----
    warmup: int = 500
    log_every: int = 100
    save_every: int = 5000
    seed: int = 0


PRESETS = {
    "local": {},
    "remote": dict(
        N=16384, backbone="dinov3_vith16plus", D=1024, fm_depth=12, fm_heads=16,
        enc_width=256, enc_depth=4, enc_heads=8, dec_width=512, dec_depth=8, dec_heads=8,
        views_per_step=4, batch_size=4, lpips_net="vgg",
    ),
}
