# Phase 1: Primitive
- 메쉬의 연결 구조와 Primitive 가 Normal을 가지고 있으며, 3D Gaussian Splatting의 표현력을 함께 갖추는 custom primitive 후보 5개를 제안한다.
- 표현력 및 Normal 정확도, 그리고 연결구조가 잘 되어있는지에 대한 검증 방법과 선정 기준을 먼저 정한다. 검증 방법은 하나의 primitive당 30분을 넘지 않도록 설계한다. 
- GPU 메모리를 보고 병렬학습이 가능한 범위에서만 병렬학습을 허용한다. 
- 선정 기준을 가장 잘 충족하는 후보 1개로 Phase 2를 진행한다.

#  Phase 2: 구조 설계도 작성
- Phase 3 를 위한 설계도 작성이다. Phase 1 에서 선정한 Primitive 를 사용한다.
- 역깊이 프러스텀에서 착안해 카메라가 이동할 때도 가까운 공간에는 primitive를 촘촘하게, 먼 공간에는 성기게 배치 하는 구조를 고안한다.
- 특징 추출에는 [Self-Attention → Cross-Attention] × N 구조를 활용한다. 다른 방안과 섞어 사용해도 좋다.
- 입력 뷰에서 관측되지 않은 영역은 조건부 Flow Matching 등 생성 모델로 복원하는 방식을 검토한다.

# Phase 3: 구현 & 학습
- 위 내용으로 구현 & 학습을 진행한다.

# 평가
- 최대 90도 Novel view 에서 평균 psnr 28 달성
- 달성하지 못하면, 실패 원인을 분석하여 memory.md 에 기록하고, Phase 1부터 다시 진행한다.

# 기타
- 아이디어 고안 및 실패ㅔ원인 분석에는 Astra Max, 구현 및 학습에는 Sol 6.1 high 모델을 사용한다.
- 아이디어 고안시에는, 기존 아이디어가 실패한 원인을 참조하여 진행한다.
- 각 Phase 마다 memory.md에 관련 내용 기록을 진행한다.
- 출력물에도, 고해상도의 Detail 이 살아있어야 한다.
- 학습 20분 정도 진행 후, 기존 학습보다 낮은 성능을 보인다면 조기 종료한다.

# Input
- 2K 해상도 사진 1~3장을 받는다.
- Intrinsic 만 주어지며, Extrinsic 은 주어지지 않는다

# Subagent
- 각 Phase는 새로운 Subagent 를 통해서 진행한다.
- 각 Phase 의 결과는 memory.md에 기록한다.
- 같은 Phase의 수정·재시도는 가능한 한 같은 agent가 이어간다.

# 데이터셋
- Daz 데이터셋
