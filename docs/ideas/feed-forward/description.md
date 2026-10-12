# 핵심 아이디어
구조도는 structure.png 를 참조한다

## Input images
- Input images 는 1~N 개 를 받는다고 가정한다.
- 해상도는 일단 2K 로 시작하자.

## Input gaussians
- 초기값 혹은 이전 스텝에서 만들어진 가우시안이다.
- 총 N개로 이뤄져있다.
- 초기값은 Input images 의 Depth 로 부터 만든 가우시안 M 개와, N-M 개의 [어떤 규칙에 의해 분포되고 초기화된] 가우시안들로 한다.

## Image Features
- Image feature 를 적절한 백본을 통해 추출한다.

## Gaussian features
- 3D 공간이해를 잘 하고있는 feature 로 만들어야한다.
- Input gaussians 로부터 만들어진다.
- model 의 input 으로 들어간다.

## Model
- Input으로 image features, gaussian features 를 받는다
- 출력으로 해당 가우시안을 refine 하는 diff 가 나온다.

## Loss
- 위의 refine diff + previous gaussian 으로 refined 된 가우시안을 만들고 다양한 뷰에서 렌더링한다.
- GT 와 비교해서 [다양한 로스] 를 사용한다.

## Depth Model
- F1 스코어가 좋은 모델로 선정한다.

## 비고
- 모바일 친화 연산들을 써야한다. 추후 퀄컴 혹은 엑시노스로 넣을 모델이다.