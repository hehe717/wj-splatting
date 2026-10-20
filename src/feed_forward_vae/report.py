"""Build an evidence-linked Korean HTML report from recorded experiments."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'experiments/feed_forward_vae_train_20261016'
DEST = ROOT/'reports/feed-forward-vae-training-20261016.html'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def link(path):
    return html.escape(os.path.relpath(path, DEST.parent).replace('\\', '/'), quote=True)


def chart(folder, scenes):
    series = {scene: [] for scene in scenes}
    for path in sorted(folder.glob('metrics_*.json')):
        if '_sample' in path.stem:
            continue
        data = read(path)
        for scene in scenes:
            if scene in data['summary']:
                series[scene].append((data['step'], data['summary'][scene]['train']['psnr_gt']))
    end = max(1, max((p[0] for points in series.values() for p in points), default=0))
    lines = []
    for value in (0, 10, 20, 26, 30, 40):
        y = 250-value/40*215
        lines.append(f'<path d="M55 {y}H750" stroke="{"#be5a30" if value==26 else "#ddd"}" stroke-dasharray="4 4"/><text x="45" y="{y+4}" text-anchor="end">{value}</text>')
    for i, (scene, points) in enumerate(series.items()):
        coords = ' '.join(f'{55+s/end*695:.1f},{250-v/40*215:.1f}' for s,v in points)
        color = ['#207463', '#a44d2f'][i]
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{"none" if i==0 else "8 4"}"/>')
        lines.append(f'<text x="{80+i*270}" y="20" fill="{color}">{scene}</text>')
    lines.append(f'<text x="55" y="275">0</text><text x="745" y="275" text-anchor="end">{end:,} steps</text><text x="10" y="20">dB</text>')
    return '<svg viewBox="0 0 790 285" role="img" aria-label="학습 step에 따른 PSNR">'+''.join(lines)+'</svg>'


def latest(folder):
    paths = sorted(p for p in folder.glob('metrics_*.json') if '_sample' not in p.stem)
    return read(paths[-1]), paths[-1]


def checked(folder, metrics, metrics_path):
    path = folder/'verification.json'
    if not path.exists():
        return False
    verification = read(path)
    return (verification.get('artifact_checks_passed') is True
            and verification.get('step') == metrics['step']
            and verification.get('metrics_sha256') == hashlib.sha256(metrics_path.read_bytes()).hexdigest()
            and verification.get('checkpoint_sha256') == hashlib.sha256((folder/'latest.pt').read_bytes()).hexdigest()
            and all(verification.get('verification_code_sha256', {}).get(name)==hashlib.sha256((ROOT/'src/feed_forward_vae'/name).read_bytes()).hexdigest()
                    for name in ('model.py', 'data.py', 'backend.py', 'runtime.py')))


def figures(folder, metrics, scene):
    directory = folder/f"eval_{metrics['step']:06d}"
    rows = []
    for frame in ('0000', '0005') if scene in ('apartment', 'street') else ('0000',):
        cells = []
        for kind, label in [('gt', 'GT'), ('teacher', 'SH1 teacher'), ('prediction', 'VAE 복원')]:
            path = directory/f'{scene}_{frame}_{kind}.png'
            if path.exists():
                cells.append(f'<figure><a href="{link(path)}" target="_blank"><img src="{link(path)}" alt="{scene} {frame} {label}" loading="lazy"></a><figcaption>{label}</figcaption></figure>')
        rows.append(f'<h3>{scene} · frame {frame}</h3><div class="images">'+''.join(cells)+'</div>')
    return ''.join(rows)


def main(daz_run=None):
    synthetic, syn_path = latest(RUNS/'synthetic_baseline')
    available = [name for name in ('daz_scratch', 'daz_stabilized')
                 if any((RUNS/name).glob('metrics_[0-9]*.json'))]
    selected = daz_run or available[-1]
    folder = RUNS/selected
    daz, daz_path = latest(folder)
    status = read(folder/'status.json')
    verified = checked(folder, daz, daz_path)
    renderer_path = RUNS/'renderer_check_daz.json'
    renderer = read(renderer_path) if renderer_path.exists() else {}
    renderer_ok = (renderer.get('passed') is True
                   and {r['scene'] for r in renderer['scenes']}=={'apartment', 'street'}
                   and all(r['passed'] and r['gaussians']==1_000_000 and r['resolution']==[2048, 1152] for r in renderer['scenes'])
                   and renderer['code_sha256']['runtime.py']==hashlib.sha256((ROOT/'src/feed_forward_vae/runtime.py').read_bytes()).hexdigest())
    complete = (status['status']=='complete' and status['step']==daz['step']
                and daz['full_evaluation'] and verified
                and checked(RUNS/'synthetic_baseline', synthetic, syn_path)
                and set(daz['summary'])=={'apartment', 'street'}
                and all(v['train']['views']==90 and v['test']['views']==10 for v in daz['summary'].values()))
    passed = all(v['train']['psnr_gt']>=26 for v in daz['summary'].values())
    claim = ('학습·평가 완료 · DAZ POC '+('통과' if passed else '미달')) if complete else '합성 학습 확인 · DAZ 검증 진행 중'
    names = {'daz_scratch': 'DAZ 기존 손실', 'daz_stabilized': 'DAZ 기하 손실 보강'}
    results = [(names[name], RUNS/name, *latest(RUNS/name)) for name in available]
    rows = []
    for group, result in [('합성 · 512²', synthetic)]+[(name, result) for name, _, result, _ in results]:
        for name, splits in result['summary'].items():
            train, test = splits['train'], splits['test']
            reference = f"{train['teacher_psnr_gt']:.2f}" if group.startswith('DAZ') else '합성 teacher = GT'
            drop = f"{train['teacher_drop_db']:.2f}" if group.startswith('DAZ') else '—'
            gate = ('통과' if train['psnr_gt']>=26 else '미달') if result['full_evaluation'] else '중간 · 판정 전'
            if group.startswith('DAZ') and result['full_evaluation']:
                gate = 'POC '+gate+' / 압축 '+('통과' if train['teacher_drop_db']<=.5 else '미달')
            rows.append(f'<tr><td>{group}<br><b>{name}</b></td><td>{result["step"]:,}</td><td>{reference}</td><td>{train["psnr_gt"]:.2f}</td><td>{test["psnr_gt"]:.2f}</td><td>{drop}</td><td>{train["views"]}/{test["views"]}</td><td>{gate}</td></tr>')
    audits = []
    for name in ('apartment', 'street'):
        audit = read(RUNS/'bounds_audit'/f'{name}.json')
        audits.append(f'<tr><td>{name}</td><td>{audit["outside_count"]}</td><td>{audit["extent"][0]:.2f}m</td><td>{max(r["render_mae"] for r in audit["per_view"]):.2e}</td><td>{max(r["old_psnr_gt"]-r["new_psnr_gt"] for r in audit["per_view"]):.2e}dB</td></tr>')
    images = ''.join(figures(folder, daz, name) for name in ('apartment', 'street'))
    baseline_images = '' if selected=='daz_scratch' else '<details><summary>기존 손실 실행의 복원 이미지</summary>'+''.join(figures(RUNS/'daz_scratch', latest(RUNS/'daz_scratch')[0], name) for name in ('apartment', 'street'))+'</details>'
    syn_images = figures(RUNS/'synthetic_baseline', synthetic, 'synthetic_0')
    verification_text = '현재 평가 step과 일치하는 성공 검증 파일 없음' if not verified else html.escape(json.dumps(read(folder/'verification.json'), ensure_ascii=False, indent=2))
    sample_rows = []
    sample_path = folder/f'metrics_{daz["step"]:06d}_sample.json'
    if sample_path.exists():
        sample = read(sample_path)
        assert sample['step']==daz['step'] and sample['posterior_sampled']
        mean_lookup = {(r['scene'], r['split'], r['frame']): r for r in daz['per_view']}
        for name, splits in sample['summary'].items():
            for split, summary in splits.items():
                sampled = [r for r in sample['per_view'] if r['scene']==name and r['split']==split]
                matching = [mean_lookup[(name, split, r['frame'])] for r in sampled]
                mean_psnr = sum(r['psnr_gt'] for r in matching)/len(matching)
                sample_rows.append(f'<tr><td>{name}</td><td>{split} {len(sampled)}뷰</td><td>{mean_psnr:.3f}</td><td>{summary["psnr_gt"]:.3f}</td></tr>')
    sample_table = '<p>현재 step의 sample 평가 없음</p>' if not sample_rows else '<div class="scroll"><table><thead><tr><th>장면</th><th>동일 평가 시점</th><th>posterior mean dB</th><th>posterior sample dB</th></tr></thead><tbody>'+''.join(sample_rows)+'</tbody></table></div>'
    dependence = '<p>저장 latent 재로드·의존성 검증 대기 중입니다.</p>'
    if verified:
        dependence_rows = []
        for name, evidence in read(folder/'verification.json')['scenes'].items():
            views = evidence['reloaded_latent_render_views']
            zero_mae = sum(r['zero_latent_rgb_mae'] for r in views)/len(views)
            zero_psnr = sum(r['zero_latent_psnr_gt'] for r in views)/len(views)
            mean_psnr = sum(r['psnr_gt'] for r in views)/len(views)
            dependence_rows.append(f'<tr><td>{name}</td><td>{len(views)}뷰</td><td>{mean_psnr:.2f}</td><td>{zero_psnr:.2f}</td><td>{zero_mae:.4f}</td><td>{"관찰" if evidence["latent_dependence_observed"] else "미관찰"}</td></tr>')
        dependence = '<div class="scroll"><table><thead><tr><th>장면</th><th>재렌더 시점</th><th>저장 latent dB</th><th>zero latent dB</th><th>출력 RGB MAE</th><th>latent 의존성</th></tr></thead><tbody>'+''.join(dependence_rows)+'</tbody></table></div>'
    statuses = {name: read(path/'status.json') for name, path, _, _ in results}
    memory = {name: state.get('memory', state.get('previous_status', {}).get('memory', {})) for name, state in statuses.items()}
    execution_rows = []
    for name, state in [('합성 baseline', read(RUNS/'synthetic_baseline/status.json'))]+list(statuses.items()):
        observed = state.get('previous_status', state)
        mem = observed.get('memory', {})
        elapsed = observed.get('elapsed_seconds')
        duration = f'{elapsed:.1f}초 ({elapsed/60:.1f}분)' if elapsed is not None else '기록 없음'
        execution_rows.append(f'<tr><td>{name}</td><td>{mem.get("device_peak_used_mib", 0):,.0f}</td><td>{mem.get("torch_peak_allocated_mib", 0):,.0f}</td><td>{mem.get("torch_peak_reserved_mib", 0):,.0f}</td><td>{duration}</td></tr>')
    renderer_text = '원래 gsplat과의 출력·gradient 동등성은 128² 합성 예제에서 확인했습니다. DAZ 2K 검사는 아직 완료되지 않았습니다.'
    if renderer and not renderer_ok:
        renderer_text = 'DAZ 2K 각 장면 1뷰·100만 Gaussian의 출력과 모든 속성 gradient를 비교했습니다. strict 동등성 검사는 미통과입니다. 학습·전체 평가·산출물 감사의 완료와 renderer 동등성 통과는 별도 상태입니다.'
    if renderer_ok:
        rgb_error = max(r['rgb_max_abs_error'] for r in renderer['scenes'])
        depth_error = max(r['depth_max_abs_error_m'] for r in renderer['scenes'])
        gradient_error = max(g['relative_l2'] for r in renderer['scenes'] for g in r['gradient_errors'].values())
        renderer_text = f'원래 gsplat과의 동등성은 DAZ 각 장면의 1뷰에서, 100만 Gaussian·2048×1152 전체 영상 및 모든 Gaussian 속성 gradient를 비교해 확인했습니다. 최대 RGB 오차 {rgb_error:.2e}, depth 오차 {depth_error:.2e}m, gradient 상대 L2 오차 {gradient_error:.2e}입니다. 전체 카메라나 임의 decoder 출력에 대한 전수 검증은 아닙니다.'
    diagnosis_path = RUNS/'renderer_conditioning_diagnosis.json'
    if diagnosis_path.exists() and not renderer_ok:
        diagnosis = read(diagnosis_path)
        apartment_teacher = next(c for c in diagnosis['cases'] if c['scene']=='apartment' and c['source']=='teacher')
        repeats = [v for key, v in apartment_teacher['comparisons'].items() if key.startswith('stock_repeat')]
        variations = [v['gradients'][key]['relative_l2']*100 for v in repeats for key in ('means', 'quats')]
        aspect = repeats[0]['gradients']['means']['scale_aspect']
        decoder_comparisons = [v for c in diagnosis['cases'] if c['source']=='decoder' for v in c['comparisons'].values()]
        decoder_gradient = max(g['relative_l2'] for v in decoder_comparisons for g in v['gradients'].values())
        decoder_alpha = max(v['alpha_max_abs'] for v in decoder_comparisons)
        renderer_text += f' 추가 진단에서 apartment teacher는 stock renderer 자체의 반복 backward에서도 위치·회전 gradient 상대 L2가 {min(variations):.1f}~{max(variations):.1f}% 변했고, 관련 Gaussian의 축비는 {aspect:.3e}였습니다. 최종 decoder 출력 두 장면의 Gaussian 속성 gradient 차이는 최대 {decoder_gradient:.2e}로 작았지만, apartment 분할 렌더 alpha 최대 오차 {decoder_alpha:.4e}는 원래 기준 1e-5를 넘었습니다. 기준을 완화해 통과로 바꾸지 않았습니다. teacher는 학습에서 no_grad로 렌더하므로 teacher backward 불안정성을 VAE 품질 미달의 원인으로 단정할 수 없습니다. 진단 범위는 장면·source당 1뷰이며 모델 파라미터 gradient 검사는 아닙니다.'
    psnr_check_path = RUNS/'renderer_decoder_psnr_check.json'
    if psnr_check_path.exists():
        psnr_check = read(psnr_check_path)
        max_difference = max(r['absolute_psnr_difference_db'] for r in psnr_check['per_scene'])
        renderer_text += f' 최종 decoder의 각 장면 frame 0000에서 stock 대비 분할 렌더 PSNR 차이는 최대 {max_difference:.6f}dB였습니다. 해당 시점의 낮은 품질은 stock 렌더에서도 확인됐으며, 이것이 모든 학습 step의 동등성을 증명하지는 않습니다.'
    daz_charts = ''.join(f'<div><h3>{name} · 2K</h3>{chart(path, result["summary"])}</div>' for name, path, result, _ in results)
    run_states = ''.join(f'<li><b>{name}</b>: {html.escape(statuses[name]["status"])} · 기록된 학습 {statuses[name].get("step", statuses[name].get("preserved_step", 0)):,} step / 아래 평가는 {result["step"]:,} step · {"전체 뷰" if result["full_evaluation"] else "중간 일부 뷰"}</li>' for name, path, result, _ in results)
    source_links = [(syn_path, '합성 전체 평가'), (daz_path, 'DAZ 평가'),
                    (RUNS/'synthetic_baseline/code_compatibility_audit.json', '합성 checkpoint 코드 호환성 감사'),
                    (RUNS/'teacher_sh1/teacher_metrics.json', '원본 SH1 teacher 200뷰 평가'),
                    (RUNS/'bounds_audit/apartment.json', 'apartment 범위 감사'),
                    (RUNS/'bounds_audit/street.json', 'street 범위 감사'),
                    (RUNS/'renderer_check.json', '렌더러 출력·gradient 비교'),
                    (renderer_path, 'DAZ 2K 각 장면 1뷰 렌더러 출력·전체 속성 gradient 비교'),
                    (RUNS/'renderer_conditioning_diagnosis.json', 'teacher 반복 backward·최종 decoder 렌더러 수치 진단'),
                    (psnr_check_path, '최종 decoder 각 장면 1뷰 stock·분할 렌더 PSNR 대조'),
                    (RUNS/'final_visual_verification.json', '4개 장면 train/test 대표 이미지 육안 검토'),
                    (RUNS/'daz_baseline/error.json', '사전학습 이전 실패 로그'),
                    (RUNS/'daz_scratch/error.json', '기존 DAZ 실행의 과거 OOM 로그'),
                    (RUNS/'decoder_probe_400.json', '기존 손실 400-step Gaussian 크기 진단'),
                    (ROOT/'src/feed_forward_vae/README.md', '실행 방법·제한')]
    source_links += [(path, name+' 평가') for name, _, _, path in results]
    source_links += [(folder/'verification.json', '선택 실행의 산출물 검증'),
                     (RUNS/'synthetic_baseline/verification.json', '합성 산출물 검증'),
                     (folder/'status.json', '선택 실행의 메모리·경과시간'),
                     (folder/'completion_audit.json', '종료·checkpoint·전체 평가 감사 및 wrapper 반환코드'),
                     (folder/f'metrics_{daz["step"]:06d}_sample.json', '선택 실행의 posterior sample 평가')]
    sources = ''.join(f'<li><a href="{link(p)}">{label}</a></li>' for p,label in source_links if p.exists())
    document = '''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>공간 Gaussian VAE 실제 학습 검증</title><style>
:root{color-scheme:light;--ink:#1f302e;--muted:#526660;--line:#d8e0db;--accent:#207463}*{box-sizing:border-box}body{margin:0;background:#f2f5f1;color:var(--ink);font:16px/1.65 'Segoe UI','Malgun Gothic',sans-serif}main{max-width:1260px;margin:auto;padding:48px 28px}header{padding:30px 0}h1{font-size:42px;line-height:1.22;letter-spacing:-1.8px;max-width:1000px}h2{font-size:26px;line-height:1.35}h3{font-size:19px;margin-bottom:10px}p{max-width:1000px}.eyebrow{font-weight:700;color:var(--accent);letter-spacing:1px}.lead{font-size:20px}.panel{background:#fff;border:1px solid var(--line);padding:28px;margin:24px 0;border-radius:12px}.badge{display:inline-block;background:#e2ece3;padding:5px 12px;border-radius:30px}.warning{border-left:4px solid #b46737;padding:12px 18px;background:#faf0e7}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.metric{padding:20px;background:#e7eee8;border-radius:8px}.metric b{display:block;font-size:28px}.metric span,.note,figcaption{color:var(--muted);font-size:14px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:740px;text-align:left;font-size:14px}td,th{padding:12px 9px;border-bottom:1px solid var(--line)}th{background:#edf2ed}td:nth-child(n+2){font-variant-numeric:tabular-nums}svg{width:100%;display:block}svg text{font:14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#42554d}.charts{display:grid;grid-template-columns:1fr 1fr;gap:20px}.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;display:block;background:#e4e9e4}figcaption{margin:7px 0}a{color:#1d6f5f}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:#f4f6f3;padding:16px}details{margin-top:20px}footer{color:var(--muted);padding:20px 0}@media(max-width:760px){main{padding:20px 14px}h1{font-size:31px}.panel{padding:18px}.metrics,.charts,.images{grid-template-columns:1fr}.metric b{font-size:24px}}
</style></head><body><main>
<header><div class="eyebrow">EXPERIMENT · 2026-10-16 · RTX 5070 Ti</div><h1>__CLAIM__</h1><p class="lead">설계한 VAE를 구현하고 실제로 역전파·학습·복원했습니다. 입력과 출력은 각각 100만 Gaussian이며 decoder는 latent와 공통 공간 정보만 읽습니다.</p><span class="badge">__STATE__</span> <span class="badge">__RENDERERSTATE__</span><p class="note">주 평가 실행: __SELECTED__ · 표와 그림은 저장된 평가 checkpoint 기준입니다.</p><ul>__RUNSTATES__</ul></header>
<div class="metrics"><div class="metric"><b>4,096 × 128</b><span>현재 latent FP32 2MiB · 모델·메타데이터 별도</span></div><div class="metric"><b>1,000,000</b><span>각 장면의 입력·출력 슬롯 수</span></div><div class="metric"><b>26dB</b><span>두 DAZ 장면 각각의 train 평균 POC 기준</span></div></div>
<section class="panel"><h2>장면 전체를 한 번 압축하고 여러 카메라에서 복원합니다</h2><svg viewBox="0 0 1100 260" role="img" aria-label="Gaussian 장면을 공간 latent로 압축하고 Gaussian 장면으로 복원하는 VAE 구조"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#526660"/></marker></defs><g fill="#edf2ed" stroke="#a6bdb2"><rect x="10" y="40" width="175" height="100" rx="10"/><rect x="230" y="40" width="175" height="100" rx="10"/><rect x="450" y="40" width="175" height="100" rx="10"/><rect x="670" y="40" width="175" height="100" rx="10"/><rect x="890" y="40" width="200" height="100" rx="10"/></g><g text-anchor="middle"><text x="97" y="75">장면 전체 입력</text><text x="97" y="103">Gaussian 100만 개</text><text x="317" y="75">Encoder</text><text x="317" y="103">셀별 집계 + 3D conv</text><text x="537" y="75">평균 μ / 분산 σ²</text><text x="537" y="103">16³ × 128 latent</text><text x="757" y="75">Decoder</text><text x="757" y="103">셀 배분 + 공유 MLP</text><text x="990" y="75">복원된 전체 장면</text><text x="990" y="103">Gaussian 100만 개</text><text x="537" y="185">학습: posterior sample · 평가: mean / sample 별도</text><text x="537" y="215">decoder에는 latent와 공통 공간 좌표만 전달 · 원본 Gaussian / encoder skip 없음</text><text x="537" y="245">복원 장면 → 전체 2K 카메라 렌더 → RGB·깊이·alpha 손실 → encoder / decoder 역전파</text></g><g stroke="#526660" stroke-width="2" marker-end="url(#arrow)"><path d="M185 90H223"/><path d="M405 90H443"/><path d="M625 90H663"/><path d="M845 90H883"/></g></svg><p class="note">16³은 공간 주소의 수입니다. 셀 내부 Gaussian 중심은 연속 좌표이며, 100만 출력이 100만 개의 독립 학습 파라미터를 뜻하지는 않습니다. SH1 색상·고정 장면 범위·공유 decoder 용량의 제한이 있습니다.</p></section>
<section class="panel"><h2>실제 측정한 복원 품질</h2><p>DAZ 점수는 원본 RGB에 대한 PSNR입니다. SH3 teacher를 SH1으로 제한한 기준 모델과 비교합니다. 합성 장면은 Gaussian teacher의 렌더를 정답으로 사용합니다.</p><div class="scroll"><table><thead><tr><th>조건·장면</th><th>학습 step</th><th>teacher train dB</th><th>VAE train dB</th><th>VAE test dB</th><th>teacher 대비 하락</th><th>평가 train/test 뷰</th><th>기준 판정</th></tr></thead><tbody>__ROWS__</tbody></table></div><p class="note">POC 26dB와 압축 품질 기준인 teacher 대비 0.5dB 이내 하락은 서로 다른 기준입니다. 두 장면 과적합으로 새 장면 일반화를 주장하지 않습니다.</p></section>
<section class="panel"><h2>학습 과정의 PSNR 변화</h2><div class="charts"><div><h3>합성 · 100만 Gaussian · 512²</h3>__SYNCHART__</div>__DAZCHART__</div><p class="note">중간 점검은 고정 train 3뷰, 최종 평가는 합성 10뷰 / DAZ 90뷰 평균입니다. 주황 점선은 26dB입니다. 실선은 apartment / synthetic_0, 점선은 street / synthetic_1입니다. 마지막 전체 뷰 평균과 앞선 3뷰 평균은 평가 범위가 다릅니다. 서로 다른 데이터·해상도의 점수를 직접 우열 비교하지 않습니다.</p></section>
<section class="panel"><h2>기존 손실의 정체와 기하 손실 보강 실험을 분리합니다</h2><div class="scroll"><table><thead><tr><th>조건</th><th>기존 DAZ scratch</th><th>기하 손실 보강 scratch</th></tr></thead><tbody><tr><td>깊이 손실</td><td>0.1 × 깊이 MAE / 장면 대각선</td><td>0.1 × 깊이 MAE / 셀 대각선<br><b>기존 대비 16배</b></td></tr><tr><td>Gaussian 크기 손실</td><td>없음</td><td>0.02 × mean(ReLU(log(s / (0.02 × 셀 한 변)))²)</td></tr><tr><td>그 외 조건</td><td colspan="2">새 초기화 · 두 장면 공유 VAE · 16³×128 latent · 100만 Gaussian · 2048×1152 전체 영상 · lr 1e-4</td></tr></tbody></table></div><p>관찰: 기존 손실 400-step apartment에서 scale 중앙값은 0.377m였습니다. 큰 Gaussian이 영상을 덮고 RGB 점수가 정체하는 현상이 보였습니다. 깊이 정규화가 크고 scale 제약이 없는 구성이 원인이라는 해석을 시험합니다.</p><p class="note">크기 벌점은 부드러운 손실이며 scale을 강제로 자르지 않습니다. 깊이와 크기 손실을 함께 바꾸므로, 효과가 있어도 두 변경의 기여도를 개별적으로 확정할 수 없습니다. 미달 결과만으로 latent 표현 용량이 부족하다고 단정하지 않습니다. <a href="__PROBE__">400-step 진단 원본</a></p></section>
<section class="panel"><h2>DAZ에서는 장면 구조의 복원이 미달했습니다</h2><p>최종 기하 보강 실험의 대표 train/test 이미지 모두 큰 색면과 흐린 경계 수준입니다. 사람·가구·문과 세부 배경을 식별하기 어려워, PSNR 미달과 함께 시각적 복원 실패도 확인했습니다. 이미지를 누르면 원본 2048×1152로 열립니다. frame 0000은 train, 0005는 test입니다.</p>__IMAGES____BASELINEIMAGES__</section>
<section class="panel"><h2>합성 장면에서는 구조와 색상의 복원이 학습됐습니다</h2>__SYNIMAGES__<p class="note">벽·바닥·구로 구성한 단순한 두 장면입니다. 세부 경계와 점 단위 패턴의 손실이 남으며, 이 결과만으로 실제 장면 압축 성능을 보장하지 않습니다.</p></section>
<section class="panel"><h2>posterior sample과 latent 의존성을 별도로 확인합니다</h2><p>sample 평가는 장면당 train 3뷰와 test 3뷰에서 한 번 샘플링한 결과입니다. 아래 mean 값도 같은 시점만 골라 비교하며, 전체 90/10뷰 점수와 섞지 않습니다.</p>__SAMPLETABLE__<h3>저장한 latent를 다시 읽고 0으로 바꿔 보는 검사</h3>__DEPENDENCE__<p class="note">장면당 대표 train 3뷰·test 3뷰에서 저장 latent 복원을 재렌더링합니다. latent를 0으로 바꿨을 때의 출력 차이는 의존성의 근거이며, 충분한 장면 정보나 좋은 복원 품질을 보장하지 않습니다. 모든 90/10뷰의 평가 행·요약값·PNG 크기 검사와 대표 뷰 재렌더링의 범위를 구분합니다.</p></section>
<section class="panel"><h2>공간 범위의 이상점은 영상 기여를 검증한 뒤 처리했습니다</h2><p>기존 MCMC teacher에는 수백 m~수 km 떨어진 Gaussian이 있어 원본 min/max로는 대부분의 장면이 소수 셀에 몰렸습니다. train 점군 범위를 확대하면서 모든 train 90뷰에서 원래 SH1 렌더를 보존하는 범위를 선택하고, test 10뷰도 별도로 감사했습니다.</p><div class="scroll"><table><thead><tr><th>장면</th><th>투명화한 이상점</th><th>선택한 공간 한 변</th><th>전체 100뷰 최대 RGB MAE</th><th>전체 100뷰 최대 PSNR 하락</th></tr></thead><tbody>__AUDITS__</tbody></table></div><p class="note">원본 PLY는 변경하지 않았고 이상점은 alpha=0인 자리표시자로 대체하여 100만 슬롯을 유지했습니다. 이 AABB는 codec 평가용입니다. 입력 영상만으로 전체 공간을 추정한 실험은 아닙니다.</p></section>
<section class="panel"><h2>실패와 실행 조건도 결과에 포함합니다</h2><div class="warning">합성 사전학습 가중치를 바로 DAZ에 이전한 초기 실행은 렌더링 교차 목록의 CUDA OOM으로 종료됐습니다. 이전 가능성이나 품질을 판정할 완료 결과는 없습니다. DAZ scratch에서도 초기 renderer가 OOM을 일으켜, 전체 카메라 투영을 유지한 채 합성 작업 공간을 분할하고 체크포인트에서 재개했습니다. 현재 상태와 과거 실패 로그를 구분합니다.</div><p>렌더 분할은 전체 영상을 재조립한 뒤 2K 손실을 계산합니다. 카메라 시야각이나 학습 픽셀을 바꾸지 않습니다. __RENDERERTEXT__ 가용 VRAM에 따라 분할 여부를 정하며 고정 12GB 상한을 두지 않습니다.</p><div class="scroll"><table><thead><tr><th>실행</th><th>device peak MiB</th><th>torch allocated peak MiB</th><th>torch reserved peak MiB</th><th>기록된 경과시간</th></tr></thead><tbody>__EXECUTIONROWS__</tbody></table></div><p class="note">경과시간은 status.json 기록이며 평가를 포함합니다. 기존 scratch는 재개 이후 기록 구간으로 전체 실행 시간과 다릅니다. PowerShell wrapper 반환코드 1과 Python 본체 종료코드 미확인은 완료 산출물 감사와 별도로 기록했습니다.</p><details><summary>실행별 메모리 원본</summary><pre>__MEMORY__</pre></details><p class="note">실행별 메모리를 분리해 표시합니다. device 피크에는 다른 프로세스와 CUDA 캐시가 포함됩니다. 기존 scratch의 약 15.8GB device 피크는 OOM·재개 이력이 누적된 값이며, 현재 프로세스 torch 피크와 같은 실행 구간의 값이 아닐 수 있습니다. stabilized는 별도 실행의 측정입니다. 재개 전 OOM 기록은 error.json에 남습니다.</p><details><summary>산출물 검증 상세</summary><pre>__VERIFY__</pre></details></section>
<section class="panel"><h2>이번 검증이 다루는 범위</h2><ul><li>전체 Gaussian 집합을 입력하는 VAE의 실제 학습과 DAZ 두 장면 압축 복원.</li><li>posterior mean/sample 평가, 고정 공간 주소, 예측 개수 배분, latent만 저장했다가 복원하는 경로.</li><li>미검증: DA3 초기 Gaussian 혼합, Flow 학습, 미관측 영역 정답 복원, 새로운 장면 일반화, 최종 80GB 머신.</li></ul><h3>재현 가능한 근거</h3><ul>__SOURCES__</ul></section>
<footer>원시 실험: experiments/feed_forward_vae_train_20261016 · 독립 구현: src/feed_forward_vae<p>Chrome 표시·화면 검수는 미완료입니다. 공식 Computer Use가 현재 브라우저 URL을 정책 검사에 충분한 신뢰도로 확인하지 못해 중단됐습니다. HTML의 로컬 링크·이미지 경로·태그·원본 수치는 CPU 검사로 확인합니다.</p></footer></main></body></html>'''
    replacements = {'CLAIM': claim, 'STATE': '학습·전체 평가·재로드 감사 완료' if complete else '중간 결과 · 최종 판정 전',
                    'ROWS': ''.join(rows), 'SYNCHART': chart(RUNS/'synthetic_baseline', synthetic['summary']),
                    'DAZCHART': daz_charts, 'IMAGES': images, 'BASELINEIMAGES': baseline_images,
                    'SYNIMAGES': syn_images, 'AUDITS': ''.join(audits), 'MEMORY': html.escape(json.dumps(memory, indent=2)),
                    'VERIFY': verification_text, 'SOURCES': sources, 'SELECTED': selected,
                    'RUNSTATES': run_states, 'PROBE': link(RUNS/'decoder_probe_400.json'),
                    'SAMPLETABLE': sample_table, 'DEPENDENCE': dependence,
                    'RENDERERTEXT': renderer_text, 'EXECUTIONROWS': ''.join(execution_rows),
                    'RENDERERSTATE': 'renderer strict 검사 통과' if renderer_ok else ('renderer strict 검사 미통과' if renderer else 'renderer 검사 대기')}
    for key, value in replacements.items():
        document = document.replace('__'+key+'__', value)
    DEST.write_text(document, encoding='utf-8')
    print(DEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daz-run', choices=('daz_scratch', 'daz_stabilized'))
    main(parser.parse_args().daz_run)
