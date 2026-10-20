"""Regenerate the DAZ 30 dB experiment report without mixing evaluation scopes."""
from datetime import datetime
import html
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'experiments/feed_forward_vae_30db_20261016'
BASE = ROOT/'experiments/feed_forward_vae_train_20261016/daz_stabilized'
DEST = ROOT/'reports/feed-forward-vae-30db-20261016.html'
SCENES = ('apartment', 'street')
COLORS = ('#007f78', '#bd4a2e', '#7351a4', '#1768a0', '#857011', '#c04378', '#387c4f', '#71717a', '#ad6523', '#4d6d89', '#8b4f25')


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def url(path):
    return html.escape(os.path.relpath(path, DEST.parent).replace('\\', '/'), quote=True)


def source(path, label):
    return f'<a href="{url(path)}">{html.escape(label)}</a>' if path.exists() else ''


def records(folder):
    values = [(read(p), p) for p in folder.glob('metrics*.json') if '_sample' not in p.stem]
    return sorted(((m, p) for m, p in values if 'per_view' in m and not m.get('posterior_sampled')),
                  key=lambda pair: pair[0]['step'])


def last_log(folder):
    path = folder/'train.jsonl'
    if path.exists():
        for line in reversed(path.read_text(encoding='utf-8').splitlines()):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue  # A running process may still be writing the last line.
    return {}


def mean_for(metrics, scene, split, frames, key='psnr_gt'):
    rows = [r for r in metrics.get('per_view', [])
            if r['scene'] == scene and r['split'] == split and r['frame'] in frames]
    if len(rows) != len(frames) or {r['frame'] for r in rows} != set(frames):
        return None
    values = [r[key] for r in rows]
    return sum(values)/len(values) if all(math.isfinite(v) for v in values) else None


def number(value):
    return '—' if value is None else f'{value:.3f}'


def grid_label(architecture):
    grid = architecture.get('grid', [])
    if not grid:
        return '—'
    return f'{grid[0]}³' if len(set(grid)) == 1 else '×'.join(map(str, grid))


def full_evaluation(metrics, frames):
    return (metrics.get('full_evaluation') is True
            and len(metrics.get('per_view', [])) == 200
            and all(mean_for(metrics, s, sp, frames[s][sp]) is not None
                    for s in SCENES for sp in ('train', 'test')))


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>'
            + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')


def address_diagram():
    parts = ['<svg viewBox="0 0 1000 210" role="img" aria-label="같은 AABB의 균등 셀과 중앙이 촘촘한 셀 배치">']
    for power, left, title in ((1, 30, 'p=1 · 균등 배치'), (2, 550, 'p=2 · 중앙 촘촘 배치')):
        parts.append(f'<text x="{left+210}" y="28" text-anchor="middle">{title}</text>'
                     f'<rect x="{left}" y="55" width="420" height="75" fill="#f0f5f4" stroke="#9caeac"/>'
                     f'<rect x="{left+168}" y="55" width="84" height="75" fill="#d6ece5"/>')
        for i in range(33):
            t = 2*i/32-1
            edge = .5 + .5*math.copysign(abs(t)**power, t)
            x = left+420*edge
            parts.append(f'<path d="M{x:.3f} 55V130" stroke="#39786d" stroke-width="1"/>')
        parts.append(f'<text x="{left}" y="154">AABB 0</text><text x="{left+210}" y="154" text-anchor="middle">중앙</text>'
                     f'<text x="{left+420}" y="154" text-anchor="end">AABB 1</text>')
    parts.append('<text x="500" y="191" text-anchor="middle">같은 물리 범위의 32셀 단면 · 각 축에 동일한 고정 좌표 함수를 적용</text></svg>')
    return ''.join(parts)


def plane_diagram():
    points = ''.join(f'<circle cx="{40+(i*47)%230}" cy="{59+(i*29)%88}" r="3" fill="#39786d"/>' for i in range(28))
    return ('<svg viewBox="0 0 1000 190" role="img" aria-label="부피 query를 얇은 표면으로 매핑하는 위치 함수의 개념도">'
            '<rect x="20" y="45" width="270" height="115" fill="#f0f5f4" stroke="#9caeac"/>' + points
            + '<text x="155" y="25" text-anchor="middle">q: 셀 내부에 퍼진 query</text>'
            '<text x="500" y="75" text-anchor="middle">local = σ(a · logit(q) + raw)</text>'
            '<text x="500" y="103" text-anchor="middle">a: 1 → 0 · 기존 위치 기준을 점진 제거</text>'
            '<path d="M330 125H660" stroke="#657680"/><text x="660" y="130">→</text>'
            '<rect x="710" y="45" width="270" height="115" fill="#f0f5f4" stroke="#9caeac"/>'
            '<path d="M730 105H960" stroke="#bd4a2e" stroke-width="4"/>'
            '<text x="845" y="25" text-anchor="middle">회귀 목표: 얇은 평면</text>'
            '<text x="500" y="184" text-anchor="middle">개념도 · 측정된 DAZ 복원 결과가 아닙니다</text></svg>')


def trend(runs, baseline, fixed, scene, split):
    end = max([m['step'] for run in runs for m, _ in run['records']] + [1])
    parts = ['<svg viewBox="0 0 680 285" role="img" aria-label="동일 3뷰 GT 평균 PSNR 추이">']
    y = lambda value: 235-value/40*200
    for value in (0, 10, 20, 30, 40):
        color = '#bd4a2e' if value == 30 else '#dde3e5'
        parts.append(f'<path d="M50 {y(value)}H650" stroke="{color}" stroke-dasharray="4 4"/>'
                     f'<text x="40" y="{y(value)+4}" text-anchor="end">{value}</text>')
    reference = mean_for(baseline, scene, split, fixed[scene][split])
    parts.append(f'<path d="M50 {y(reference)}H650" stroke="#636d77" stroke-dasharray="9 5"/>'
                 f'<text x="650" y="{y(reference)-7}" text-anchor="end">기존 동일 3뷰 {reference:.2f}</text>')
    for i, run in enumerate(runs):
        points = [(m['step'], mean_for(m, scene, split, fixed[scene][split])) for m, _ in run['records']]
        points = [(step, value) for step, value in points if value is not None]
        color = COLORS[i % len(COLORS)]
        coords = ' '.join(f'{50+step/end*600:.1f},{y(value):.1f}' for step, value in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for step, value in points:
            label = html.escape(f'{run["name"]}: step {step}, {value:.3f} dB')
            parts.append(f'<circle cx="{50+step/end*600:.1f}" cy="{y(value):.1f}" r="3" fill="{color}"><title>{label}</title></circle>')
    parts.append(f'<text x="12" y="18">dB</text><text x="50" y="262">0</text>'
                 f'<text x="650" y="262" text-anchor="end">{end:,} · 기록 step</text></svg>')
    return f'<div><h3>{scene} · {split} 3뷰</h3>'+''.join(parts)+'</div>'


def images(folder, metrics, fixed):
    directory = folder/f'eval_{metrics["step"]:06d}'
    blocks = []
    for scene in SCENES:
        for split in ('train', 'test'):
            frame = fixed[scene][split][0]
            figures = []
            for kind, label in (('gt', 'GT'), ('teacher', 'SH1 teacher'), ('prediction', 'VAE 복원')):
                path = directory/f'{scene}_{frame}_{kind}.png'
                if path.exists():
                    figures.append(f'<figure><a href="{url(path)}" target="_blank"><img src="{url(path)}" '
                                   f'alt="{scene} {split} {frame} {label}" loading="lazy" width="2048" height="1152"></a>'
                                   f'<figcaption>{label} · 2048×1152</figcaption></figure>')
            blocks.append(f'<h3>{scene} · {split} {frame} · 평가 step {metrics["step"]:,}</h3>'
                          + ('<div class="images">'+''.join(figures)+'</div>' if figures else '<p>이미지 기록 대기</p>'))
    return ''.join(blocks)


def validate_links(document):
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.paths = set()
            self.images = set()

        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ('href', 'src') and value and not value.startswith('#'):
                    path = (DEST.parent/unquote(value)).resolve()
                    self.paths.add(path)
                    if tag == 'img' and key == 'src':
                        self.images.add(path)

    parser = Links()
    parser.feed(document)
    missing = [str(p) for p in parser.paths if not p.exists()]
    assert not missing, f'Missing report paths: {missing}'
    for path in parser.images:
        with path.open('rb') as stream:
            header = stream.read(24)
        assert header[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', header[16:24]) == (2048, 1152), path
    return len(parser.paths)


def main():
    baseline_path = BASE/'metrics_002000.json'
    baseline = read(baseline_path)
    frames = {scene: {split: [r['frame'] for r in baseline['per_view']
                             if r['scene'] == scene and r['split'] == split]
                      for split in ('train', 'test')} for scene in SCENES}
    assert all(len(frames[s]['train']) == 90 and len(frames[s]['test']) == 10
               and not set(frames[s]['train']) & set(frames[s]['test']) for s in SCENES)
    assert full_evaluation(baseline, frames)
    fixed = {s: {sp: ids[:3] for sp, ids in splits.items()} for s, splits in frames.items()}
    runs = [{'name': d.name, 'path': d, 'records': records(d), 'status': read(d/'status.json'),
             'config': read(d/'config.json'), 'log': last_log(d)}
            for d in sorted(RUNS.iterdir()) if d.is_dir() and (d/'config.json').exists()] if RUNS.exists() else []
    shared_path = RUNS/'shared_device_intervals.json'
    shared_runs = {name for interval in read(shared_path) for name in interval.get('runs', [])}
    cache_path = RUNS/'cache_audit/comparison.json'
    cache = read(cache_path)
    cache_note = ''
    if cache:
        cache_note = (f'<p class="muted">캐시 유지 진단은 실제 학습 12 step 중 초반 2 step을 뺀 평균이 '
                      f'{cache["timing"]["control"]["mean_wall_seconds"]:.4f} → '
                      f'{cache["timing"]["retained"]["mean_wall_seconds"]:.4f} s/step로 '
                      f'{-cache["mean_time_reduction_percent"]:.1f}% 느렸고, 동일 RNG·카메라에도 bit-exact하지 않았으며 '
                      '동시 GPU 사용 조건이므로 기존 설정을 유지합니다. ' + source(cache_path, '캐시 진단 원자료') + '</p>')
    baseline_rows, full_rows, recent_rows, state_rows = [], [], [], []
    statuses = {'running': '학습 중이라는 기록', 'checkpointed': '중간 checkpoint 저장',
                'complete': '예정 step 종료 · 품질 판정 별도', 'failed': '오류 종료 기록',
                'intentionally_stopped': '중단 기록',
                'interrupted_for_loss_correction': '손실 수정 위해 중단 · checkpoint 보존',
                'stopped_for_capacity_pilot': '용량 확장 실험 전환 위해 중단',
                'stopped_for_anchor_training': 'anchor 학습 집중 위해 중단 · checkpoint 보존'}
    for scene in SCENES:
        for split in ('train', 'test'):
            baseline_rows.append([scene, f'{split} {len(frames[scene][split])}뷰',
                                  number(mean_for(baseline, scene, split, frames[scene][split], 'teacher_psnr_gt')),
                                  number(mean_for(baseline, scene, split, frames[scene][split]))])
    for run in runs:
        folder, status, log = run['path'], run['status'], run['log']
        args = run['config'].get('arguments', {})
        architecture = run['config'].get('architecture', {})
        anchor_steps = run['config'].get('position_anchor_schedule', {}).get('steps', args.get('position_anchor_steps', 0))
        anchor_text = f'a 감쇠: {anchor_steps:,} step' if architecture.get('anneal_position_anchor') else 'a=1 고정'
        logged_anchor = status.get('position_anchor', log.get('position_anchor'))
        if logged_anchor is not None:
            anchor_text += f'<br>학습 로그 a={logged_anchor:.4f}'
        memory = status.get('memory', log.get('memory', {}))
        device_peak = memory.get('device_peak_used_mib')
        torch_peak = memory.get('torch_peak_allocated_mib')
        memory_text = f'장치 전체 {device_peak:,.0f} MiB' if device_peak is not None else '장치 전체 —'
        memory_text += f'<br>PyTorch 할당 {torch_peak:,.0f} MiB' if torch_peak is not None else '<br>PyTorch 할당 —'
        if run['name'] in shared_runs:
            memory_text += '<br><b>동시 실행 구간 있음</b>'
        bootstrap_path = run['config'].get('bootstrap_provenance_file')
        bootstrap = read(Path(bootstrap_path)) if bootstrap_path else {}
        pretrained = args.get('pretrained') or bootstrap.get('source')
        start = '무작위 초기화' if args else '설정 대기'
        if pretrained:
            path = Path(pretrained)
            path = path if path.is_absolute() else ROOT/path
            label = f'{path.parent.name}/{path.name}'
            start = source(path, label) or html.escape(label)
        if bootstrap:
            optimizer = '기존 AdamW 보존 + 신규 projection' if architecture.get('asinh_covariance_features') else 'fresh AdamW'
            start += f'<br>step {bootstrap["global_step"]:,} 유지 · {optimizer}'
        snapshots = sorted(p for p in folder.glob('code_resume_*') if p.is_dir())
        snapshot = snapshots[-1] if snapshots else folder/'code'
        step = str(status.get('step', log.get('step', '—')))
        if status.get('status') == 'interrupted_for_loss_correction':
            step += f'<br>보존 step · 마지막 로그 {status.get("last_logged_step", "—")}'
        if status.get('preserved_checkpoint'):
            step = f'마지막 로그 {step}<br>보존: '+source(folder/status['preserved_checkpoint'], status['preserved_checkpoint'])
        if bootstrap:
            target_step = bootstrap.get('pilot_stop_after', bootstrap.get('final_step'))
            step += f'<br>pilot 목표 {target_step:,} (+{target_step-bootstrap["global_step"]})'
        label = html.escape(run['name']) + ('<br>asinh encoder pilot' if architecture.get('asinh_covariance_features')
                                           else '<br>해상도 pilot' if bootstrap else '')
        state_text = statuses.get(status.get('status'), '초기 평가 기록 · pilot 상태 대기' if bootstrap else '설정·평가 기록 대기')
        if bootstrap and status.get('status') == 'checkpointed' and status.get('step') == bootstrap.get('pilot_stop_after'):
            state_text = 'pilot 종료 · checkpoint 보존 · 품질 판정 별도'
        state_rows.append([label, state_text,
                           step,
                           memory_text,
                           f'{grid_label(architecture)} × {architecture.get("channels", "—")}<br>'
                           + (f'Decoder {"FP32" if args.get("fp32_decoder") else "기본"}<br>기하 가중치 {args.get("geometry_weight", 0):g}'
                              f'<br>query 폭 {architecture.get("query_width", "—")}'
                              f'<br>셀당 최소 배정 {architecture.get("min_per_cell", 4)}'
                              f'<br>빈셀 기하 제외: {"켬" if args.get("mask_empty_geometry") else "끔"}'
                              f'<br>표본 transport 가중치 {args.get("transport_weight", 0):g}'
                              f'<br>Encoder asinh 보조: {"켬" if architecture.get("asinh_covariance_features") else "끔"}'
                              f'<br>공간 배치 지수 p={args.get("grid_power", 1)}<br>{anchor_text}' if args else '설정 대기'),
                           start,
                           ' · '.join(filter(None, [source(folder/'config.json', '설정'), source(folder/'status.json', '상태'),
                                                   source(folder/'train.jsonl', '학습 로그'), source(folder/'latest.pt', 'checkpoint'),
                                                   source(snapshot/'geometry.py', '기하 코드 snapshot')]))])
        if run['records']:
            metrics, path = run['records'][-1]
            for scene in SCENES:
                recent_rows.append([html.escape(run['name']), scene, str(metrics['step']),
                                    number(metrics.get('position_anchor')),
                                    number(mean_for(metrics, scene, 'train', fixed[scene]['train'])),
                                    number(mean_for(metrics, scene, 'test', fixed[scene]['test'])), source(path, '원시 지표')])
        full = [(m, p) for m, p in run['records'] if full_evaluation(m, frames)]
        if full:
            metrics, path = full[-1]
            for scene in SCENES:
                train = mean_for(metrics, scene, 'train', frames[scene]['train'])
                test = mean_for(metrics, scene, 'test', frames[scene]['test'])
                full_rows.append([html.escape(run['name']), scene, str(metrics['step']), number(metrics.get('position_anchor')),
                                  number(train), number(test),
                                  '30 dB 수치 충족 · 재검증 필요' if min(train, test) >= 30 else '30 dB 미달', source(path, '원시 지표')])
    snapshot = RUNS/'grid32_power2_anchor/full_audit_001200'
    snapshot_metrics = read(snapshot/'metrics_001200.json')
    completion = read(snapshot/'completion_audit.json')
    verification = read(snapshot/'verification.json')
    snapshot_section = ''
    if snapshot_metrics and completion and verification:
        assert full_evaluation(snapshot_metrics, frames)
        assert snapshot_metrics['step'] == verification['step'] == completion['checkpoint_step'] == 1200
        snapshot_rows = []
        for scene in SCENES:
            checks = verification['scenes'][scene]
            snapshot_rows.append([scene,
                                  number(mean_for(snapshot_metrics, scene, 'train', frames[scene]['train'])),
                                  number(mean_for(snapshot_metrics, scene, 'test', frames[scene]['test'])),
                                  f'{checks["metric_rows_and_saved_image_dimensions_audited"]}행 · 2048×1152',
                                  f'{str(checks["psnr_30_train_gate"]).lower()} / {str(checks["psnr_30_test_gate"]).lower()}'])
        snapshot_section = (f'<section><h2>anchor 1200 전체 90/10 snapshot · artifact 검증</h2>'
                            f'<p>불변 checkpoint 1200 · a={snapshot_metrics["position_anchor"]:.3f} · posterior mean. '
                            '별도 감사 폴더의 전체 평가이며 아래 고정 3뷰 추이에 합치지 않습니다.</p>'
                            + table(['장면', 'train 90뷰 · GT dB', 'test 10뷰 · GT dB', '지표·이미지 검증',
                                     '30 dB gate · train / test'], snapshot_rows)
                            + f'<p><code>artifact_checks_passed={str(verification["artifact_checks_passed"]).lower()}</code>: '
                            f'{completion["full_metric_rows"]}행과 2K 이미지 {completion["prediction_images_2048x1152"]}장을 검증했습니다. '
                            f'저장 latent만으로 장면당 train 3 + test 3뷰, 총 {completion["independent_latent_rerender_views"]}뷰를 '
                            f'독립 재렌더한 최대 PSNR 오차는 {completion["max_rerender_psnr_difference_db"]:.8f} dB입니다.</p>'
                            f'<p><code>quality_30db_all_scenes_train_test={str(completion["quality_30db_all_scenes_train_test"]).lower()}</code> '
                            '· artifact 유효성과 품질 달성은 별도 판정입니다. 두 장면 모두 아직 30 dB 미달입니다.</p>'
                            + '<p class="muted">' + ' · '.join(source(snapshot/name, label) for name, label in
                                [('metrics_001200.json', '전체 200뷰 지표'), ('completion_audit.json', '감사 요약·SHA·메모리'),
                                 ('verification.json', 'latent 재로드 검증')]) + '</p></section>')
    final_folder = RUNS/'grid32_power2_anchor'
    final_path = final_folder/'final_audit_006000/completion_audit.json'
    final_audit = read(final_path)
    final_section = ''
    if final_audit:
        final_verification = read(final_folder/'verification.json')
        assert final_audit['checkpoint_step'] == final_verification['step'] == 6000
        assert final_audit['checkpoint_sha256'] == final_verification['checkpoint_sha256']
        marker = final_audit['process_marker']
        rows = [[r['scene'], r['split']+' 동일 3뷰', number(r['posterior_mean_psnr_gt']),
                 number(r['posterior_sample_psnr_gt']), f'{r["sample_minus_mean_db"]:+.5f}']
                for r in final_audit['mean_vs_sample_matched_fixed3']]
        sharing = ', '.join(map(str, marker['other_python_gpu_pids_observed'])) or '없음'
        final_section = (f'<section><h2>anchor 6000 최종 artifact 검증 · 품질 판정 별도</h2>'
                         f'<p>정상 종료 기록·전체 200행·학습 PID 종료 후 검증했습니다. a=0, '
                         f'<code>artifact_checks_passed={str(final_audit["artifact_checks_passed"]).lower()}</code>, '
                         f'<code>quality_30db_all_scenes_train_test={str(final_audit["quality_30db_all_scenes_train_test"]).lower()}</code>.</p>'
                         '<p>전체 200개 2K PNG와 latent 단독 계약(z·공통 AABB·출력 수)을 확인했습니다. '
                         f'독립 재렌더 12뷰의 최대 PSNR 오차 {final_audit["max_rerender_psnr_difference_db"]:.8f} dB, '
                         'checkpoint·원시 지표·학습 로그는 검증 전후 SHA가 일치합니다.</p>'
                         '<details><summary>Posterior mean / sample · 동일 3뷰 수치 검사</summary>'
                         '<p class="muted">sample은 장면별 3 train + 3 test뷰만 평가했습니다. 아래 mean도 같은 프레임만 추출하며 전체 90/10뷰 평균과 섞지 않습니다.</p>'
                         + table(['장면', '범위', 'mean · GT dB', 'sample · GT dB', 'sample − mean · dB'], rows)
                         + f'</details><p class="muted">검증 PID {marker["pid"]}: PyTorch 할당 피크 '
                         f'{marker["torch_peak_allocated_mib"]:,.1f} MiB, 장치 전체 관측 피크 '
                         f'{marker["observed_device_peak_used_mib"]:,.0f} MiB; 다른 Python GPU PID 관측: {sharing}. '
                         'WDDM 장치 전체 값에는 데스크톱·다른 GPU 프로세스 사용량이 포함됩니다.</p>'
                         + '<p class="muted">' + ' · '.join([source(final_path, '최종 감사·SHA·mean/sample'),
                           source(final_folder/'verification.json', 'latent 독립 검증'),
                           source(final_folder/'final_audit_006000/verify_end.json', '검증 종료·메모리 기록')]) + '</p></section>')
    grid_folder = RUNS/'grid48_power2_min1'
    grid_provenance = read(grid_folder/'bootstrap_provenance.json')
    grid_section = ''
    if grid_provenance:
        source_metrics = read(RUNS/'grid32_power2_anchor/metrics_006000.json')
        grid_metrics = {step: read(grid_folder/f'metrics_{step:06d}.json') for step in (6000, 6200, 6400)}
        rows = [[s, sp+' 동일 3뷰', number(mean_for(source_metrics, s, sp, fixed[s][sp]))]
                + [number(mean_for(grid_metrics[step], s, sp, fixed[s][sp])) for step in (6000, 6200, 6400)]
                for s in SCENES for sp in ('train', 'test')]
        grid_section = ('<section><h2>grid48 min1 pilot · 동일 3뷰 비교</h2>'
                        '<p>원본 grid32 전체 200행 중 아래와 같은 3프레임만 추출했습니다. '
                        '기록 step 6000은 grid48 초기 출력, 6200/6400은 추가 200/400 step이며 pilot 목표는 6400입니다.</p>'
                        + table(['장면', '범위', 'grid32 / 6000 · dB', 'grid48 초기 / 6000 · dB',
                                 'grid48 / 6200 · dB', 'grid48 / 6400 · dB'], rows)
                        + '<p class="muted">32³→48³, 셀당 최소 배정 4→1, fresh AdamW, 입력 통계·셀 주소가 함께 바뀌며 함수 보존 이전이 아닙니다. '
                        '기하·depth·scale 손실 기준도 extent/32→extent/48로 바뀌므로 grid 용량만의 인과 비교가 아닙니다. '
                        '출력 100만·2K 계약을 유지하는 pilot이며, 이 표는 전체 90/10뷰 평가나 독립 latent 재렌더 검증이 아닙니다.</p>'
                        + '<p class="muted">' + ' · '.join(filter(None, [source(grid_folder/'bootstrap_provenance.json', '이전 근거·변경 조건'),
                          source(grid_folder/'read_only_audit/comparison.json', 'CPU·파일 감사·동일 프레임 비교'),
                          source(grid_folder/'metrics_006000.json', '초기 지표'), source(grid_folder/'metrics_006200.json', '200 step 지표'),
                          source(grid_folder/'metrics_006400.json', '400 step 지표')])) + '</p></section>')
    covariance_folder = RUNS/'covariance_paired'
    covariance_path = covariance_folder/'read_only_audit/comparison.json'
    covariance = read(covariance_path)
    covariance_section = ''
    if covariance.get('status') == 'complete':
        rows = [[r['scene'], r['split']+(' 90뷰' if r['split'] == 'train' else ' 10뷰'),
                 number(r['source_6000']), number(r['control_002']), number(r['candidate_020']),
                 f'{r["candidate_minus_control"]:+.3f}'] for r in covariance['full_comparison']]
        distributions = [[r['run'], r['scene'], r['split'], str(r['views']), number(r['minimum']),
                          number(r['q10']), number(r['median']), number(r['q90']), number(r['maximum'])]
                         for r in covariance['per_view_distribution']]
        samples = [[r['arm'], r['scene'], r['split']+' 동일 3뷰', number(r['mean']), number(r['sample']),
                    f'{r["sample_minus_mean"]:+.5f}'] for r in covariance['mean_sample_matched_frames']]
        gates = ' · '.join(f'{name}: {str(covariance["quality_30db"][name]).lower()}'
                           for name in ('control_002', 'candidate_020'))
        covariance_deltas = [r['candidate_minus_control'] for r in covariance['full_comparison']]
        covariance_outcome = (f'이번 candidate는 네 구간 모두 control보다 '
                              f'{-max(covariance_deltas):.3f}–{-min(covariance_deltas):.3f} dB 낮았습니다. '
                              if all(value < 0 for value in covariance_deltas) else '')
        memory = ' · '.join(f'{arm}: PyTorch 할당 {item["memory"]["torch_peak_allocated_mib"]:,.1f} MiB / '
                            f'장치 전체 {item["memory"]["device_peak_used_mib"]:,.0f} MiB'
                            for arm, item in covariance['training_state_evidence'].items())
        covariance_section = ('<section><h2>Covariance 가중치 대조 · 전체 VAE 추가 400 step</h2>'
            '<p>같은 anchor 6000의 모델·AdamW 상태·RNG에서 각각 6400까지 순차 학습했습니다. '
            '출력 경로·근거 메타데이터를 제외한 설정 차이는 covariance 계수 0.02→0.2뿐입니다. '
            '기하 전체 가중치 1과 log-scale 계수 0.02, grid32·query64·a=0·100만 Gaussian·2K, '
            '전체 encoder/decoder 학습을 유지합니다.</p>'
            '<svg viewBox="0 0 1000 105" role="img" aria-label="동일 checkpoint에서 covariance 계수만 다른 두 실행">'
            '<g fill="#edf5f3" stroke="#b7d1cb"><rect x="10" y="22" width="300" height="62" rx="8"/>'
            '<rect x="440" y="8" width="550" height="38" rx="8"/><rect x="440" y="62" width="550" height="38" rx="8"/></g>'
            '<g text-anchor="middle"><text x="160" y="48">source 6000 · 모델 / AdamW / RNG</text>'
            '<text x="160" y="70">같은 상태 두 벌</text><text x="715" y="33">control 0.02 · +400 → 전체 200뷰</text>'
            '<text x="715" y="87">candidate 0.2 · +400 → 전체 200뷰</text></g>'
            '<path d="M310 53H370V27H440M370 53V81H440" fill="none" stroke="#657680"/></svg>'
            + table(['장면', '범위', 'source 6000 · dB', 'control 0.02 · dB', 'candidate 0.2 · dB',
                     'candidate − control · dB'], rows)
            + f'<p>전체 200행을 다시 집계한 posterior mean입니다. {covariance_outcome}각 실행의 30 dB 품질 gate: <code>{gates}</code>. '
            '한 출발점·한 seed·400 step 비교이며 반복 실험이나 장기 수렴 결과는 아닙니다. '
            'CUDA 렌더 미분의 비결정성도 남습니다. 파일 감사는 새 두 arm의 독립 latent 재렌더 검증을 포함하지 않습니다.</p>'
            f'<p class="muted">실행 담당 감사에서 저장된 카메라 로그 {covariance["pair_evidence"]["logged_camera_count"]}개와 '
            '최종 Python·CPU·CUDA RNG가 각각 일치했습니다. 400개 카메라를 모두 직접 관측한 검사는 아닙니다. '
            '실제 학습 코드 SHA는 같고, 학습에서 import하지 않는 report_30db.py의 SHA만 실행 사이에 바뀌었습니다.</p>'
            f'<p class="muted">{memory}. 장치 전체 값에는 데스크톱 등 다른 GPU 사용량이 포함됩니다.</p>'
            '<details><summary>전체 per-view 분포 · 최소값과 90/10뷰 수</summary>'
            + table(['실행', '장면', 'split', '뷰', '최소 dB', 'q10', '중앙값', 'q90', '최대 dB'], distributions)
            + '</details><details><summary>sample 12뷰 · 동일 프레임 mean과 비교</summary>'
            '<p class="muted">각 arm의 sample은 장면별 train 3 + test 3뷰입니다. 전체 90/10뷰 평균과 비교하지 않습니다.</p>'
            + table(['실행', '장면', '범위', 'mean · dB', 'sample · dB', 'sample − mean · dB'], samples)
            + '</details><p class="muted">'
            + ' · '.join([source(covariance_path, 'CPU·파일 감사·분포·지표 SHA'),
                          source(covariance_folder/'read_only_audit/check_pair.py', '파일 감사 코드'),
                          source(covariance_folder/'pair_checks.json', '동일 출발점·첫 step·카메라 비교')])
            + ' · ' + ' · '.join(source(covariance_folder/arm/name, f'{arm} {label}')
                                  for arm in ('control_002', 'candidate_020')
                                  for name, label in [('completion_checks.json', '종료·optimizer·원본 보존'),
                                                      ('metrics_006400.json', '전체 mean'),
                                                      ('metrics_006400_sample.json', 'sample')]) + '</p></section>')
    asinh_folder = RUNS/'grid32_power2_asinh'
    asinh_path = asinh_folder/'read_only_audit/comparison.json'
    asinh_audit = read(asinh_path)
    asinh_section, horizon_section = '', ''
    if asinh_audit.get('status') == 'complete':
        rows = [[r['scene'], f'{r["split"]} {r["views"]}뷰', number(r['control']), number(r['asinh']),
                 f'{r["asinh_minus_control"]:+.3f}', f'{r["median_camera_delta"]:+.3f}', f'{r["improved_views"]}/{r["views"]}']
                for r in asinh_audit['full_comparison']]
        asinh_train_delta = sum(r['asinh_minus_control'] for r in asinh_audit['full_comparison'] if r['split'] == 'train')/2
        quantization_path = RUNS/'feature_ratio_audit/input_quantization.json'
        quantization = read(quantization_path)
        combined = quantization['scenes']['combined']
        quantization_rows = [[html.escape(name)]
                             + [f'{combined[kind]["features"][i]["bf16_zero_delta_to_raw_zero_fraction"]*100:.4f}%'
                                for kind in ('source_ratio', 'asinh_ratio')]
                             for i, name in enumerate(quantization['feature_names'])]
        initial_rows = [[r['scene'], f'{r["old_old_rgb_mse_max"]:.3e}', f'{r["old_new_rgb_mse_max"]:.3e}',
                         f'{r["actual_initial_rgb_mse"]:.3e}', f'{r["actual_initial_abs_psnr_delta"]:.7f}']
                        for r in asinh_audit['initial_reproduction']]
        sample_rows = [[r['run'], r['scene'], r['split']+' 동일 3뷰', number(r['mean']), number(r['sample']),
                        f'{r["sample_minus_mean"]:+.5f}'] for r in asinh_audit['mean_sample_matched_frames']]
        distribution_rows = [[r['run'], r['scene'], r['split'], str(r['views']), number(r['minimum']),
                              number(r['median']), number(r['q90'])] for r in asinh_audit['per_view_distribution']]
        asinh_section = f'''<section><h2>Asinh 보조 encoder · 동일 6400 전체 평가</h2>
<p>같은 anchor 6000에서 기존 64개 파라미터·AdamW·RNG를 보존하고 400 step을 더 학습했습니다. 보조 projection 64×3, 총 192개 가중치는 0에서 시작합니다. Decoder 입력과 100만 Gaussian·원본 2048×1152 계약은 유지합니다.</p>
<svg viewBox="0 0 1000 185" role="img" aria-label="기존 encoder 경로에 asinh 보조 projection을 더하는 구조">
<g fill="#edf5f3" stroke="#b7d1cb"><rect x="10" y="12" width="290" height="48" rx="8"/><rect x="10" y="100" width="290" height="65" rx="8"/><rect x="370" y="100" width="240" height="65" rx="8"/><rect x="680" y="12" width="310" height="65" rx="8"/></g>
<g text-anchor="middle"><text x="155" y="42">기존 특징 → Linear 64 · 보존</text><text x="155" y="126">ratio 3채널 → FP32 asinh</text><text x="155" y="150">전체 두 씬 공유 mean/std</text><text x="490" y="126">64×3 보조 projection</text><text x="490" y="150">zero init → 학습</text><text x="835" y="40">hidden에 합산 → pooling → latent</text><text x="835" y="63">기존 decoder</text></g>
<path d="M300 36H680M300 132H370M610 132H645V36" fill="none" stroke="#657680"/><text x="638" y="30">+</text></svg>
{table(['장면', '범위', 'control .02 · dB', 'asinh · dB', 'Δ 평균 dB', '카메라 Δ 중앙값', '개선 뷰'], rows)}
<p>Apartment는 소폭 상승했지만 street는 하락했습니다. 두 장면 train 평균 변화는 {asinh_train_delta:+.6f} dB로 일관된 개선이 없어 기존 control .02의 6400 checkpoint를 장기 학습 출발점으로 선택했습니다. 두 실행 모두 30 dB 품질 gate는 false입니다.</p>
<p class="muted">이 비교는 불변 <code>checkpoint_006400.pt</code>·<code>metrics_006400*.json</code>에 고정합니다. 아래 control 연장의 latest/status/config는 6400 근거로 쓰지 않습니다. 새 특징과 추가 192개 가중치가 함께 바뀐 한 seed·400 step 실험으로, BF16 정보 손실만의 인과 효과는 분리하지 못합니다.</p>
<details><summary>입력 정보 손실 진단과 보조 경로</summary>
<p>CPU 표본 20만 개에서 nonzero raw ratio가 <b>raw ratio=0과 같은 BF16 값</b>으로 표현되는 비율입니다. 수치 자체가 0이라는 뜻은 아닙니다.</p>
{table(['ratio', '기존 정규화', 'asinh 정규화 · 진단'], quantization_rows)}
<p class="muted">세 채널의 공동 고유 벡터는 {combined['source_ratio']['bf16_joint_unique_vectors']:,}→{combined['asinh_ratio']['bf16_joint_unique_vectors']:,}/200,000개였습니다. 다른 입력 채널이 남으므로 전체 공분산 정보 소실을 뜻하지 않습니다. 이 표의 표본 정규화는 진단용이며 실제 pilot은 두 씬 전체 200만 입력의 통계를 씁니다. 입력 단계의 개선은 PSNR 개선 증거가 아닙니다. {source(quantization_path, '입력 양자화 원자료')} · {source(RUNS/'feature_ratio_audit/asinh_optin/checks.json', 'CPU 옵션 계약 검사')}</p></details>
<details><summary>초기 GPU 재현성 · 최초 실패와 승인 기준</summary>
<p>최초 apartment RGB MSE 6.95e−8이 기존 1e−8 기준을 넘어 학습 전에 멈췄습니다. 이후 각 분기 3회 반복에서 old–old와 old–new 최대 오차가 같았고, 실제 첫 65,536점의 point 특징은 정확히 일치했습니다. 장면별 old–old MSE 최대의 2배와 |ΔPSNR|≤0.001 dB를 모두 만족하는 기준으로 재개했습니다.</p>
{table(['장면', 'old–old RGB MSE 최대', 'old–new 최대', '실제 초기 MSE', '|ΔPSNR| dB'], initial_rows)}
<p class="muted">첫 train 1뷰씩의 경험적 범위로, 모든 출력의 bit-exact 보장이나 통계적 신뢰구간이 아닙니다. 첫 training step 6001의 총 loss는 같고 allocation CE는 {asinh_audit['first_allocation_ce_delta']:+.3e}, FP32 1 ULP 차이가 남았습니다. {source(RUNS/'asinh_bootstrap/attempt1/bootstrap_provenance.json', '최초 실패 기록')} · {source(RUNS/'asinh_bootstrap/repeated_reproduction.json', '반복 재현 원자료')} · {source(RUNS/'asinh_bootstrap/reproduction_gate_proposal.json', '승인 기준')}</p></details>
<details><summary>분포·sample 및 CPU artifact 검사</summary>
{table(['실행', '장면', 'split', '뷰', '최소 dB', '중앙값', 'q90'], distribution_rows)}
<p class="muted">Sample 12뷰는 같은 프레임의 posterior mean과만 비교합니다.</p>
{table(['실행', '장면', '범위', 'mean dB', 'sample dB', 'sample−mean dB'], sample_rows)}
<p>기존 optimizer 64개는 step6400, 새 projection은 step400입니다. 새 weight norm {asinh_audit['projection_weight_norm']:.6f}, 기록된 gradient norm {asinh_audit['projection_grad_norm_range'][0]:.6f}–{asinh_audit['projection_grad_norm_range'][1]:.6f}로 유한·활성을 확인했습니다. 정규화 버퍼와 source/bootstrap SHA, 두 실행 424장의 2K PNG를 확인했습니다. 독립 latent 재렌더는 수행하지 않았습니다.</p></details>
<p class="muted">{source(asinh_path, 'CPU·파일 감사·고정 checkpoint SHA')} · {source(asinh_folder/'read_only_audit/check_asinh.py', '감사 코드')} · {source(asinh_folder/'completion_checks.json', '실행 종료 검사')} · {source(asinh_folder/'bootstrap_provenance.json', '초기 상태·정규화 근거')} · {source(asinh_folder/'metrics_006400.json', '전체 200뷰')} · {source(asinh_folder/'metrics_006400_sample.json', 'sample 12뷰')}</p></section>'''
        horizon_path = RUNS/'training_horizon_audit.json'
        horizon = read(horizon_path)
        control_folder = covariance_folder/'control_002'
        long_status = read(control_folder/'status.json')
        long_rows = []
        for start, end in ((6400, 8400), (8400, 10400)):
            marker_path = RUNS/f'long_training/control_{start:06d}_{end:06d}.json'
            marker = read(marker_path)
            progress = f'{statuses.get(marker.get("status"), marker.get("status", "—"))} · PID {marker.get("pid", "—")}' if marker else '예정 · 앞 구간 전체 평가·보존 검사 후 재개'
            if marker and start <= long_status.get('step', -1) <= end:
                progress += f' · 최근 기록 step {long_status["step"]:,}'
            long_rows.append([f'{start:,}→{end:,}', progress, '장면별 full train 90 / test 10 + sample 12', source(marker_path, '실행 marker')])
        long_metrics = {step: read(control_folder/f'metrics_{step:06d}.json') for step in (6400, 8400, 10400)}
        long_scores = [[s, sp+(' 90뷰' if sp == 'train' else ' 10뷰')]
                       + [number(mean_for(long_metrics[step], s, sp, frames[s][sp]))
                          if full_evaluation(long_metrics[step], frames) else '평가 대기' for step in (6400, 8400, 10400)]
                       for s in SCENES for sp in ('train', 'test')]
        delta_rows, stage_links = [], []
        interval_train = {s: [] for s in SCENES}
        for start, end in ((6400, 8400), (8400, 10400)):
            stem = RUNS/f'long_training/control_{start:06d}_{end:06d}'
            checks_path, delta_path = stem.with_suffix('.checks.json'), stem.with_suffix('.per_view_delta.json')
            checks, delta = read(checks_path), read(delta_path)
            if checks.get('status') != 'complete' or not delta.get('per_view'):
                continue
            for s in SCENES:
                for sp in ('train', 'test'):
                    values = [r['delta_vs_stage_source_db'] for r in delta['per_view'] if r['scene'] == s and r['split'] == sp]
                    mean_delta, median_delta = sum(values)/len(values), median(values)
                    delta_rows.append([f'{start:,}→{end:,}', s, f'{sp} {len(values)}뷰', f'{mean_delta:+.6f}',
                                       f'{median_delta:+.6f}', f'{sum(v > 0 for v in values)}/{len(values)}'])
                    if sp == 'train':
                        interval_train[s].append((mean_delta, median_delta))
            stage_links += [source(checks_path, f'{end} 종료·보존 {sum(v is True for v in checks["checks"].values())}/{len(checks["checks"])}'),
                            source(delta_path, f'{end} 카메라별 변화'), source(control_folder/f'checkpoint_{end:06d}.pt', f'고정 {end} checkpoint'),
                            source(control_folder/f'metrics_{end:06d}.json', f'{end} 전체 200뷰')]
        stage_summary = '<h3>각 2,000-step 구간 · 같은 카메라의 전체 평가 변화</h3>' + table(
            ['구간', '장면', '범위', 'Δ 평균 dB', '카메라 Δ 중앙값', '개선 뷰'], delta_rows)
        if all(len(interval_train[s]) == 2 for s in SCENES):
            plateau = {s: all(m < .1 and d <= .05 for m, d in interval_train[s]) for s in SCENES}
            stage_summary += ('<p>두 연속 구간의 정체 조건: '
                + ' · '.join(f'{s} {"충족" if plateau[s] else "미충족"}' for s in SCENES)
                + '. Apartment는 후반 구간에서 크게 올랐고 street의 중앙값도 두 구간 모두 +0.05 dB를 넘었습니다. '
                '이 결과로 전체 모델의 포화를 주장하지 않습니다. 두 장면 모두 30 dB 미달입니다.</p>')
        stage_summary += '<p class="muted">각 구간의 불변 checkpoint·지표와 기존 CPU·파일 검사 기록입니다. ' + ' · '.join(stage_links) + '</p>'
        stage_summary += '<p class="muted">' + source(RUNS/'long_training/control_006400_010400.summary.json', '두 구간 완료 요약·메모리') + '</p>'
        late_geometry_path = RUNS/'late_geometry_loss_audit.json'
        late_geometry = read(late_geometry_path)
        late_note = ('<p class="muted">기하 손실의 scalar 크기로 gradient 지배를 추론할 수 없습니다. '
                     '과거 free-Gaussian·decoder 진단도 geometry 가중치 1을 유지했습니다. '
                     '아래 10400→10800의 geometry 1 대 0 비교는 정체가 확정된 뒤의 실험이 아니라 손실 묶음 가설검사입니다. '
                     '0은 NN·빈셀 opacity 묶음 전체를 제거하므로 개별 log-scale/covariance 효과를 분리하지 못합니다. '
                     + source(late_geometry_path, '후기 기하 손실 가설·한계') + '</p>') if late_geometry else ''
        counterexample = horizon['fixed3_apartment_train_counterexample']
        horizon_section = f'''<section><h2>선택한 control의 장기 학습 · 6400 pair와 별도</h2>
<p>기존 .02 control을 optimizer·RNG 그대로 6400→8400→10400의 두 2,000-step 구간으로 학습했습니다. lr=1e−4, a=0, KL β=1e−4를 유지했으며 두 구간의 전체 평가와 프로세스 종료 검사가 완료됐습니다.</p>
{table(['구간', '기록 상태', '종료 평가', '근거'], long_rows)}
{table(['장면', '범위', '고정 6400 dB', '8400 dB', '10400 dB'], long_scores)}
{stage_summary}
<p>기존 6000→6400의 apartment train은 같은 고정 3뷰에서 {counterexample['delta_db']:+.3f} dB였지만 전체 90뷰에서는 {counterexample['full90_delta_db']:+.3f} dB였습니다. 장기 판단은 장면별 full train 평균과 같은 카메라 Δ 중앙값을 주로 보고 test 10뷰를 따로 표시합니다.</p>
<p class="muted">같은 장면이 두 연속 구간 모두 평균 +0.1 dB 미만·중앙값 +0.05 dB 이하이면 학습 시간만 늘리지 않습니다. 두 장면이 각 구간 모두 평균 +0.2 dB 이상·양의 중앙값이면 추가 4,000 step을 검토할 관측 근거가 됩니다. 실무 판단 기준이며 통계적 신뢰구간이나 30 dB 도달 예측이 아닙니다. Teacher의 직접 Gaussian 학습 30,000 step과 VAE의 두 장면 교대 업데이트도 직접 동등 비교할 수 없습니다. {source(horizon_path, '학습 길이 감사·선택 계획')}</p>{late_note}</section>'''
    late_pair_folder = RUNS/'late_geometry_pair'
    late_pair_path = late_pair_folder/'full200_comparison.json'
    late_pair, late_pair_checks = read(late_pair_path), read(late_pair_folder/'completion_checks.json')
    late_pair_section = ''
    wide_lead = '현재 추가 GPU 학습은 실행하지 않았으며 query 256은 준비 단계입니다.'
    if late_pair.get('status') == 'complete' and late_pair_checks.get('status') == 'complete':
        source_metrics = read(covariance_folder/'control_002/metrics_010400.json')
        pair_rows = []
        for s in SCENES:
            for sp, key in (('train', 'primary_full_train90_psnr'), ('test', 'separate_test10_psnr')):
                r = late_pair[key][s]
                pair_rows.append([s, f'{sp} {r["views"]}뷰', f'{mean_for(source_metrics, s, sp, frames[s][sp]):.6f}',
                                  f'{r["control_mean_psnr"]:.6f}', f'{r["candidate_mean_psnr"]:.6f}', f'{r["mean_delta_db"]:+.6f}',
                                  f'{r["matched_median_delta_db"]:+.6f}', f'{r["improved_views"]}/{r["views"]}'])
        memory_rows, pair_links = [], [source(late_pair_path, '전체 비교·SHA·depth/alpha'),
                                      source(late_pair_folder/'matched_view_deltas.json', '같은 200뷰 변화'),
                                      source(late_pair_folder/'completion_checks.json', '종료·artifact 검사'),
                                      source(late_pair_folder/'bootstrap_checks.json', '동일 출발 상태 검사')]
        for arm, folder, label in (('control', 'control_1', 'geometry 1'), ('candidate', 'candidate_0', 'geometry 0')):
            a, memory = late_pair['arms'][arm], late_pair['arms'][arm]['memory']
            memory_rows.append([label, f'종료 · PID {a["pid"]}', f'{a["elapsed_seconds"]:.1f}',
                                f'{memory["torch_peak_allocated_mib"]:.1f}', f'{memory["torch_peak_reserved_mib"]:.1f}',
                                f'{memory["device_peak_used_mib"]:.0f}'])
            pair_links += [source(late_pair_folder/folder/'checkpoint_010800.pt', f'{label} 고정 checkpoint'),
                           source(late_pair_folder/folder/'metrics_010800.json', f'{label} full 200'),
                           source(late_pair_folder/folder/'metrics_010800_sample.json', f'{label} sample 12')]
        pair_gallery = ''
        for s in SCENES:
            frame = frames[s]['train'][0]
            figures = []
            for folder, step, suffix, label in ((covariance_folder/'control_002', 10400, 'gt', 'GT'),
                    (covariance_folder/'control_002', 10400, 'prediction', '출발 10400'),
                    (late_pair_folder/'control_1', 10800, 'prediction', 'geometry 1 · 10800'),
                    (late_pair_folder/'candidate_0', 10800, 'prediction', 'geometry 0 · 10800')):
                path = folder/f'eval_{step:06d}/{s}_{frame}_{suffix}.png'
                figures.append(f'<figure><a href="{url(path)}" target="_blank"><img src="{url(path)}" loading="lazy" '
                               f'width="2048" height="1152" alt="{s} train {frame} · {label}"></a><figcaption>{label} · 2048×1152</figcaption></figure>')
            pair_gallery += f'<h3>{s} · train {frame}</h3><div class="images pair">' + ''.join(figures) + '</div>'
        wide_folder = RUNS/'decoder256_full_vae'
        wide_gate, wide_start = read(wide_folder/'gpu_gate.json'), read(wide_folder/'start_checks.json')
        wide_status, wide_job = read(wide_folder/'run/status.json'), read(wide_folder/'run/train_job.json')
        wide_checks = read(wide_folder/'completion_checks.json')
        wide_note = '<p>다음 검토는 geometry 1의 고정 10800을 출발점으로 query 64→256의 초기 함수 보존 warmstart를 준비하는 것입니다. 아직 새 full VAE 학습 실행이나 개선이 확인된 상태는 아닙니다.</p>'
        if wide_gate.get('status') == 'complete' and wide_start.get('checks'):
            result_path = wide_folder/'run/metrics_012800.json'
            wide_metrics = read(result_path)
            wide_complete = wide_checks.get('status') == 'complete' and full_evaluation(wide_metrics, frames)
            wide_progress = statuses.get(wide_status.get('status'), wide_status.get('status', '—'))
            wide_lead = f'Query 256은 초기 검증을 통과했고 {wide_progress}입니다(PID {wide_job["pid"]}, 목표 {wide_job["target_step"]:,}).'
            first = wide_start['first_logged_update']
            wide_memory = [[label, f'{m["torch_peak_allocated_mib"]:.2f}', f'{m["torch_peak_reserved_mib"]:.0f}',
                            f'{m["device_peak_used_mib"]:.0f}'] for label, m in
                           [('no-update backward gate', wide_gate['memory']), (f'첫 학습 step {first["step"]}', first['memory']),
                            ('12800 종료' if wide_complete else f'최근 기록 step {wide_status["step"]}',
                             wide_checks['memory'] if wide_complete else wide_status['memory'])]]
            result_note = ('12800 전체 평가 파일은 생성됐으며 종료·품질 검증은 별도입니다. ' + source(result_path, '12800 지표')) if result_path.exists() else '12800 최종 점수는 아직 없습니다.'
            wide_results = ''
            if wide_complete:
                wide_progress = '12800 전체 평가·종료 검사 완료'
                wide_lead = ('Query 256의 12800 전체 train / test는 '
                             + ', '.join(f'{s} {wide_checks["full_summary"][s]["train"]["psnr_gt"]:.3f} / '
                                         f'{wide_checks["full_summary"][s]["test"]["psnr_gt"]:.3f} dB' for s in SCENES)
                             + '로 30 dB 미달입니다. 다음 학습률 비교는 실행 전 계획입니다.')
                result_note = f'PID 종료와 CPU·파일 감사 {sum(v is True for v in wide_checks["checks"].values())}/{len(wide_checks["checks"])}항목을 통과했습니다.'
                wide_rows = [[r['scene'], f'{r["split"]} {r["views"]}뷰', f'{r["mean_psnr_gt"]-r["mean_delta"]:.6f}',
                              f'{r["mean_psnr_gt"]:.6f}', f'{r["mean_delta"]:+.6f}', f'{r["median_delta"]:+.6f}',
                              f'{r["improved_views"]}/{r["views"]}'] for r in wide_checks['source10800_delta_summary']]
                wide_results = (table(['장면', '범위', 'q64 source 10800 dB', 'q256 12800 dB', '평균 Δ dB', '같은 뷰 Δ 중앙값', '개선 뷰'], wide_rows)
                    + '<p>Apartment는 개선됐지만 street는 train·test 평균이 하락했습니다. 폭 확장과 추가 2,000 updates가 함께 바뀌어 폭 확장의 단독 효과는 분리할 수 없습니다. <b>30 dB 품질 gate는 false입니다.</b></p>'
                    + '<p class="muted">같은 전체 200뷰, 별도 sample 12뷰, 212장 2K PNG·source/bootstrap 보존·optimizer step12800·새 출력 영역의 학습을 기존 CPU 감사에서 확인했습니다. 독립 latent GPU 재렌더를 추가하지 않았습니다. '
                    + ' · '.join([source(wide_folder/'completion_checks.json', '완료 감사·분포 변화·SHA'), source(result_path, 'full 200'),
                                  source(wide_folder/'run/metrics_012800_sample.json', '별도 sample 12'), source(wide_folder/'run/checkpoint_012800.pt', '고정 12800 checkpoint')]) + '</p>'
                    + '<details><summary>q256 12800 · 대표 2K 원본 이미지</summary>' + images(wide_folder/'run', wide_metrics, fixed) + '</details>'
                    + '<p>다음 단계는 동일한 12800 source에서 lr 1e−4 대 3e−5로 각각 800 updates, 목표 13600의 비교 계획입니다. GPU 실행은 아직 시작하지 않았습니다. Context 512 CPU 검토는 보류했습니다.</p>')
            street_variation = wide_gate['scenes']['street']['full_encode_old_wide']['rgb_mse']
            wide_note = f'''<h3>Query 64→256 · full VAE의 추가 2,000-step 기록</h3>
<p>Geometry 1의 고정 10800에서 모델·AdamW·RNG를 이어받은 실행입니다. {wide_progress} · PID {wide_job['pid']}. {result_note}</p>
{wide_results}
<p>두 장면의 첫 train 뷰에서 shared-z의 100만 Gaussian 속성·개수·logits와 2K 렌더가 정확히 일치했습니다(ΔPSNR·RGB/depth/alpha MSE 0). 전체 encoder를 다시 통과한 street는 old–old와 old–wide의 RGB MSE가 같은 {street_variation:.6e}였습니다. 이는 초기 재현 검사이며 학습 후 화질 개선 근거는 아닙니다.</p>
<p class="muted">기존 Adam moment 영역은 보존하고 새 영역은 0으로 채웠지만, tensor별 scalar step10800은 유지했습니다. 따라서 새 영역의 첫 갱신도 step10801의 bias correction을 사용합니다. 동시 q64 대조군이 없는 2,000-step 연속 학습이므로 출발점 대비 개선만으로 폭 확장의 효과를 분리할 수 없습니다. 첫 step {first['step']} loss {first['loss']:.6f}와 encoder/decoder gradient {first['encoder_gradient']:.6f}/{first['decoder_gradient']:.6f}는 유한·활성입니다.</p>
<details><summary>q256 메모리와 실행 근거</summary>
{table(['범위', '프로세스 Torch allocated MiB', '프로세스 Torch reserved MiB', '장치 전체 관측 MiB'], wide_memory)}
<p class="muted">Gate의 장치 값은 1초 간격 관측으로 짧은 피크를 놓칠 수 있습니다. 실제 학습은 step 경계의 명시적 poll도 수행하므로 gate의 낮은 장치 값과 직접 비교하지 않습니다. 장치 전체 값에는 데스크톱 사용량이 포함되며, 두 대표 뷰의 no-update backward 피크는 모든 카메라·향후 학습의 상한이 아닙니다.</p>
<p class="muted">{source(wide_folder/'run/bootstrap_provenance.json', 'CPU bootstrap·moment 보존')} · {source(wide_folder/'gpu_gate.json', '실제 GPU 초기 gate')} · {source(wide_folder/'start_checks.json', '첫 학습 검사')} · {source(wide_folder/'run/train_job.json', '학습 실행 marker')} · {source(wide_folder/'run/status.json', '최근 기록')}</p></details>'''
        late_pair_section = f'''<section><h2>후기 기하 손실 1 대 0 · 동일 10800 전체 평가</h2>
<p>불변 10400 checkpoint의 모델·AdamW·초기 RNG를 복제하고 두 실행을 순차로 400 step씩 학습했습니다. 두 실행은 종료됐으며, 아래는 posterior mean의 전체 train 90 / test 10뷰입니다.</p>
<svg viewBox="0 0 1000 180" role="img" aria-label="10400에서 복제한 두 실행의 기하 손실 비교">
<g fill="#edf5f3" stroke="#b7d1cb"><rect x="10" y="55" width="280" height="70" rx="8"/><rect x="370" y="15" width="300" height="60" rx="8"/><rect x="370" y="105" width="300" height="60" rx="8"/><rect x="740" y="55" width="250" height="70" rx="8"/></g>
<g text-anchor="middle"><text x="150" y="82">source 10400 · query 64</text><text x="150" y="106">모델·optimizer·초기 RNG 복제</text><text x="520" y="40">control · geometry 1</text><text x="520" y="63">+400 step → 10800</text><text x="520" y="130">candidate · geometry 0</text><text x="520" y="153">+400 step → 10800</text><text x="865" y="82">같은 전체 200뷰 비교</text><text x="865" y="106">sample 12뷰는 별도</text></g>
<path d="M290 90H330V45H370M330 90V135H370M670 45H705V90H740M670 135H705V90" fill="none" stroke="#657680"/></svg>
{table(['장면', '범위', 'source 10400 dB', 'geometry 1 dB', 'geometry 0 dB', '0−1 평균 Δ', '같은 뷰 Δ 중앙값', '개선 뷰'], pair_rows)}
<p>Geometry 0의 train 결과는 apartment 소폭 상승·street 하락으로 일관된 개선이 없습니다. 두 장면 train 평균 변화는 {late_pair['all_train180_mean_delta_db']:+.6f} dB입니다. Street test 평균은 올랐지만 중앙값은 음수이고 10뷰 중 3뷰만 개선됐습니다. <b>두 실행 모두 30 dB 품질 gate는 false입니다.</b></p>
<p class="muted">0은 NN 위치·log-scale·covariance·빈셀 opacity² 손실 묶음 전체를 동시에 제거합니다. 개별 항의 효과는 분리하지 못하며 총 loss의 기계적 감소는 화질 개선 증거가 아닙니다. 다른 영상·정규화 손실과 2K·100만 Gaussian 계약은 유지했습니다.</p>
<details><summary>실행 종료·메모리·검증 범위</summary>
{table(['실행', '상태', '기록 경과 초', 'Torch allocated MiB', 'Torch reserved MiB', '장치 전체 MiB'], memory_rows)}
<p class="muted">Torch 피크는 각 프로세스 값입니다. 순차 실행의 장치 전체 피크는 측정을 초기화했으며 데스크톱 사용량도 포함합니다. 기존 CPU·파일 검사에서 optimizer 64개 step10800, anchor 0, 같은 200뷰와 별도 sample 12뷰, 각 실행 212장 2K PNG 및 source/bootstrap 보존을 확인했습니다. 이번 비교에 독립 GPU 재렌더는 추가하지 않았습니다.</p>
<p class="muted">실제로 기록한 카메라 16행은 일치하며 400회 선택은 저장된 Python RNG로 재생 검사했습니다. 최종 Python/CUDA RNG는 같지만 CPU RNG는 geometry sampling 생략 때문에 다릅니다. CUDA 연산 전체의 bit-exact를 주장하지 않습니다.</p></details>
<details><summary>대표 2K 이미지 · 같은 train 카메라</summary><p class="muted">장면별 첫 train 뷰입니다. 대표 이미지의 차이를 전체 평균으로 일반화하지 않습니다.</p>{pair_gallery}</details>
<p class="muted">{' · '.join(pair_links)}</p>
{wide_note}</section>'''
    rotation_path = RUNS/'rotation_audit/anchor_006000_apartment_train0000/raw_rotation.json'
    rotation = read(rotation_path)
    rotation_section = ''
    if rotation.get('status') == 'complete':
        covariance_gradient = rotation['losses']['covariance']['gradients']['raw_quaternion']
        rotation_section = ('<section><h2>회전 손실 진단 · 품질 결과와 별도</h2>'
            '<p>apartment train 0000 한 뷰의 raw quaternion gradient norm은 '
            f'렌더 손실 {rotation["losses"]["image"]["gradients"]["raw_quaternion"]["l2_norm"]:.6f}, '
            f'0.02×covariance {covariance_gradient["l2_norm"]:.6f}, '
            f'두 방향의 cosine {covariance_gradient["cosine_with_image"]:.5f}였습니다. '
            '정렬된 log-scale 손실의 quaternion gradient는 구조상 0입니다.</p>'
            '<p class="muted">공유 decoder의 Jacobian을 제외한 출력 raw 공간 진단입니다. '
            '중심 최근접 대응은 다른 표면을 짝지을 수 있고 가시성 가중도 없습니다. '
            'Trace 정규화 covariance는 등방 scale을 제거하며 고윳값이 가까우면 최소축 방향이 불안정합니다. '
            '따라서 가중치 증가가 회전 정확도나 PSNR을 개선한다는 결론은 위 대조 평가와 구분합니다. '
            + source(rotation_path, '회전 gradient·NN 진단') + '</p>'
            '<p class="muted">Teacher scale floor의 정적 하한은 log-scale 항에 관한 것입니다. '
            '정규화 covariance 자체의 양의 손실 하한을 뜻하지 않습니다. '
            + source(RUNS/'rotation_audit/teacher_scale_floor.json', 'Teacher scale floor CPU 근거') + '</p></section>')
    legend = ''.join(f'<span style="--c:{COLORS[i % len(COLORS)]}">{html.escape(r["name"])}</span>' for i, r in enumerate(runs))
    charts = ''.join(trend(runs, baseline, fixed, s, sp) for s in SCENES for sp in ('train', 'test'))
    galleries = '<details><summary>기존 stabilized · step 2000 이미지</summary>'+images(BASE, baseline, fixed)+'</details>'
    for run in runs:
        galleries += f'<details><summary>{html.escape(run["name"])} · 최신 평가 이미지</summary>'
        galleries += images(run['path'], run['records'][-1][0], fixed) if run['records'] else '<p>첫 평가·이미지 기록 대기</p>'
        galleries += '</details>'
    source_links = ' · '.join(source(ROOT/'src/feed_forward_vae'/name, name)
                              for name in ('model.py', 'train.py', 'geometry.py', 'transport.py', 'verify.py', 'report_30db.py'))
    audit_path = RUNS/'occupancy_checkpoint_600.json'
    audit = read(audit_path)
    audit_section = ''
    if audit:
        rows = [[scene, f'{data["empty_output_count"]:,}', f'{data["empty_fraction_of_forward_loss"]*100:.1f}%',
                 f'{data["empty_opacity_mean"]:.3f}'] for scene, data in audit['scenes'].items()]
        checkpoint = Path(audit['checkpoint'])
        audit_section = ('<section><h2>빈셀의 기하 손실 기여를 확인하고 수정 실험을 시작했습니다</h2>'
                         '<p>step 600 감사에서 teacher가 없는 셀의 예측점이 예측→teacher 위치 손실의 대부분을 차지했습니다. '
                         '새 옵션은 빈셀을 양방향 최근접 대응에서 제외하고 빈셀의 mean(opacity²)를 보조 손실에 더합니다. '
                         'PSNR 개선 여부는 새 실행의 평가로 확인합니다.</p>'
                         + table(['장면', '빈셀 출력 Gaussian', 'forward 위치 손실 중 빈셀 기여', '빈셀 평균 opacity'], rows)
                         + '<p class="muted">CPU·FP32 encoder 진단입니다. 실제 학습의 BF16 encoder와 정밀도가 달라 '
                         '학습 당시 손실을 정확히 재현한 수치로 간주하지 않습니다. '
                         + source(audit_path, '감사 원시 결과') + ' · ' + source(checkpoint, '감사 checkpoint · step 600')
                         + '</p></section>')
    attribute_path = RUNS/'attribute_audit/results.json'
    attribute = read(attribute_path)
    attribute_section = ''
    if attribute:
        assert attribute['diagnostic_only'] is True and attribute['goal_evaluation_eligible'] is False
        checkpoint = Path(attribute['checkpoint'])
        step = int(checkpoint.stem.rsplit('_', 1)[-1])
        saved_path = checkpoint.parent/f'metrics_{step:06d}.json'
        saved = read(saved_path)
        scenes = attribute['scenes']
        rows = [['baseline · 저장 평가 / GT dB']
                + [f'{value:.6f}' if value is not None else '—' for value in
                   (mean_for(saved, s, 'train', fixed[s]['train']) for s in SCENES)]]
        for variant in ('prediction', 'nn_color', 'nn_shape', 'nn_shape_color'):
            rows.append([f'{variant} / GT dB'] + [f'{scenes[s]["variants"][variant]["psnr_gt"]:.6f}' for s in SCENES])
        rows.append(['unique_teacher_matches'] + [f'{scenes[s]["unique_teacher_matches"]:,}' for s in SCENES])
        rows.append(['NN 거리 q50 / m · 점유 셀']
                    + [f'{scenes[s]["nearest_distance_m_quantiles"][0]:.6f}' for s in SCENES])
        no_gain = all(scenes[s]['variants'][v]['psnr_gt'] <= scenes[s]['variants']['prediction']['psnr_gt']
                      for s in SCENES for v in ('nn_color', 'nn_shape', 'nn_shape_color'))
        outcome = '세 속성 교체 조건 모두 prediction보다 낮았습니다. ' if no_gain else ''
        attribute_section = ('<section><h2>속성 교체 진단 · 목표 평가에서 제외</h2>'
                             '<p>occupied step 400의 동일 train 3뷰 진단입니다. <b>Teacher 속성을 직접 교체한 결과는 '
                             '유효한 codec 복원이 아니며 30 dB 달성 근거로 사용할 수 없습니다.</b> '
                             'baseline은 저장 평가, prediction은 진단 시 재렌더 값입니다.</p>'
                             + table(['지표 / 진단 변형', 'apartment', 'street'], rows)
                             + f'<p>{outcome}NN 거리가 남고 여러 예측점이 같은 teacher에 대응하므로, '
                             '색·형상이 품질 저하의 원인이 아니라고 결론낼 수 없습니다. 교체 실험은 예측 opacity를 유지했습니다.</p>'
                             + '<p class="muted">' + ' · '.join(filter(None, [source(attribute_path, '진단 원시 결과'),
                               source(saved_path, 'baseline 원시 평가'), source(checkpoint, '진단 checkpoint'),
                               source(RUNS/'probe_attributes.py', '진단 코드')])) + '</p></section>')
    lineage_note = ''
    free_folder = RUNS/'free_gaussian_audit/anchor_002000'
    free, free_checks = read(free_folder/'results.json'), read(free_folder/'completion_checks.json')
    free_section = ''
    if free and free_checks:
        assert free['diagnostic_only_not_vae_result']
        assert all(free_checks[s]['initial_bitwise_equal'] and free_checks[s]['losses_and_grad_norms_finite']
                   and free_checks[s]['completed_steps'] == 200 for s in SCENES)
        rows = [[s, f'{sp} 3뷰'] + [number(free['scenes'][s]['evaluations'][str(step)]['summary'][sp]['psnr_gt'])
                                     for step in (0, 50, 200)] for s in SCENES for sp in ('train', 'test')]
        initial = [s['initial_reproduction'] for s in free['scenes'].values()]
        output_error = max(v for check in initial for v in check['max_absolute_errors'].values())
        render_error = max(check[key] for check in initial for key in ('render_rgb_depth_mse', 'render_alpha_mse'))
        figures = []
        for step, label in ((0, '초기 · VAE 출력 재현'), (200, '200 step · 개별 Gaussian 최적화')):
            path = free_folder/f'apartment_eval_{step:06d}/0000_free_diagnostic.png'
            if path.exists():
                figures.append(f'<figure><a href="{url(path)}" target="_blank"><img src="{url(path)}" '
                               f'alt="진단 전용 apartment train 0000 · {label}" loading="lazy" width="2048" height="1152"></a>'
                               f'<figcaption>{label} · 2048×1152 · 진단 전용</figcaption></figure>')
        memory = free['memory']
        free_section = (f'<section><h2>Free Gaussian 진단 · VAE 품질 지표에서 제외</h2>'
                        f'<p>anchor checkpoint {free["checkpoint_step"]:,}의 출력을 시작점으로 각 Gaussian 속성을 직접 최적화했습니다. '
                        '장면별 고정 train 3뷰만 학습하고 별도 test 3뷰를 평가한 진단이며, VAE 추이나 목표 달성 표에 포함하지 않습니다.</p>'
                        + table(['장면', '범위', '0 step · GT dB', '50 step · GT dB', '200 step · GT dB'], rows)
                        + f'<p class="muted">초기 Gaussian 속성 최대 절대오차 {output_error:g}, RGB·depth 및 alpha 렌더 MSE '
                        f'{render_error:g}; 두 장면의 초기 출력 일치와 200 step 손실·gradient 유한성을 확인했습니다.</p>'
                        '<p>train 3뷰의 큰 개선에 비해 test 개선은 작거나 음수여서 과적합이 뚜렷합니다. '
                        '셀 배정·출력 변환은 유지하지만 공유 네트워크 결합을 없애고 학습률 매개화를 바꾼 진단이므로 '
                        'decoder 용량과 최적화의 영향을 분리하지 못합니다.</p>'
                        + ('<h3>진단 전용 · apartment train 0000 전후</h3><div class="images pair">'+''.join(figures)+'</div>' if figures else '')
                        + f'<p class="muted">진단 프로세스 PyTorch 할당 피크 {memory["torch_peak_allocated_mib"]:,.1f} MiB '
                        f'(예약 {memory["torch_peak_reserved_mib"]:,.0f} MiB); 장치 전체 관측 피크 '
                        f'{memory["device_peak_used_mib"]:,.0f} MiB에는 동시 학습 PID {free["overlapping_training_pid"]}와 데스크톱이 포함됩니다.</p>'
                        + '<p class="muted">' + ' · '.join(source(free_folder/name, label) for name, label in
                            [('results.json', '진단 원시 결과'), ('completion_checks.json', '완료 검증'),
                             ('run_marker.json', '실행 PID·동시 사용 기록')]) + '</p></section>')
    paired_path = RUNS/'decoder_paired_audit/anchor_002000/results.json'
    wide_path = RUNS/'decoder_paired_audit/query256_anchor_002000/results.json'
    reversion_path = RUNS/'free_gaussian_audit/attribute_reversion_anchor_002000/results.json'
    paired, wide, reversion = read(paired_path), read(wide_path), read(reversion_path)
    trainable_path = RUNS/'decoder_paired_audit/trainable_latent_anchor_002000/results.json'
    trainable = read(trainable_path)
    decoder_section = ''
    if paired:
        assert paired['diagnostic_only_not_full_vae_result']
        arms = [(f'query64 · LR {arm["learning_rate"]:g}', arm, paired_path) for arm in paired['arms'].values()]
        if wide and wide.get('evaluations'):
            assert wide['diagnostic_only_not_full_vae_result']
            arms.append((f'query256 · LR {wide["lr"]:g}', wide, wide_path))
        if trainable and trainable.get('evaluations'):
            assert trainable['diagnostic_only_not_full_vae_result']
            arms.append((f'query64 + z 학습 · LR {trainable["decoder_lr"]:g}/{trainable["latent_lr"]:g}', trainable, trainable_path))
        rows = []
        for label, arm, path in arms:
            step = max(arm['evaluations'], key=int)
            scores = arm['evaluations'][step]['summary'][paired['scene']]
            rows.append([label, step, number(scores['train']['psnr_gt']), number(scores['test']['psnr_gt']), source(path, '원자료')])
        decoder_section = ('<section><h2>Decoder·속성 진단 · 전체 VAE 성과에서 제외</h2>'
                           '<p>apartment 고정 train/test 각 3뷰, checkpoint 2000에서 counts·a=0.5를 고정했습니다. '
                           '기본 조건은 z 고정·decoder 학습이며, z 학습 행은 encoder 출력 대신 독립 latent를 함께 최적화한 진단입니다. '
                           '폭·학습률·z 변경은 표현 용량과 최적화 조건을 함께 바꾸므로 용량 한계를 단독으로 판정하지 않습니다.</p>'
                           + table(['진단 조건', '추가 step', 'train 3뷰 · GT dB', 'test 3뷰 · GT dB', '근거'], rows))
        if reversion:
            assert reversion['diagnostic_only_not_vae_result']
            variants = [('source_reencoded_saved_counts', '원본 재인코딩 · saved counts'), ('free_final200', 'Free Gaussian 최종 200'),
                        ('free_revert_means', '위치만 원복'), ('free_revert_scales_quats', '크기·회전만 원복'),
                        ('free_revert_opacity', 'opacity만 원복'), ('free_revert_SH_color', 'SH 색만 원복')]
            rows = [[label] + [number(next(r['psnr_gt'] for r in reversion['per_view']
                                           if r['variant'] == variant and r['frame'] == frame)) for frame in ('0000', '0005')]
                    for variant, label in variants]
            error = max(abs(r['metric_difference_from_original_run']['psnr_gt']) for r in reversion['baseline_reproduction'])
            decoder_section += ('<h3>속성 원복 · apartment 1 train / 1 test뷰 진단</h3>'
                                + table(['진단 조건', 'train 0000 · GT dB', 'test 0005 · GT dB'], rows)
                                + f'<p class="muted">초기 latent가 저장되지 않아 원본을 재인코딩하고 저장 counts를 강제했습니다(재현 PSNR 최대 차이 {error:.8f} dB). '
                                '공동 최적화된 속성 중 하나를 되돌린 조건부 민감도이며, 독립적·가산적 원인 기여도가 아닙니다. '
                                + source(reversion_path, '속성 원복 원자료') + '</p>')
        decoder_section += '</section>'
    if any(run['name'] == 'grid32_occupied_g1' for run in runs):
        lineage_note = ('<p class="muted">grid32_occupied_g1은 grid32_occupied의 step 400 checkpoint에서 '
                        '이어 학습하며 기하 가중치를 1로 높인 연속 실험입니다. 두 실행은 동일한 시작 상태에서 '
                        '동시에 비교한 대조 실험이 아니므로 추가 학습과 가중치 변경 효과를 분리할 수 없습니다.</p>')
    warp_path = RUNS/'address_audit/warp_capacity.json'
    warp = read(warp_path)
    warp_section = ''
    if warp:
        rows = []
        for scene in SCENES:
            for power in ('1', '2'):
                data = warp['scenes'][scene]['warps'][power]
                rows.append([scene, power, f'{data["active_cells"]:,}', f'{data["max_teacher_count"]:,}',
                             f'{data["top10_count_fraction"]*100:.1f}%',
                             f'{data["alpha_weighted_geometric_mean_side_quantiles_m"]["q50"]:.3f}'])
        warp_section = ('<section><h2>p=2: 중앙에 더 많은 공간 셀을 배치합니다</h2>'
                        '<p>아래는 CPU에서 계산한 teacher 입력의 정적 집중도입니다. <b>렌더 품질이나 PSNR 개선의 증거는 아닙니다.</b></p>'
                        + address_diagram() + table(['장면', 'p', '점유 셀', '셀당 최대 teacher 수',
                                                    '상위 10셀 점 비중', '셀 길이 q50 · m'], rows)
                        + '<p class="muted">셀 길이는 teacher opacity로 가중한 셀의 기하평균 변 길이입니다. '
                        'p2 실행은 32³×128 latent, 출력 Gaussian 100만 개, 2048×1152 해상도를 유지합니다. '
                        '기하 손실의 기준 셀 길이도 extent/32를 유지하며 실제 비균등 셀 폭으로 정규화하지 않습니다. '
                        'p2는 g1의 step 1400 checkpoint에서 시작한 별도 실행입니다. '
                        + source(warp_path, '주소 배치 감사') + '</p>')
        gain_path = RUNS/'query_gain_audit/results.json'
        gain = read(gain_path)
        if gain:
            reductions = [(1-case['gain_over_old_normal_rms_ratio']['heldout'])*100 for case in gain['cases'].values()]
            warp_section += (f'<p class="muted">Query gain은 CPU 단일 셀 진단에서 held-out 법선 RMS를 '
                             f'{min(reductions):.1f}–{max(reductions):.1f}% 줄였으나 DAZ PSNR 검증이 없어 현재 모델에 채택하지 않았습니다. '
                             + source(gain_path, '미채택 진단 결과') + '</p>')
        density_path = RUNS/'capacity_audit/grid_density.json'
        density = read(density_path)
        if density:
            grids = [density['scenes'][s]['grids'] for s in SCENES]
            floor = ' → '.join(f'{grids[0][str(size)]["minimum_all_cells_output_slots"]:,}' for size in (32, 48, 64))
            empty = [g['48']['minimum_empty_cell_fraction_of1m']*100 for g in grids]
            support = [g['32']['encoder_context_supported_fraction_radius3']*100 for g in grids]
            warp_section += (f'<p class="muted">CPU grid 밀도 감사: 32³ → 48³ → 64³의 셀당 최소 4개 배정 비용은 '
                             f'{floor}개로 증가해 64³는 100만 출력 계약을 넘고, 48³도 빈셀 최소 배정에만 {min(empty):.1f}–{max(empty):.1f}%를 씁니다(기존 min4 가정; 새 min1 pilot과 구분). '
                             f'Teacher 직접 점유율 약 10%를 latent 90% 미사용으로 해석할 수 없으며, '
                             f'3층 문맥 전파의 가능 지원 범위 {min(support):.1f}–{max(support):.1f}% 역시 실측 정보량이나 rank는 아닙니다. '
                             + source(density_path, 'grid 밀도 원자료') + '</p>')
        warp_section += '</section>'
    query_path = RUNS/'query_width_audit/query128_from_step_000400.json'
    query = read(query_path)
    query_section = ''
    if query:
        old_width = query['source_architecture']['query_width']
        new_width = query['expanded_architecture']['query_width']
        max_error = max(check['max_abs_error'] for check in query['output_checks'])
        query_section = f'''<section><h2>Query 폭 {old_width}→{new_width}: 초기 함수를 보존해 용량을 늘립니다</h2>
<svg viewBox="0 0 1000 140" role="img" aria-label="기존 query 채널을 복사하고 추가 출력 연결을 0으로 초기화하는 확장">
<rect x="15" y="20" width="220" height="70" rx="8" fill="#edf5f3" stroke="#b7d1cb"/>
<text x="125" y="48" text-anchor="middle">p2 / step 400 · query {old_width}</text><text x="125" y="72" text-anchor="middle">기존 가중치</text>
<path d="M235 55H310" stroke="#657680"/><text x="273" y="43" text-anchor="middle">복사 →</text>
<rect x="315" y="20" width="190" height="70" fill="#d6ece5" stroke="#b7d1cb"/><rect x="505" y="20" width="190" height="70" fill="#fff3e7" stroke="#dfba92"/>
<text x="410" y="48" text-anchor="middle">기존 {old_width}채널 복사</text><text x="410" y="72" text-anchor="middle">원래 경로 유지</text>
<text x="600" y="48" text-anchor="middle">추가 {new_width-old_width}채널</text><text x="600" y="72" text-anchor="middle">새 출력 연결은 0</text>
<path d="M695 55H765" stroke="#657680"/><text x="730" y="43" text-anchor="middle">→</text>
<rect x="770" y="20" width="215" height="70" rx="8" fill="#edf5f3" stroke="#b7d1cb"/><text x="877" y="48" text-anchor="middle">초기 query 출력 보존</text><text x="877" y="72" text-anchor="middle">CPU 최대 오차 {max_error:.1f}</text>
<text x="500" y="123" text-anchor="middle">latent·allocation·나머지 가중치 유지 · 추가 채널은 후속 학습에서 갱신</text></svg>
<p class="muted">CPU FP32에서 무작위 context {query['random_context_cells']:,}셀·query {query['query_count']:,}개의 속성 출력을 확인했습니다. 전체 100만 Gaussian decode나 렌더 품질을 증명하는 검사는 아닙니다. 확장 파일에는 모델 가중치만 있고 optimizer·RNG는 없습니다.</p>
<p>q128은 새 optimizer와 step 0으로 시작하고 p2 제어 실행은 기존 optimizer를 재개합니다. 따라서 동일 optimizer 조건의 엄밀한 용량 비교 실험이 아닙니다. 실제로 저장된 GPU 평가만 위 추이에 표시하며 30 dB 목표는 아직 달성되지 않았습니다.</p>
<p class="muted">{source(query_path, '확장 검증 결과')} · {source(Path(query['artifact']), '확장 가중치')} · {source(Path(query['provenance']['source_checkpoint']), '출발 checkpoint')} · {source(query_path.parent/'expand_query.py', '확장 코드')}</p></section>'''
    capacity = RUNS/'capacity_audit'
    heads_path, ramp_path = capacity/'position_heads.json', capacity/'position_anchor_lr1e4.json'
    heads, ramp = read(heads_path), read(ramp_path)
    anchor_section = ''
    if heads and ramp:
        control_rows = [[name, f'{case["residual_continue"]["heldout"]["normal_rms_cell"]:.6f}',
                         f'{case["direct_ramp"]["heldout"]["normal_rms_cell"]:.6f}'] for name, case in heads['cases'].items()]
        ramp_rows = [[name, f'{case["runs"]["1000"]["heldout"]["xyz_rmse_cell"]:.6f}',
                      f'{case["runs"]["4000"]["heldout"]["xyz_rmse_cell"]:.6f}'] for name, case in ramp['cases'].items()]
        check_path, resume_path = capacity/'check_anchor.json', capacity/'check_training_anchor_resume.json'
        check, resume = read(check_path), read(resume_path)
        anchor_section = ('<section><h2>Position anchor 감쇠: 얇은 표면으로의 매핑 부담을 시험합니다</h2>'
                          + plane_diagram()
                          + '<p><code>--position-anchor-steps 4000</code>은 '
                          '<code>a=max(0, 1−완료 step/4000)</code>으로 기존 위치 기준을 줄입니다. '
                          'a=1에서 기존 함수로 시작하고 a=0에서 <code>sigmoid(raw)</code>가 됩니다. '
                          'a는 checkpoint의 FP32 scalar buffer로 저장하며 decoder 입력은 추가하지 않습니다.</p>'
                          '<details><summary>CPU 평면 회귀 근거와 적용 한계</summary>'
                          '<p>lr=1e-3에서 같은 사전 학습 가중치로 시작해 두 조건 모두 1,000 step을 더 학습했습니다. '
                          '아래 수치는 held-out query의 셀 단위 법선 RMS입니다.</p>'
                          + table(['평면', 'a=1 유지 · 추가 1,000', 'a 감쇠 · 추가 1,000'], control_rows)
                          + '<p>실제 DAZ 학습률과 같은 lr=1e-4에서는 아래 XYZ RMSE를 관찰해 4,000 step 감쇠를 선택했습니다. '
                          '<b>4,000 조건은 적응 학습 예산도 4배입니다.</b></p>'
                          + table(['평면', '1,000 step 감쇠 · XYZ RMSE', '4,000 step 감쇠 · XYZ RMSE'], ramp_rows)
                          + '<p class="muted">순서가 있는 단일 셀 평면 회귀이며 encoder·렌더·색·공분산·opacity·KL은 포함하지 않습니다. '
                          'DAZ 병목을 확정하거나 PSNR 개선을 입증한 결과가 아닙니다. '
                          + source(heads_path, '동일 추가 학습 비교') + ' · ' + source(ramp_path, 'lr=1e-4 감쇠 비교') + '</p>')
        if check and resume:
            anchor_section += (f'<p class="muted">CPU 계약 검사: a=1 기존 출력 일치, a=0 직접 출력 일치, 저장·복원 및 위치 외 속성 유지. '
                               f'별도 합성 64×64 / 32,768 Gaussian 재개 검사는 step {resume["resume_after_step"]}→{resume["steps"]}에서 '
                               f'최대 파라미터 차이 {resume["max_parameter_error"]:.3e}였습니다. '
                               '두 검사는 DAZ 품질 증거가 아닙니다. ' + source(check_path, 'CPU 계약') + ' · '
                               + source(resume_path, '합성 재개 검사') + '</p>')
        gradient_path = RUNS/'gradient_audit/p2_000800/raw_head.json'
        gradient = read(gradient_path)
        if gradient:
            ratios = {group: [s['losses']['geometry']['groups'][group]['l2_norm']/s['losses']['rgb']['groups'][group]['l2_norm']
                              for s in gradient['scenes'].values()] for group in ('means', 'scales')}
            anchor_section += (f'<p class="muted">출력 head raw 공간의 geometry/RGB gradient norm 비율은 '
                               f'위치 {min(ratios["means"]):.3f}–{max(ratios["means"]):.3f}, '
                               f'scale {min(ratios["scales"]):.3f}–{max(ratios["scales"]):.3f}였습니다. '
                               '이 검사에서 보조 손실이 RGB를 압도한다는 증거는 없습니다. '
                               '각 장면 첫 train 1뷰·quaternion 제외이며 전체 모델 파라미터 gradient 검사가 아닙니다. '
                               + source(gradient_path, 'head raw 진단') + '</p>')
        anchor_section += '</details><p class="muted">DAZ 실행은 실제 config·metrics만 위 표에 집계합니다. 평가 a와 최신 학습 로그 a는 서로 다른 step의 값일 수 있습니다.</p></section>'
    grids = {grid_label(read(BASE/'config.json').get('architecture', {}))}
    grids.update(grid_label(run['config'].get('architecture', {})) for run in runs)
    latent_grids = ' · '.join(sorted(grids-{'—'}))
    baseline_scores = [mean_for(baseline, s, sp, frames[s][sp]) for s in SCENES for sp in ('train', 'test')]
    goal_badge = '30 dB 달성 미확인'
    lead = (f'apartment·street 각각 GT 평균 PSNR ≥30 dB를 목표로 학습합니다. 기존 전체 평가 결과는 '
            f'{min(baseline_scores):.1f}–{max(baseline_scores):.1f} dB이며, 새 실행의 중간 점수는 전체 성능과 구분합니다.')
    if final_audit:
        goal_badge = '30 dB 수치 확인' if final_audit['quality_30db_all_scenes_train_test'] else '30 dB 미달'
        scores = {s: {r['split']: r['psnr_gt'] for r in final_audit['summary'] if r['scene'] == s} for s in SCENES}
        lead = ('두 장면 각각 GT 평균 PSNR ≥30 dB가 목표입니다. anchor 6000의 전체 train 90 / test 10뷰 결과는 '
                + ', '.join(f'{s} {scores[s]["train"]:.3f} / {scores[s]["test"]:.3f} dB' for s in SCENES)
                + '입니다. Artifact 검증 통과와 품질 목표 달성은 별도 판정입니다.')
    if covariance.get('status') == 'complete' and covariance_outcome:
        lead += (f' 같은 출발점의 추가 400 step 대조에서 covariance 0.2는 0.02보다 네 구간 모두 '
                 f'{-max(covariance_deltas):.3f}–{-min(covariance_deltas):.3f} dB 낮았습니다.')
    if asinh_audit.get('status') == 'complete':
        lead += (' Asinh 보조 경로도 일관된 개선이 없어 기존 control .02를 선택했습니다. '
                 + ('장기 학습이 진행 중입니다.' if long_status.get('status') == 'running' else '장기 학습 기록은 아래에 분리했습니다.'))
    if late_pair_section:
        lead = ('두 장면 각각 GT 평균 PSNR ≥30 dB가 목표입니다. 10400 장기 학습과 추가 400-step 기하 손실 대조는 종료됐습니다. '
                'Geometry 1의 전체 train / test는 '
                + ', '.join(f'{s} {late_pair["primary_full_train90_psnr"][s]["control_mean_psnr"]:.3f} / '
                            f'{late_pair["separate_test10_psnr"][s]["control_mean_psnr"]:.3f} dB' for s in SCENES)
                + '입니다. Geometry 0은 일관된 개선이 없고 모두 30 dB 미달입니다. ' + wide_lead)
    document = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DAZ VAE · 30 dB 학습 실험</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#1e2d35;font:16px/1.6 'Segoe UI','Malgun Gothic',sans-serif}main{max-width:1240px;margin:auto;padding:36px 24px 70px}h1{font-size:36px;line-height:1.25;margin:12px 0}h2{font-size:23px;margin:0 0 12px}h3{font-size:17px}p{margin:8px 0 18px}.muted{color:#52616b;font-size:14px}.badge{display:inline-block;background:#fff0d7;color:#7c4700;padding:4px 12px;border-radius:6px;font-weight:700}section{background:white;border:1px solid #dce4e3;border-radius:12px;padding:26px;margin-top:24px}a{color:#006b73;text-underline-offset:3px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:11px 12px;border-bottom:1px solid #e2e7e8;vertical-align:top}th{background:#f0f5f4;white-space:nowrap}svg{display:block;width:100%;height:auto}svg text{font:13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#35444d}.charts{display:grid;grid-template-columns:1fr 1fr;gap:24px}.legend{display:flex;flex-wrap:wrap;gap:18px;font-size:14px}.legend span:before{content:'';display:inline-block;width:22px;border-top:3px solid var(--c);margin-right:7px;vertical-align:middle}details{margin-top:16px;border-top:1px solid #dce4e3;padding-top:14px}summary{font-weight:700;cursor:pointer}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%;height:auto;display:block;background:#eee}figcaption{font-size:13px;padding:6px 0}.diagram{min-width:780px}code{background:#f0f3f3;padding:2px 5px}@media(max-width:760px){main{padding:20px 12px}h1{font-size:29px}section{padding:18px}.charts,.images{grid-template-columns:1fr}th,td{padding:9px;font-size:13px}}
.pair{grid-template-columns:repeat(2,minmax(0,1fr))}@media(max-width:760px){.pair{grid-template-columns:1fr}}
</style><main>'''
    document += f'''<span class="badge">{goal_badge}</span><h1>DAZ VAE, 두 장면에서 30 dB까지</h1>
<p>{lead}</p>
<p class="muted">2048×1152 · 장면별 train 90 / test 10뷰 · posterior mean · 두 장면 codec 복원 실험이며 새 장면 일반화 평가가 아닙니다.<br>갱신 {datetime.now().astimezone().isoformat(timespec='seconds')} · 실행 종료 표시는 목표 달성을 뜻하지 않습니다.</p>
<section><h2>전체 평가 기준선: 30 dB에 아직 못 미칩니다</h2>
<p>원시 평가 200행에서 다시 집계한 GT 평균입니다. SH1 teacher와 VAE 복원 점수를 나란히 표시합니다. {source(baseline_path, '기준선 원시 지표')}</p>
{table(['장면', '평가 범위', 'SH1 teacher / GT · dB', '기존 VAE / GT · dB'], baseline_rows)}</section>
<section><h2>새 실행의 기록과 전체 평가</h2><p class="muted">아래 상태는 status.json 기록입니다. 실시간 프로세스 생존 여부는 이 문서에서 검사하지 않습니다. 장치 전체 피크에는 다른 학습 프로세스와 데스크톱 사용량이 포함되며, PyTorch 할당 피크는 해당 프로세스 값입니다. 동시 실행 구간의 장치 피크를 개별 모델의 메모리 요구량으로 해석하지 않습니다. {source(shared_path, '동시 사용 구간')}</p>
{table(['실행', '기록 상태', '실행 내 step', '메모리 피크', '설정', '출발 checkpoint', '근거'], state_rows) if runs else '<p>새 실행 디렉터리가 아직 없습니다.</p>'}
{cache_note}
<h3>새 전체 평가 · 장면별 train 90 / test 10뷰</h3>
{table(['실행', '장면', 'step', '평가 a', 'train · dB', 'test · dB', '수치 상태', '근거'], full_rows) if full_rows else '<p>실행 루트의 전체 평가 기록은 없습니다. 별도 감사 결과는 아래 snapshot 표를 확인하세요.</p>' if snapshot_section else '<p>아직 전체 90/10뷰 평가 기록이 없습니다. 중간 3뷰 점수로 30 dB 달성을 판정하지 않습니다.</p>'}</section>
{final_section}
{covariance_section}
{asinh_section}
{horizon_section}
{late_pair_section}
{snapshot_section}
{grid_section}
<section><h2>동일한 고정 3뷰에서 학습 변화를 비교합니다</h2>
<p class="muted">train {', '.join(fixed['apartment']['train'])} / test {', '.join(fixed['apartment']['test'])}. 전체 평가 파일도 이 3뷰만 추출합니다. 회색 점선은 기존 step 2000의 같은 3뷰, 붉은 점선은 30 dB입니다. x축은 파일에 기록된 step이며 실행 간 누적 학습량을 맞춘 값이 아닙니다. grid48·asinh는 원본 step 6000을 유지하므로 6000/6200/6400은 추가 0/200/400 step입니다.</p>
{lineage_note}
<div class="legend">{legend}</div><div class="charts">{charts}</div>
{table(['실행', '장면', '최신 평가 step', '평가 a', 'train 3뷰 · dB', 'test 3뷰 · dB', '근거'], recent_rows) if recent_rows else '<p>첫 평가 기록을 기다립니다.</p>'}</section>
{audit_section}
{attribute_section}
{free_section}
{decoder_section}
{rotation_section}
{warp_section}
{query_section}
{anchor_section}
<section><h2>학습 구조와 보조 기하 손실</h2><div class="scroll"><svg class="diagram" viewBox="0 0 1040 280" role="img" aria-label="Gaussian VAE 학습 구조와 손실 전용 기하 감독">
<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#657680"/></marker></defs>
<g fill="#edf5f3" stroke="#b7d1cb"><rect x="10" y="20" width="165" height="65" rx="8"/><rect x="215" y="20" width="150" height="65" rx="8"/><rect x="405" y="20" width="140" height="65" rx="8"/><rect x="585" y="20" width="175" height="65" rx="8"/><rect x="800" y="20" width="220" height="65" rx="8"/></g>
<g text-anchor="middle"><text x="92" y="46">Teacher Gaussian 100만</text><text x="92" y="68">좌표·형상·색</text><text x="290" y="46">Encoder · BF16</text><text x="290" y="68">pooling · 3D 문맥</text><text x="475" y="46">VAE latent</text><text x="475" y="68">{latent_grids} × C, KL</text><text x="672" y="46">Decoder</text><text x="672" y="68">FP32 선택 + AABB</text><text x="910" y="46">복원 Gaussian 100만</text><text x="910" y="68">렌더 RGB·depth·alpha 손실</text></g>
<g stroke="#657680" marker-end="url(#arrow)"><path d="M175 52H210"/><path d="M365 52H400"/><path d="M545 52H580"/><path d="M760 52H795"/><path d="M92 85V165H260" fill="none"/><path d="M910 85V165H780" fill="none"/></g>
<rect x="265" y="112" width="510" height="123" rx="8" fill="#fff3e7" stroke="#dfba92"/><g text-anchor="middle"><text x="520" y="137">양방향 최근접 이웃 · 순서 불변</text><text x="520" y="161">위치 + 0.02 log-scale + 실행별 wΣ covariance</text><text x="520" y="185">빈셀 제외 옵션 켬: 빈셀 NN 제외 + mean(opacity²)</text><text x="520" y="211">기하 가중치 &gt; 0인 실행의 보조 손실에만 적용</text></g><text x="520" y="264" text-anchor="middle">decoder에는 latent·공통 AABB만 전달합니다. Teacher 대응 정보를 decoder 입력으로 넘기지 않습니다.</text>
</svg></div><p class="muted">빈셀은 teacher opacity 질량이 0인 셀입니다. <code>--mask-empty-geometry</code>를 켜면 빈셀 예측점을 최근접 대응 양방향에서 제외하고 평균 opacity²를 더합니다. 이 항을 포함한 보조 손실 전체에 실행별 기하 가중치를 곱합니다. 원본 2K GT로 최종 평가하며, 수정 효과는 아직 검증 중입니다.</p>
<p><code>--transport-weight</code>는 별도의 위치 손실입니다. Teacher opacity 질량에 비례해 셀 64개를 뽑고, 셀마다 최대 128개 출력 표본과 teacher 표본을 최소 비용의 일대일 대응으로 연결합니다. 출력은 무복원, teacher는 opacity 비례 복원 추출하므로 표본 행의 대응이며 전체 100만 점의 일대일 대응을 보장하지 않습니다. 색·opacity를 복사하거나 decoder에 전달하지 않습니다.</p>
<p class="muted">현재 소스: {source_links} · 실행 당시 기하 코드는 위 표의 snapshot을 확인하세요.</p></section>
<section><h2>2K 원본 비교: GT · teacher · 복원</h2><p class="muted">각 이미지 클릭 시 저장된 2048×1152 PNG를 엽니다. 각 실행의 마지막 평가 step을 표시하며 학습 중 현재 step과 다를 수 있습니다.</p>{galleries}</section>
<p class="muted">재생성: <code>python src/feed_forward_vae/report_30db.py</code> · posterior sample 평가는 이 추이에 포함하지 않습니다. 목표 달성에는 전체 평가와 checkpoint·latent 재로드 검증이 필요합니다.</p>
<p class="muted">검수 범위: 지표 집계·로컬 링크·2K PNG 크기 정적 검사. Chrome 열기·시각 검수는 미완료입니다. 공식 브라우저 API로 알려진 로컬 리포트 주소를 열었으나 <code>Browser is not available: chrome</code> 응답을 받았습니다.</p></main></html>'''
    DEST.parent.mkdir(parents=True, exist_ok=True)
    paths = validate_links(document)
    DEST.write_text(document, encoding='utf-8')
    print(json.dumps({'report': str(DEST), 'runs': len(runs), 'checked_local_paths': paths}, ensure_ascii=False))


if __name__ == '__main__':
    main()
