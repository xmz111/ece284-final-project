"""Use one signed delta pass when it fits; otherwise use two unsigned passes."""
import json
import time
import statistics
from pathlib import Path
import numpy as np
from make_vectors import make_video, write_hex, activation_rows, conv

root = Path(__file__).resolve().parents[1]


def choose_passes(xs):
    passes = [xs[0] & 15, xs[0] >> 4]
    signed = [0, 0]
    frames = [{'frame': 0, 'pass_base': 0, 'is_delta': False}]
    for i, x in enumerate(xs[1:], 1):
        delta = x.astype(np.int16) - xs[0].astype(np.int16)
        fits = bool(np.all((delta >= -8) & (delta <= 7)))
        frames.append({'frame': i, 'pass_base': len(passes), 'is_delta': fits})
        if fits:
            passes.append(delta)
            signed.append(1)
        else:
            passes.extend([x & 15, x >> 4])
            signed.extend([0, 0])
    return passes, signed, frames


def emit(name, xs, w):
    source = root / 'data/adaptive' / name
    source.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(xs):
        np.savetxt(source / f'X{i}.txt', x.reshape(-1), fmt='%d')
    make_video(root / 'vectors', source, w, name)
    dest = root / 'vectors' / name
    passes, signed, frames = choose_passes(xs)
    rows = (r for x in passes for r in activation_rows(x))
    write_hex(dest / 'adaptive.hex', rows, 4)

    # 13 words: pass count, four frame descriptors, eight signed-mode flags.
    controls = [len(passes)]
    for frame in frames:
        controls.append((frame['pass_base'] << 1) | int(frame['is_delta']))
    controls.extend(signed)
    controls.extend([0] * (8 - len(signed)))
    (dest / 'control.hex').write_text(''.join(f'{v:08x}\n' for v in controls))

    errors = []
    for spec in frames:
        base = spec['pass_base']
        if spec['is_delta']:
            recovered = conv(xs[0], w) + conv(passes[base], w)
        else:
            recovered = conv(passes[base], w) + 16 * conv(passes[base+1], w)
        error = recovered - conv(xs[spec['frame']], w)
        errors.append({
            'frame': spec['frame'], 'max_absolute_error': int(np.abs(error).max()),
            'mse': float(np.mean(error.astype(float)**2))
        })
    assert all(r['max_absolute_error'] == 0 for r in errors)

    # Cached arrays only; excludes file I/O, packing, transfers and hardware.
    bench_xs = [x.astype(np.uint8) for x in xs]
    for _ in range(10):
        choose_passes(bench_xs)
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        for _ in range(200):
            choose_passes(bench_xs)
        samples.append((time.perf_counter_ns() - start) / 200 / 1000)
    meta = {
        'name': name, 'passes_per_kernel': len(passes),
        'fallback_frames': sum(not r['is_delta'] for r in frames[1:]),
        'frames': frames, 'pass_signed': signed, 'accuracy_vs_full8': errors,
        'host_subtractions': 6144, 'host_range_comparisons': 12288,
        'packed_activation_bytes': len(passes)*1024,
        'host_schedule_median_us': statistics.median(samples),
        'host_benchmark_scope': '9 batches of 200 calls on cached uint8 arrays; includes subtraction, range check and nibble/delta generation; excludes I/O, packing and transfers'
    }
    (dest / 'adaptive_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def main():
    xs = [np.loadtxt(root / 'data/video' / f'X{i}.txt', dtype=np.int64).reshape(8, 16, 16) for i in range(4)]
    w = np.load(root / 'results/model/layer27.npz')['w_int']
    # Reuse the stress batch written by make_vectors.py.
    stress = [np.loadtxt(root / 'build/video_stress' / f'X{i}.txt', dtype=np.int64).reshape(8, 16, 16) for i in range(4)]
    mixed = [x.copy() for x in xs]
    mixed[2] = 255 - xs[0]
    all_fallback = [xs[0].copy()] + [255 - xs[0] for _ in range(3)]
    cases = []
    for name, batch in [
        ('adaptive_official', xs), ('adaptive_one_fallback', mixed),
        ('adaptive_stress', stress), ('adaptive_all_fallback', all_fallback)
    ]:
        cases.append(emit(name, batch, w))
    assert [r['fallback_frames'] for r in cases] == [0, 1, 2, 3]
    (root / 'results/adaptive_policy.json').write_text(json.dumps(cases, indent=2) + '\n')
    summary = []
    for case in cases:
        summary.append({k: case[k] for k in ['name', 'passes_per_kernel', 'fallback_frames', 'host_schedule_median_us']})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
