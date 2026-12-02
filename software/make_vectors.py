"""Generate packed inputs and integer convolution outputs for the testbenches."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

PW = 24


def pack(values, bits):
    word = 0
    mask = (1 << bits) - 1
    for lane, value in enumerate(values):
        word |= (int(value) & mask) << (lane * bits)
    return word


def write_hex(path, rows, bits):
    with Path(path).open('w') as f:
        for row in rows:
            width = len(row) * bits // 4
            f.write(f'{pack(row, bits):0{width}x}\n')


def patches(x, kernel=3):
    c, h, w = x.shape
    pad = kernel // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    cols = []
    for i in range(kernel):
        for j in range(kernel):
            cols.append(xp[:, i:i+h, j:j+w].reshape(c, -1))
    return np.stack(cols)


def conv(x, w):
    weights = w.reshape(w.shape[0], w.shape[1], -1)
    return np.einsum('ock,kcn->on', weights, patches(x, w.shape[-1]), dtype=np.int64)


def weight_rows(w):
    oc, ic, kh, kw = w.shape
    for ot in range(oc // 8):
        for it in range(ic // 8):
            for k in range(kh * kw):
                for o in range(8):
                    yield w[ot*8+o, it*8:it*8+8, k//kw, k%kw]


def activation_rows(x, k=3):
    cols = patches(x, k)
    for it in range(x.shape[0] // 8):
        for plane in cols:
            yield from plane[it*8:it*8+8].T


def output_rows(y):
    for ot in range(y.shape[0] // 8):
        yield from y[ot*8:ot*8+8].T


def make_case(root, name, x, w, relu=True):
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    y = conv(x, w)
    if relu:
        y = np.maximum(y, 0)
    write_hex(dest / 'weight.txt', weight_rows(w), 4)
    write_hex(dest / 'input.txt', activation_rows(x, w.shape[-1]), 4)
    write_hex(dest / 'psum.txt', output_rows(y), PW)
    meta = {
        'name': name, 'N': x.shape[1]*x.shape[2], 'IC': x.shape[0], 'OC': w.shape[0],
        'K': w.shape[-1]**2, 'RELU': int(relu), 'outputs': int(y.size),
        'output_min': int(y.min()), 'output_max': int(y.max())
    }
    (dest / 'metadata.json').write_text(json.dumps(meta, indent=2))
    return meta


def make_video(root, video, w, name='video'):
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    xs = [np.loadtxt(video / f'X{i}.txt', dtype=np.int64).reshape(8, 16, 16) for i in range(4)]
    delta = [x - xs[0] for x in xs[1:]]
    clipped = [np.clip(d, -8, 7) for d in delta]
    conventional = []
    for x in xs:
        conventional.extend([x & 15, x >> 4])
    differential = [xs[0] & 15, xs[0] >> 4] + clipped

    write_hex(dest / 'weights.hex', weight_rows(w), 4)
    for method, passes in [('conventional', conventional), ('differential', differential)]:
        rows = (row for x in passes for row in activation_rows(x))
        write_hex(dest / (method + '.hex'), rows, 4)
    base = conv(xs[0], w)
    gold = [conv(x, w) for x in xs]
    recovered = [base] + [base + conv(d, w) for d in clipped]
    write_hex(dest / 'expected_conventional.hex', (r for y in gold for r in output_rows(y)), PW)
    write_hex(dest / 'expected_differential.hex', (r for y in recovered for r in output_rows(y)), PW)

    metrics = []
    for i, (ref, got) in enumerate(zip(gold, recovered)):
        err = got - ref
        saturation = 0.0
        if i > 0:
            saturation = float(np.mean(delta[i-1] != clipped[i-1]))
        metrics.append({
            'frame': i, 'max_absolute_error': int(np.abs(err).max()),
            'mse': float(np.mean(err.astype(float)**2)), 'saturated_fraction': saturation
        })
    (dest / 'accuracy.json').write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='vectors')
    p.add_argument('--model-vectors')
    a = p.parse_args()
    root = Path(a.root)
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(284)
    cases = []
    for name, ic, oc, h, k, relu in [
        ('smoke', 8, 8, 4, 3, True), ('signed_raw', 8, 8, 7, 3, False),
        ('tiled_16x16', 16, 16, 8, 3, True), ('pointwise', 8, 16, 5, 1, False)
    ]:
        x = rng.integers(0, 16, (ic, h, h), dtype=np.int64)
        w = rng.integers(-8, 8, (oc, ic, k, k), dtype=np.int64)
        cases.append(make_case(root, name, x, w, relu))
    w = rng.integers(-8, 8, (8, 8, 3, 3), dtype=np.int64)
    if a.model_vectors:
        d = np.load(a.model_vectors)
        x = d['x_int']
        w = d['w_int']
        cases.append(make_case(root, 'vgg_layer27', x, w, True))
        extra = Path(a.model_vectors).with_name('mapped_layers.npz')
        if extra.exists():
            mapped = np.load(extra)
            for index in (24, 30):
                cases.append(make_case(root, f'vgg_layer{index}', mapped[f'x_{index}'][0], mapped[f'w_{index}'], False))
            # Eight additional images use exactly the same trained target weights.
            for i in range(1, 9):
                cases.append(make_case(root, f'vgg27_image{i}', mapped['x_27'][i], w, True))
    make_video(root, Path('data/video'), w)
    stress = Path('build/video_stress')
    stress.mkdir(parents=True, exist_ok=True)
    x0 = rng.integers(0, 256, (8, 16, 16), dtype=np.int64)
    np.savetxt(stress / 'X0.txt', x0.flatten(), fmt='%d')
    for i, span in enumerate([8, 16, 32], 1):
        x = np.clip(x0 + rng.integers(-span, span, x0.shape), 0, 255)
        np.savetxt(stress / f'X{i}.txt', x.flatten(), fmt='%d')
    make_video(root, stress, w, name='video_stress')
    (root / 'cases.json').write_text(json.dumps(cases, indent=2))
    provenance = {
        'seed': 284, 'integer_golden': 'NumPy int64 convolution',
        'video_weights': 'trained features[27]' if a.model_vectors else 'synthetic bring-up only'
    }
    if a.model_vectors:
        src = Path(a.model_vectors)
        provenance['model_vectors_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        metrics = src.with_name('metrics.json')
        if metrics.exists():
            provenance['checkpoint_sha256'] = json.loads(metrics.read_text())['checkpoint_sha256']
    (root / 'source.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(cases))


if __name__ == '__main__':
    main()
