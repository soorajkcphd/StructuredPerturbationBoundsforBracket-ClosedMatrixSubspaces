"""Check saved transformation-data trials without importing the experiment runner.

Projector distances, exponentials, the leading covariance eigenspace, closure
residuals, and all reported hypotheses are recomputed from the saved matrices.
These floating-point checks supplement the proof; they are not interval proofs.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from scipy.linalg import expm


def projector(frame):
    return frame @ np.linalg.solve(frame.T @ frame, frame.T)


def distance(a, b):
    return float(np.linalg.norm(projector(a) - projector(b), 2))


def closure(frame):
    # In dimension three every bivector is decomposable.
    q, _ = np.linalg.qr(frame)
    mats = q.T.reshape(3, 3, 3)
    cols = np.column_stack([(mats[i] @ mats[j] - mats[j] @ mats[i]).ravel()
                            for i, j in [(0, 1), (0, 2), (1, 2)]])
    return float(np.linalg.norm((np.eye(9) - projector(q)) @ cols, 2))


def check(data):
    rows = json.loads((data / 'trials.json').read_text())
    summary = json.loads((data / 'summary.json').read_text())
    traces = json.loads((data / 'iteration_traces.json').read_text())
    arr = np.load(data / 'matrices.npz')
    ref, true = arr['reference'], arr['true_basis']
    radius, constant = 1/(1152*np.sqrt(6)), 2*np.sqrt(6)
    assert len(rows) == summary['trials'] == len(traces)
    assert len({r['seed'] for r in rows}) == len(rows)
    ztrue = radius/8*np.diag([1., -1., 0.])
    np.testing.assert_allclose(arr['true_conjugator_log'], ztrue, atol=1e-18)
    def conjugate(z):
        q, qi = expm(z), expm(-z)
        return np.column_stack([(q @ ref[:, j].reshape(3, 3) @ qi).ravel()
                                for j in range(3)])
    assert distance(true, conjugate(ztrue)) < 5e-14
    assert closure(true) < 5e-14
    errors, reconstructed_ratios, reconstructed_gaps = [], [], []
    def close(got, saved, atol=5e-14):
        errors.append(float(abs(got-saved)))
        np.testing.assert_allclose(got, saved, atol=atol, rtol=2e-7)
    for i, row in enumerate(rows):
        x, t, obs, logs = (arr[k][i] for k in ['true_generators',
                             'true_transformations', 'observed_transformations',
                             'recovered_generators'])
        assert x.shape == (40, 3, 3)
        assert row['seed'] == 202609140 + 100*summary['noise_scales'].index(row['noise_scale']) + row['trial']
        norms = np.linalg.norm(x, axis=(1, 2))
        assert norms.min() >= .15-1e-14 and norms.max() <= .3+1e-14
        assert np.linalg.norm(x.reshape(40, 9) @ (np.eye(9)-projector(true))) < 5e-14
        np.testing.assert_allclose(np.array([expm(a) for a in x]), t, atol=5e-14, rtol=0)
        delta = float(np.linalg.norm(obs-t, axis=(1, 2)).max())
        close(delta, row['delta_T'])
        rho = max(np.linalg.norm(a-np.eye(3), 2) for a in np.concatenate([t, obs]))
        close(rho, row['rho'])
        assert row['near_identity'] == (rho <= .5)
        if not row['converged']:
            assert row['error'], 'A failed trial must retain its error.'
            continue
        assert row['error'] is None
        np.testing.assert_allclose(np.array([expm(a) for a in logs]), obs, atol=5e-14, rtol=0)
        close(np.linalg.norm(logs-x, axis=(1, 2)).max(), row['delta_X'])
        assert row['delta_X'] <= 2*delta + 5e-14
        candidate, recovered = arr['candidate'][i], arr['recovered_basis'][i]
        np.testing.assert_allclose(candidate.T @ candidate, np.eye(3), atol=5e-14)
        np.testing.assert_allclose(recovered.T @ recovered, np.eye(3), atol=5e-14)
        flat = logs.reshape(40, 9).T
        _, vectors = np.linalg.eigh(flat @ flat.T)
        assert distance(candidate, vectors[:, -3:]) < 5e-14
        sv_true = np.linalg.svd(x.reshape(40, 9).T, compute_uv=False)
        sv_noisy = np.linalg.svd(flat, compute_uv=False)
        gamma = float(sv_true[2]-sv_true[3])
        close(gamma, row['gamma_true'])
        close(sv_noisy[2]-sv_noisy[3], row['gamma_noisy'])
        assert gamma > 0
        assert row['smallness'] == (4*np.sqrt(40)*delta <= gamma)
        bound = distance(true, ref) + 4*np.sqrt(40)*delta/gamma
        close(bound, row['data_locality_bound'])
        assert row['locality_from_data'] == (rho <= .5 and row['smallness'] and bound <= radius)
        initial, final, movement = distance(candidate, true), distance(recovered, true), distance(candidate, recovered)
        close(initial, row['initial_true_gap'])
        close(final, row['final_true_gap'])
        close(movement, row['recovery_distance'])
        rgap = distance(candidate, ref)
        close(rgap, row['reference_gap'])
        assert row['inside_reference_radius'] == (rgap <= radius)
        assert rgap <= bound+5e-14
        assert initial <= 4*np.sqrt(40)*delta/gamma+5e-14
        assert distance(recovered, conjugate(arr['conjugator_log'][i])) < 5e-14
        defect = closure(candidate)
        close(defect, row['initial_closure'])
        close(closure(recovered), row['final_closure'])
        assert closure(recovered) < 5e-14
        ratio = movement/(constant*defect)
        close(ratio, row['bound_ratio'], atol=2e-8)
        assert ratio < 1
        assert traces[i]['seed'] == row['seed']
        assert len(traces[i]['trace']) == row['iterations']
        close(traces[i]['trace'][-1]['step'], row['last_step'])
        close(constant*defect + 5/3*row['last_step'], row['finite_iterate_bound'])
        assert movement <= row['finite_iterate_bound']+5e-14
        reconstructed_ratios.append(ratio)
        reconstructed_gaps.append((initial, final))
    for group in summary['groups']:
        subset = [r for r in rows if r['noise_scale'] == group['noise_scale']]
        assert len(subset) == group['trials']
        assert sum(not r['converged'] for r in subset) == group['failures']
        for key in ['locality_from_data', 'inside_reference_radius', 'smallness']:
            assert sum(r[key] for r in subset) == group[key]
        assert sum(r['near_identity'] for r in subset) == group['common_neighborhood']
        for key in ['initial_true_gap', 'final_true_gap', 'initial_closure']:
            close(np.mean([r[key] for r in subset if r[key] is not None]), group['mean_'+key])
        close(max(r['bound_ratio'] for r in subset if r['bound_ratio'] is not None), group['max_bound_ratio'])
    return dict(status='passed', trials=len(rows), failures=sum(not r['converged'] for r in rows),
                data_locality_passes=sum(r['locality_from_data'] for r in rows),
                measured_locality_passes=sum(r['inside_reference_radius'] for r in rows),
                independent_max_ratio=max(reconstructed_ratios),
                method='Saved matrices; projector distances, covariance eigenspaces, exponentials and commutators. No experiment-runner imports.',
                limitations='Floating-point verification, not an interval proof or proof of B.3.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1]/'data/recovery/experiment_4/transformation_data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.data)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)
