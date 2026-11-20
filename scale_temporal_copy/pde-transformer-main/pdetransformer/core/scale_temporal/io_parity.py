"""随机张量 I/O 核对：原 PDE-T 形状+确定性；新模型同签名；训练窗 roundtrip。

用法（在 ``pde-transformer-main`` 下）::

    python -m pdetransformer.core.scale_temporal.io_parity
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise AssertionError(f'{name} contains non-finite values')


def _is_git_work_tree(cwd: Path) -> bool:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--is-inside-work-tree'],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return result.returncode == 0 and result.stdout.strip() == 'true'


def _check_backbone_untouched() -> None:
    src = Path(__file__).resolve().parents[1] / 'mixed_channels' / 'pde_transformer.py'
    repos = [
        Path(__file__).resolve().parents[3],  # pde-transformer-main
        Path(__file__).resolve().parents[4],  # workspace root
    ]
    for repo in repos:
        if not _is_git_work_tree(repo):
            continue
        rel = str(src.relative_to(repo)) if src.is_relative_to(repo) else str(src)
        result = subprocess.run(
            ['git', 'diff', '--exit-code', '--', rel],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            print('ok: pde_transformer.py has no local git diff')
            return
        raise AssertionError(
            f'pde_transformer.py is modified; this port must not touch the backbone.\n'
            f'{result.stdout}{result.stderr}'
        )
    print('skip git check: no git repository')


def main() -> int:
    _check_backbone_untouched()

    from pdetransformer.core.mixed_channels.pde_transformer import PDETransformer
    from pdetransformer.core.scale_temporal.model import ScaleTemporalTransformer

    torch.manual_seed(0)
    device = torch.device('cpu')
    x = torch.randn(2, 2, 128, 128, device=device)
    y = torch.tensor([0, 1], dtype=torch.long, device=device)

    backbone = PDETransformer(
        sample_size=128,
        in_channels=2,
        out_channels=2,
        type='PDE-S',
        patch_size=4,
        periodic=True,
        carrier_token_active=False,
    ).to(device).eval()

    with torch.no_grad():
        out1 = backbone(x, class_labels=y).sample
        out2 = backbone(x, class_labels=y).sample
    if tuple(out1.shape) != (2, 2, 128, 128):
        raise AssertionError(f'PDETransformer sample shape {tuple(out1.shape)} != (2, 2, 128, 128)')
    _assert_finite('PDETransformer.sample', out1)
    if not torch.allclose(out1, out2):
        raise AssertionError('PDETransformer is not deterministic on the same input')
    print('ok: PDETransformer I/O shape (2, 2, 128, 128) and allclose')

    st = ScaleTemporalTransformer(
        sample_size=128,
        in_channels=2,
        out_channels=2,
        patch_size=8,
        num_scales=3,
        num_frames=8,
        embed_dim=96,
        num_heads=4,
        depth=8,
        class_dropout_prob=0.0,
        max_constants=5,
        attn_bias_type='temporal_scale',
        use_kv_cache=True,
    ).to(device).eval()

    constants = torch.zeros(2, 5, device=device)
    with torch.no_grad():
        st_out = st(x, class_labels=y, constants_norm=constants).sample
    if tuple(st_out.shape) != tuple(out1.shape):
        raise AssertionError(
            f'ScaleTemporalTransformer sample {tuple(st_out.shape)} != {tuple(out1.shape)}'
        )
    _assert_finite('ScaleTemporalTransformer.sample', st_out)
    print('ok: ScaleTemporalTransformer same I/O shape, finite')

    cond_bd, cond_t, ca_kv = st._condition(y, constants, batch=2, device=device, dtype=x.dtype)
    if tuple(ca_kv.shape) != (2, 1 + st.max_constants, 96):
        raise AssertionError(f'ca_kv shape {tuple(ca_kv.shape)} != (2, 6, 96)')
    print(f'ok: ca_kv {tuple(ca_kv.shape)} = class + {st.max_constants} constants')

    window = torch.randn(2, 8, 2, 128, 128, device=device)
    with torch.no_grad():
        tokens = st.embed_window(window)
        shifted = st.bos.train_shift(tokens)
        win_out = st.forward_window(window, class_labels=y, constants_norm=constants)
    expected_len = 8 * st.l_frame
    if shifted.shape[1] != expected_len:
        raise AssertionError(
            f'BOS-shifted seq len {shifted.shape[1]} != T*L_frame={expected_len}'
        )
    if expected_len != 2048:
        raise AssertionError(f'expected T*L_frame=2048 for patch=8, K=3, got {expected_len}')
    if tuple(win_out.shape) != tuple(window.shape):
        raise AssertionError(
            f'forward_window {tuple(win_out.shape)} != {tuple(window.shape)}'
        )
    _assert_finite('forward_window', win_out)
    print(f'ok: forward_window {tuple(win_out.shape)}, BOS seq len {shifted.shape[1]}')
    print('io_parity passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
