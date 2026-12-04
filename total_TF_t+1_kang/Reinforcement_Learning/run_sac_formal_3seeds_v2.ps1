$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

foreach ($seed in 0..2) {
    $runDir = "TAC\\sac_formal_IATD_M2_cap600_seed${seed}_40k"
    if (Test-Path $runDir) {
        throw "Refusing to overwrite existing run directory: $runDir"
    }

    $arguments = @(
        'TAC\\train_iasm_operational_sac.py', 'train',
        '--preprocessed-dir', 'processed_posw_kx_mask_fp16_npy_shards_control_stratified_split240_30_30_t20_39',
        '--checkpoint', 'run_IASM_TaskDecoupled_M2_aggregate_D0_D1_ratealpha025_D2_val20_bs4_135epoch\\best_sparse_token_dual_output.pt',
        '--run-dir', $runDir,
        '--device', 'cuda:1', '--split', 'train', '--time-min', '20', '--time-max', '40', '--strict-time-window', '--horizon', '20',
        # Omit --raw-data-dir deliberately: the UTF-8 metadata provides the
        # source directory without PowerShell 5.1 corrupting Chinese paths.
        '--action-iw-min', '0', '--action-iw-max', '70', '--total-iw-cap', '600', '--max-iw-delta', '10',
        '--annual-discount', '0.1', '--total-steps', '40000', '--start-steps', '1000', '--update-after', '1000', '--update-every', '1',
        '--batch-size', '256', '--replay-size', '200000', '--hidden-dim', '256',
        '--actor-lr', '0.0003', '--critic-lr', '0.0003', '--alpha-lr', '0.0003', '--alpha', '0.2',
        '--gamma', '1.0', '--tau', '0.005', '--grad-clip-norm', '1.0', '--seed', "$seed",
        '--log-every', '500', '--save-every', '5000'
    )
    $process = Start-Process -FilePath 'python.exe' -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput "TAC\\sac_formal_v3_seed${seed}.stdout.log" `
        -RedirectStandardError "TAC\\sac_formal_v3_seed${seed}.stderr.log" -PassThru
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "SAC seed $seed failed with exit code $($process.ExitCode)."
    }
}
