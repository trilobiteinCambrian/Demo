"""Read a single CSV case in time blocks, preserving the original 17 channels."""
from pathlib import Path

import numpy as np
import pandas as pd

N_NODE = 78720
N_TIME = 120
COORDS = ["X", "Y", "Z"]
STATIC = ["单元深度", "孔隙度", "孔隙体积", "束缚水体积", "X方向渗透率",
          "Y方向渗透率", "Z方向渗透率", "节点类型编码", "净毛比"]
DYNAMIC = ["层注水量", "井底流压", "压力", "水饱和度", "层产水量", "层产油量",
           "t+1压力", "t+1水饱和度"]


def load_csv_case(static_csv, dynamic_csv):
    """Require T=0..119 blocks, each in exactly the static CSV node order."""
    for path in (static_csv, dynamic_csv):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    static = pd.read_csv(static_csv, usecols=COORDS + STATIC, dtype=np.float32)
    if len(static) != N_NODE:
        raise ValueError(f"Static nodes: expected {N_NODE}, got {len(static)}")
    xyz = static[COORDS].to_numpy()
    features = static[STATIC].to_numpy()
    if not np.isfinite(xyz).all() or not np.isfinite(features).all():
        raise ValueError("Non-finite values in static CSV")
    data = np.empty((1, N_NODE, N_TIME, 17), dtype=np.float32)
    data[0, :, :, :9] = features[:, None, :]
    count = 0
    with pd.read_csv(dynamic_csv, usecols=COORDS + ["T"] + DYNAMIC,
                     dtype=np.float32, chunksize=N_NODE) as reader:
        for t, frame in enumerate(reader):
            if t >= N_TIME or len(frame) != N_NODE:
                raise ValueError(f"Expected exactly {N_TIME} blocks of {N_NODE} rows")
            if not np.all(frame["T"].to_numpy() == t):
                raise ValueError(f"Block {t}: T must equal {t}")
            if not np.array_equal(frame[COORDS].to_numpy(), xyz):
                raise ValueError(f"Block {t}: node coordinates/order differ from static CSV")
            values = frame[DYNAMIC].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Block {t}: non-finite dynamic features")
            data[0, :, t, 9:] = values
            if t and not np.allclose(data[0, :, t - 1, 15:17],
                                     data[0, :, t, 11:13], rtol=0, atol=1e-5):
                raise ValueError(f"Block {t}: previous t+1 state differs from current state")
            count += 1
    if count != N_TIME:
        raise ValueError(f"Expected {N_TIME} time blocks, got {count}")
    print(f"CSV loaded: {dynamic_csv}; shape={data.shape}; case_id=0", flush=True)
    return data
