# 2D Gaussian mixture resource check

Ran a CPU microbenchmark to size the proposed first experiment. The inputs and targets
were random tensors. The backward loop did not update the model. Serialization used
in-memory buffers with the proposed output shapes. These timings cover isolated tensor
operations and exclude the sampler, full training loop, plots, and program startup.

```powershell
. .\env.ps1
@'
import io
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)
torch.manual_seed(42)
model = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64),
                      nn.SiLU(), nn.Linear(64, 2))
x, target = torch.randn(256, 3), torch.randn(256, 2)
def backward():
    model.zero_grad(set_to_none=True)
    nn.functional.mse_loss(model(x), target).backward()

for _ in range(10):
    backward()
start = perf_counter()
for _ in range(100):
    backward()
backward_seconds = perf_counter() - start

batch = torch.randn(5000, 3)
with torch.inference_mode():
    for _ in range(10):
        model(batch)
    start = perf_counter()
    for _ in range(100):
        model(batch)
    forward_seconds = perf_counter() - start

weights = io.BytesIO()
torch.save(model.state_dict(), weights)
rng = np.random.default_rng(42)
archive = io.BytesIO()
np.savez_compressed(archive, final=rng.standard_normal((2, 5000, 2), dtype=np.float32),
                    hal=rng.standard_normal((2, 5000, 100), dtype=np.float32))
print(json.dumps({
    "torch": str(torch.__version__),
    "seed": 42, "cpu_threads": torch.get_num_threads(),
    "forward_backward_100_batches_of_256_seconds": round(backward_seconds, 4),
    "forward_100_batches_of_5000_seconds": round(forward_seconds, 4),
    "serialized_weights_bytes": weights.getbuffer().nbytes,
    "compressed_synthetic_archive_bytes": archive.getbuffer().nbytes,
}))
'@ | python -
exit $LASTEXITCODE
```

```json
{"torch":"2.5.1+cu121","seed":42,"cpu_threads":2,"forward_backward_100_batches_of_256_seconds":0.053,"forward_100_batches_of_5000_seconds":0.0882,"serialized_weights_bytes":20424,"compressed_synthetic_archive_bytes":3779234}
```
