"""One held-out view per process. Only this cell's public message is staged."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from blind_worker import np, restrict_io

stage = Path.cwd().resolve()
restrict_io(stage)
from control_model import predict

with np.load("request.npz", allow_pickle=False) as f:
    request = {k: f[k] for k in f.files}
model = json.loads(Path("model.json").read_text(encoding="utf-8"))
np.save("prediction.npy", predict(request, model), allow_pickle=False)
