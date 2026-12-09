import torch
import torch.nn as nn
from src.utils import set_seed
from torch.utils.data import TensorDataset, DataLoader

def make_autoencoder(in_dim: int, bottleneck: int) -> nn.Module:
    """Symmetric autoencoder with a parameterised bottleneck width.

    Architecture: in_dim → 2·b → 4·b → b → 4·b → 2·b → in_dim
    where b = bottleneck.
    """
    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim,         2 * bottleneck), nn.ReLU(),
                nn.Linear(2 * bottleneck, 4 * bottleneck), nn.ReLU(),
                nn.Linear(4 * bottleneck, bottleneck),     nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck,     4 * bottleneck), nn.ReLU(),
                nn.Linear(4 * bottleneck, 2 * bottleneck), nn.ReLU(),
                nn.Linear(2 * bottleneck, in_dim),
            )
        def forward(self, x):
            return self.decoder(self.encoder(x))
    return AE()


def train_autoencoder(X_tr, X_va, config: dict, verbose: bool = True):
    """Train one AE configuration. Returns (model, history, metrics_dict)."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model     = make_autoencoder(X_tr.shape[1], config["bottleneck"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn   = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr)),
        batch_size=config["batch_size"], shuffle=True
    )
    X_va_t = torch.from_numpy(X_va).to(device)

    hist = {"train": [], "valid": []}
    best_val, best_state = float("inf"), None
    patience_counter = 0

    for epoch in range(config["epochs"]):
        model.train()
        running = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            running += loss.item() * batch.size(0)
        tr_loss = running / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(X_va_t), X_va_t).item()

        hist["train"].append(tr_loss)
        hist["valid"].append(va_loss)

        if va_loss < best_val:
            best_val, best_state = va_loss, {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.get("patience", 15):
                if verbose: print(f"  early stop at epoch {epoch}")
                break

        if verbose and (epoch % 10 == 0 or epoch == config["epochs"] - 1):
            print(f"  epoch {epoch:3d}  train={tr_loss:.5f}  valid={va_loss:.5f}")

    model.load_state_dict(best_state)

    return model, hist, {
        "bottleneck":    config["bottleneck"],
        "lr":            config["lr"],
        "batch_size":    config["batch_size"],
        "epochs_run":    len(hist["train"]),
        "best_val":      best_val,
        "final_train":   hist["train"][-1],
        "train_val_gap": hist["train"][-1] - best_val,
    }



# ---------- AIT window models: every model has .loss(x) and .score(x) ----------

class Autoencoder(nn.Module):
    """Funnel autoencoder: in → hidden… → bottleneck → …hidden → in.
    loss  = mean squared reconstruction error over the batch (what training minimises).
    score = reconstruction error per window (the anomaly score)."""

    def __init__(self, in_dim: int, bottleneck: int = 16, hidden: tuple[int, ...] = (128, 64)):
        super().__init__()
        enc, d = [], in_dim
        for h in hidden:
            enc += [nn.Linear(d, h), nn.ReLU()]
            d = h
        enc.append(nn.Linear(d, bottleneck))          # no activation: the bottleneck can be any value
        dec, d = [], bottleneck
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.ReLU()]
            d = h
        dec.append(nn.Linear(d, in_dim))              # no activation: outputs are z-scores (can be negative)
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def score(self, x):
        return ((self(x) - x) ** 2).mean(dim=1)       # one error per window

    def loss(self, x):
        return self.score(x).mean()                   # one number for the batch


def fit(model: nn.Module, X_tr: np.ndarray, X_va: np.ndarray, lr: float = 1e-3, batch_size: int = 128,
        epochs: int = 200, patience: int = 15, weight_decay: float = 0.0, verbose: bool = True) -> dict:
    """Train any model with .loss(x) on normal windows. Early stopping on the validation loss;
    the best weights (lowest val loss) are restored at the end. Returns the loss history."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=batch_size, shuffle=True)
    X_va_t = torch.from_numpy(X_va)

    hist = {"train": [], "val": []}
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for (xb,) in loader:
            opt.zero_grad()
            loss = model.loss(xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            val = model.loss(X_va_t).item()
        hist["train"].append(total / len(X_tr))
        hist["val"].append(val)

        if val < best:
            best, best_state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"early stop at epoch {epoch} (best val {best:.4f})")
                break
        if verbose and epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train {hist['train'][-1]:.4f}  val {val:.4f}")

    model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def anomaly_scores(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Anomaly score of every window (higher = more anomalous)."""
    model.eval()
    return model.score(torch.from_numpy(X)).numpy()














# ---- end