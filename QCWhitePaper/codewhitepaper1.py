
# DEEP WEIGHTED MONTE CARLO — FULL THESIS IMPLEMENTATION



import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. DATA LOADING & SURFACE CONSTRUCTION


S0 = 270.0
np.random.seed(42)
torch.manual_seed(42)

df = pd.read_excel("Day1DataCleared.xlsx")
df["trade_date"] = pd.to_datetime(df["trade_date"])
df["expiry"] = pd.to_datetime(df["expiry"])
df["T"] = (df["expiry"] - df["trade_date"]).dt.days / 365.0
df = df[df["T"] > 0]
df["dK"] = df["Strike"] - S0

surface = df.pivot_table(
    index="dK",
    columns="T",
    values="implied_vol",
    aggfunc="mean"
).sort_index().sort_index(axis=1)

surface = surface.interpolate(axis=0).interpolate(axis=1)
surface = surface.ffill().bfill()

base_surface = surface.values.astype(np.float64)
nK, nT = base_surface.shape

# ============================================================
# 2. SYNTHETIC MULTI-DAY HISTORY
# ============================================================

surf_mean = base_surface.mean()
surf_std = base_surface.std() + 1e-8
base_norm = (base_surface - surf_mean) / surf_std

U, S, Vt = np.linalg.svd(base_norm, full_matrices=False)

N_DAYS = 300
surfaces = []

for _ in range(N_DAYS):
    S_t = np.maximum(S + np.random.normal(0, 0.05, size=S.shape), 1e-4)
    surfaces.append(U @ np.diag(S_t) @ Vt)

X = np.array(surfaces).reshape(N_DAYS, -1)
X_mean, X_std = X.mean(), X.std() + 1e-8
Xn = (X - X_mean) / X_std
X_t = torch.tensor(Xn, dtype=torch.float32)

# ============================================================
# 3. AE & VAE MODELS
# ============================================================

LATENT_DIM = 3
INPUT_DIM = X_t.shape[1]

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(INPUT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, LATENT_DIM)
        )
        self.dec = nn.Sequential(
            nn.Linear(LATENT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, INPUT_DIM)
        )
    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(INPUT_DIM, 64),
            nn.ELU()
        )
        self.mu = nn.Linear(64, LATENT_DIM)
        self.logv = nn.Linear(64, LATENT_DIM)
        self.dec = nn.Sequential(
            nn.Linear(LATENT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, INPUT_DIM)
        )
    def forward(self, x):
        h = self.enc(x)
        mu, logv = self.mu(h), self.logv(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        return self.dec(z), mu, logv

ae, vae = AE(), VAE()

# ============================================================
# 4. TRAIN LATENT MODELS
# ============================================================

opt_ae = optim.Adam(ae.parameters(), 1e-3)
opt_vae = optim.Adam(vae.parameters(), 1e-3)

for _ in range(1500):
    rec, _ = ae(X_t)
    loss = ((rec - X_t) ** 2).mean()
    opt_ae.zero_grad(); loss.backward(); opt_ae.step()

    rec, mu, logv = vae(X_t)
    recon = ((rec - X_t) ** 2).mean()
    kl = -0.5 * torch.mean(1 + logv - mu**2 - logv.exp())
    loss = recon + 5e-5 * kl
    opt_vae.zero_grad(); loss.backward(); opt_vae.step()

# ============================================================
# 5. MONTE CARLO PATHS (BACHELIER)
# ============================================================

N_PATHS = 20000
DT = 1 / 252
T_MAX = surface.columns.max()
STEPS = int(T_MAX / DT)

Z = np.random.randn(N_PATHS, STEPS)
paths = S0 + np.cumsum(0.25 * np.sqrt(DT) * Z, axis=1)
ST = paths[:, -1]

# ============================================================
# 6. WEIGHT DECODER
# ============================================================

class WeightDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 64),
            nn.ELU(),
            nn.Linear(64, N_PATHS)
        )
    def forward(self, z):
        return torch.softmax(self.net(z), dim=1)

wd_ae, wd_vae = WeightDecoder(), WeightDecoder()

# ============================================================
# 7. ROBUST MULTI-STRIKE PRICE MATCHING (IMPROVED)
# ============================================================

STRIKES = [0.95*S0, S0, 1.05*S0]

target_prices = torch.tensor([
    np.mean(np.maximum(ST - K, 0)) for K in STRIKES
], dtype=torch.float32)

def martingale_loss(w):
    return torch.abs(torch.sum(w * torch.tensor(ST)) - S0)

def entropy_loss(w):
    return torch.sum(w * torch.log(w + 1e-10))

def train_wmc(latent, wd):
    opt = optim.Adam(wd.parameters(), 1e-2)

    for _ in range(1500):
        w = wd(latent)

        prices = []
        for K in STRIKES:
            payoff = torch.maximum(torch.tensor(ST - K), torch.tensor(0.0))
            prices.append(torch.sum(w * payoff))
        prices = torch.stack(prices)

        loss = (
            torch.mean((prices - target_prices)**2)
            + 0.1 * martingale_loss(w)
            + 0.01 * entropy_loss(w)
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

with torch.no_grad():
    _, z_ae = ae(X_t[:1])
    _, mu_vae, _ = vae(X_t[:1])

train_wmc(z_ae, wd_ae)
train_wmc(mu_vae, wd_vae)

# ============================================================
# 8. FINAL PRICING
# ============================================================

w_ae = wd_ae(z_ae).detach().numpy().flatten()
w_vae = wd_vae(mu_vae).detach().numpy().flatten()

payoffs = np.maximum(ST - S0, 0)
price_bach = np.mean(payoffs)
price_ae = np.sum(w_ae * payoffs)
price_vae = np.sum(w_vae * payoffs)

print("\n==== FINAL PRICES (ATM CALL) ====")
print(f"Bachelier MC : {price_bach:.6f}")
print(f"AE + WMC     : {price_ae:.6f}")
print(f"VAE + WMC    : {price_vae:.6f}")
#

# 9. LATENT SPACE + MARKET REGIMES
# ============================================================

with torch.no_grad():
    _, z_ae_all = ae(X_t)
    _, mu_vae_all, _ = vae(X_t)

z_ae_all = z_ae_all.numpy()
z_vae_all = mu_vae_all.numpy()

kmeans = KMeans(n_clusters=3, random_state=42)
regimes = kmeans.fit_predict(z_vae_all)

plt.figure(figsize=(6,5))
for r in range(3):
    plt.scatter(
        z_vae_all[regimes==r,0],
        z_vae_all[regimes==r,1],
        label=f"Regime {r+1}",
        alpha=0.6
    )
plt.xlabel("Latent dimension μ₁")
plt.ylabel("Latent dimension μ₂")
plt.title("VAE Latent Space Colored by Market Regimes")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 10. REGIME-AVERAGED SURFACES
# ============================================================

fig, axs = plt.subplots(1,3,figsize=(15,4))

for r in range(3):
    avg_surface = X[regimes==r].mean(axis=0).reshape(nK, nT)
    im = axs[r].imshow(avg_surface, aspect="auto", origin="lower")
    axs[r].set_title(f"Average Vol Surface — Regime {r+1}")
    axs[r].set_xlabel("Maturity index")
    axs[r].set_ylabel("Strike offset index")
    plt.colorbar(im, ax=axs[r], fraction=0.046)

plt.tight_layout()
plt.show()

# ============================================================
# 11. RELATIVE PRICING ERROR PLOT
# ============================================================

rel_err_ae = abs(price_ae - price_bach) / price_bach
rel_err_vae = abs(price_vae - price_bach) / price_bach

plt.figure(figsize=(8,4))
plt.bar(["AE + WMC", "VAE + WMC"], [rel_err_ae, rel_err_vae])
plt.ylabel("Relative pricing error")
plt.title("Relative Pricing Error vs Bachelier Benchmark")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 12. SUMMARY TABLE
# ============================================================

summary = pd.DataFrame({
    "Model": ["Bachelier MC", "AE + WMC", "VAE + WMC"],
    "ATM Call Price": [price_bach, price_ae, price_vae],
    "Relative Error": [0.0, rel_err_ae, rel_err_vae]
})

print("\n==== SUMMARY TABLE ====")
print(summary)

print("\n✅ FULL DEEP WMC + REGIME ANALYSIS COMPLETED")
# ============================================================
# 13. TIME EVOLUTION OF RECONSTRUCTION ERROR (MRAE)
# ============================================================

WINDOW = 5

with torch.no_grad():
    rec_ae_all, _ = ae(X_t)
    rec_vae_all, _, _ = vae(X_t)

# Denormalize
X_true = X_t.numpy() * X_std + X_mean
X_ae = rec_ae_all.numpy() * X_std + X_mean
X_vae = rec_vae_all.numpy() * X_std + X_mean

def mrae(true, pred):
    return np.mean(np.abs(true - pred) / (np.abs(true) + 1e-8), axis=1)

err_ae = mrae(X_true, X_ae)
err_vae = mrae(X_true, X_vae)


def rolling_mean(x, w):
    return np.convolve(x, np.ones(w)/w, mode="same")

err_ae_s = rolling_mean(err_ae, WINDOW)
err_vae_s = rolling_mean(err_vae, WINDOW)

plt.figure(figsize=(12,5))
plt.plot(err_ae_s * 100, color="red", label="AE reproduction error")
plt.plot(err_vae_s * 100, color="green", label="VAE reproduction error")
plt.plot(rolling_mean(np.std(X_true, axis=1), WINDOW) * 100,
         color="gray", alpha=0.4, label="5-day surface scatter")

plt.ylabel("Mean Relative Absolute Error [%]")
plt.xlabel("Synthetic trading day index")
plt.title("Time Evolution of Volatility Surface Reproduction Error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# ============================================================
## ============================================================
#
#
#v# ============================================================
# 14. BEST / MEDIAN / WORST RECONSTRUCTION VISUALIZATION
# ============================================================

# Use VAE reconstructions (same logic applies to AE if needed)

errors = err_vae  # already computed MRAE per surface

# Indices
best_idx = np.argmin(errors)
worst_idx = np.argmax(errors)
median_idx = np.argsort(errors)[len(errors)//2]

cases = {
    "Best": best_idx,
    "Median": median_idx,
    "Worst": worst_idx
}

fig = plt.figure(figsize=(14, 10))

plot_idx = 1
for name, idx in cases.items():

    true_surf = X_true[idx].reshape(nK, nT)
    recon_surf = X_vae[idx].reshape(nK, nT)

    rel_err = (recon_surf - true_surf) / (true_surf + 1e-8) * 100

    # --- Original surface ---
    ax = fig.add_subplot(3, 3, plot_idx, projection="3d")
    plot_idx += 1
    K_grid, T_grid = np.meshgrid(range(nK), range(nT), indexing="ij")
    ax.plot_surface(K_grid, T_grid, true_surf, cmap="plasma")
    ax.set_title(f"{name} case — Original IV")
    ax.set_xlabel("Strike index")
    ax.set_ylabel("Maturity index")
    ax.set_zlabel("Implied Vol")

    # --- Reconstructed surface ---
    ax = fig.add_subplot(3, 3, plot_idx, projection="3d")
    plot_idx += 1
    ax.plot_surface(K_grid, T_grid, recon_surf, cmap="plasma")
    ax.set_title(f"{name} case — Reconstructed IV")
    ax.set_xlabel("Strike index")
    ax.set_ylabel("Maturity index")
    ax.set_zlabel("Implied Vol")

    # --- Relative error heatmap ---
    ax = fig.add_subplot(3, 3, plot_idx)
    plot_idx += 1
    im = ax.imshow(rel_err, origin="lower", aspect="auto", cmap="inferno")
    ax.set_title(f"{name} case — Relative Error [%]")
    ax.set_xlabel("Maturity index")
    ax.set_ylabel("Strike index")
    plt.colorbar(im, ax=ax, fraction=0.046)

plt.suptitle("Best, Median, and Worst VAE Volatility Surface Reconstructions",
             fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

