import os 
import time
import sys
import json 
import shutil 
import random 
import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
from scipy.io import loadmat 
from scipy.signal import butter, lfilter, filtfilt 
from collections import deque 
import torch 
from torch import nn 
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score
import torch.nn.functional as F
from copy import deepcopy


print("start")
subject =4
Fs = 1000.0
emg_fc_hz = 8.0
N_samples = 49650
passive_trials = [10,14,19]
Fs = 1000.0
M_fixed = 0.010115
B_fixed = 0.07428894

acc_filt_order = 1
acc_filt_cutoff = 30.0


env_trials = {
    "spring":   [5, 8, 12],
    "pendulum": [4, 11, 15],
    "inertia":  [6, 9, 13],
}
test_trials = {
    "spring":   [17],
    "pendulum": [18],
    "inertia":  [16],
}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



USE_INVVAR_ENV_WEIGHTS = True   # True/False switch (tau loss only)
INVVAR_EPS        = 1e-8
SIGMA_FLOOR_NM    = 1e-3
NORMALIZE_WEIGHTS = True

DELTA_EP_ENV_WEIGHTS = {
    "spring":   1.0,
    "pendulum": 1.0,
    "inertia":  1.0,
}


USE_K_EPEPDOT_TERM      = False
EP_POWER_LAMBDA         = 1e-6

USE_K_EP_THETADOT_TERM  = False
K_EP_THETADOT_LAMBDA    = 1e-6

USE_K_THETA_EPDOT_TERM  = False
K_THETA_EPDOT_LAMBDA    = 1e-6

USE_TAUDOT_XEP_TERM     = False
TAUDOT_XEP_LAMBDA        = 5e-5

USE_TAU_XEPDOT_TERM     = False
TAU_XEPDOT_LAMBDA        = 5e-5

USE_KDOT_Z2_TERM        = False
KDOT_POWER_LAMBDA       = 3e-5

USE_G_TERM              = True
G_LAMBDA                = 1
G_EPS                   = 2e-1
#   "mse"  -> mean(g_t^2)      
#   "mos"  -> (mean(g_t))^2    (mean-then-square, allows sign cancellation)
G_REDUCTION = "mos"   # or "mos"



#passive system id(ep transformer) (warm up)
# windowing
seq_len = 600
seq_stride = 50

# training
epochs = 50
lr = 1e-2
batch_size = 256
print_every = 10

# transformer
trans_d_model = 128
trans_nhead = 2
trans_nlayers = 4
trans_dim_ff = 128
trans_dropout = 0.1
posenc_max_len = 6000

# fine tune (joint transformer ep + k)

joint_len = 600
joint_stride = 100
joint_epochs = 50
joint_lr = 2e-3
joint_batch = 128



SAVE_ROOT = os.path.expanduser("~/Desktop/plot/realtime_seed_sweep_best_only_ep")  # same as before
SAVE_MODEL_WEIGHTS    = True
SAVE_TRAIN_TRIAL_DATA = True
SAVE_TEST_TRIAL_DATA  = True

# If you don’t have sweep/iters here, still keep same naming:
ITER_IDX = 0
SEED     = 0
UPDATE_BEST_DIR = True
def compute_invvar_env_weights_from_meta(env_meta_dict, env_order,
                                         eps=INVVAR_EPS, sigma_floor=SIGMA_FLOOR_NM,
                                         normalize=NORMALIZE_WEIGHTS):
    """
    Uses tau_h pooled across *training env trials* to compute:
      sigma_env = std(tau_h)
      w_env = 1/(sigma_env^2 + eps)
    Returns (sigmas, w_raw, w_norm)
    """
    sigmas = {}
    w_raw  = {}

    for env in env_order:
        tau_list = []
        for tr, d in env_meta_dict[env].items():
            tau_list.append(np.asarray(d["tau_h"]).ravel())

        if len(tau_list) == 0:
            sigmas[env] = float("nan")
            w_raw[env] = 1.0
            continue

        tau_cat = np.concatenate(tau_list, axis=0)
        sigma = float(np.std(tau_cat))
        if sigma_floor is not None:
            sigma = max(sigma, float(sigma_floor))

        w = 1.0 / (sigma * sigma + float(eps))
        sigmas[env] = sigma
        w_raw[env]  = w

    if normalize:
        w_mean = float(np.mean(list(w_raw.values())))
        w_norm = {k: (v / (w_mean + float(eps))) for k, v in w_raw.items()}
    else:
        w_norm = dict(w_raw)

    return sigmas, w_raw, w_norm
env_order = ["spring", "pendulum", "inertia"]
env_to_id = {e: i for i, e in enumerate(env_order)}

PATH_to_the_data = os.path.expanduser("~/Desktop/experiment-1/subject{subject}.mat")
muscle_names = ['bicepBrachii','pronatorTeres','brachioradialis','extensorCarpiRadialisLongus','extensorCarpiUlnaris',
                     'anconeus','flexorCarpiRadialis','flexorCarpiUlnaris']
def load_data(subject_num,trial_num,n_samples):
    path = PATH_to_the_data.format(subject=subject_num)
    S = loadmat(path)["S"][0,0]
    td = S["trial"][0,trial_num]["data"][0,0]

    #raw data 
    theta      = td["x"][0, 0].flatten().astype(np.float32)
    dtheta     = td["dx"][0, 0].flatten().astype(np.float32)
    ddtheta    = td["d2x"][0, 0].flatten().astype(np.float32)
    torque_env = td["torque"][0, 0].flatten().astype(np.float32)

    #raw emg data
    emg_list = []
    for i in muscle_names:
        buf = td[i][0,0].flatten().astype(np.float32)
        buf = np.nan_to_num(buf, nan=0.0, posinf=0.0, neginf=0.0)
        emg_list.append(buf)
    emg = np.vstack(emg_list)

    #get only last 10 cycles
    if n_samples is not None:
        theta      = theta[-n_samples:]
        dtheta     = dtheta[-n_samples:]
        ddtheta    = ddtheta[-n_samples:]
        torque_env = torque_env[-n_samples:]
        emg        = emg[:, -n_samples:]

    return emg, theta, dtheta, ddtheta, torque_env
def butter_env_fc(signal, fs, fc_hz):
    b, a = butter(1, fc_hz / (fs / 2))
    env = lfilter(b, a, np.abs(np.nan_to_num(signal)))
    return np.maximum(env, 0.0)

def make_envelopes(emg_arr, fs=Fs, fc=emg_fc_hz):
    return np.vstack([butter_env_fc(emg_arr[i], fs, fc) for i in range(emg_arr.shape[0])])


emg, theta, dtheta, ddtheta, torque_env = load_data(
    subject_num=4,
    trial_num=10,      
    n_samples=50000
)
emg_env = make_envelopes(emg, fs=Fs, fc=emg_fc_hz) 


def p95_from_passive(env_list):
    M = env_list[0].shape[0]
    p95 = np.zeros(M,dtype=np.float32)
    for m in range(M):
        cat = np.concatenate([env[m] for env in env_list],axis=0)
        p = np.percentile(cat,95)
        p95[m] = np.float32(max(p,1e-8))
    return p95
def normalize_by_p95(env, p95_vec):

    return np.clip(env / p95_vec.reshape(-1, 1), 0.0, None)

env_passive_list = []

for tr in passive_trials:
    emg_raw, theta, dtheta, ddtheta, torque_env = load_data(
        subject_num= subject,
        trial_num=tr,
        n_samples=N_samples
    )
    env_passive= make_envelopes(emg_raw,fs=Fs,fc=emg_fc_hz)
    env_passive_list.append(env_passive)
p95_vec= p95_from_passive(env_passive_list)


def normalize_trials_dict(subject_num, trials_dict, n_samples, p95_vec):

    out = {}
    for env_name, trials in trials_dict.items():
        out[env_name] = {}
        for tr in trials:
            emg_raw, theta, dtheta, ddtheta, torque_env = load_data(
                subject_num=subject_num,
                trial_num=tr,
                n_samples=n_samples
            )
            emg_env = make_envelopes(emg_raw, fs=Fs, fc=emg_fc_hz)      # (8, T)
            emg_env_norm = normalize_by_p95(emg_env, p95_vec)           # (8, T)
            out[env_name][tr] = emg_env_norm
    return out

def compute_tau_h(theta_deg, dtheta_deg, ddtheta_deg, torque_env,
                  fs=Fs, m_fixed=M_fixed, b_fixed=B_fixed,
                  accel_order=acc_filt_order, accel_cutoff=acc_filt_cutoff):
    theta_rad = np.radians(theta_deg.astype(np.float32))
    v_rad     = np.radians(dtheta_deg.astype(np.float32))
    nyq = 0.5 * fs
    wn  = accel_cutoff / nyq
    b, a = butter(accel_order, wn, btype="low")
    ddtheta_filt_deg = filtfilt(b, a, ddtheta_deg.astype(np.float32))
    a_rad = np.radians(ddtheta_filt_deg)

    tau_h = m_fixed * a_rad + b_fixed * v_rad - torque_env.astype(np.float32)
    return theta_rad.astype(np.float32), tau_h.astype(np.float32)



def build_trial_meta(subject_num, trials_dict, n_samples, p95_vec):

    meta = {}
    for env_name, trials in trials_dict.items():
        meta[env_name] = {}
        for tr in trials:
            emg_raw, theta_deg, dtheta_deg, ddtheta_deg, torque_env = load_data(
                subject_num=subject_num,
                trial_num=tr,
                n_samples=n_samples
            )

            X_all = make_envelopes(emg_raw, fs=Fs, fc=emg_fc_hz)   # (8,T)
            X_all = normalize_by_p95(X_all, p95_vec)               # (8,T)

            theta_rad, tau_h = compute_tau_h(theta_deg, dtheta_deg, ddtheta_deg, torque_env)

            meta[env_name][tr] = {
                "X_all": X_all.astype(np.float32),
                "theta_rad": theta_rad.astype(np.float32),
                "tau_h": tau_h.astype(np.float32),
                "theta_deg": theta_deg.astype(np.float32),
                "dtheta_deg": dtheta_deg.astype(np.float32),
                "ddtheta_deg": ddtheta_deg.astype(np.float32),
                "tau_env": torque_env.astype(np.float32),
            }
    return meta

env_meta  = build_trial_meta(subject, env_trials,  N_samples, p95_vec)
test_meta = build_trial_meta(subject, test_trials, N_samples, p95_vec)

if USE_INVVAR_ENV_WEIGHTS:
    sigmas_env, w_raw_env, w_norm_env = compute_invvar_env_weights_from_meta(
        env_meta, env_order,
        eps=INVVAR_EPS,
        sigma_floor=SIGMA_FLOOR_NM,
        normalize=NORMALIZE_WEIGHTS
    )

    print("\n[ENV WEIGHTS] computed from std(tau_h) using w = 1/(sigma^2 + eps)")
    for env in env_order:
        manual = float(DELTA_EP_ENV_WEIGHTS.get(env, 1.0))
        w_used = manual * float(w_norm_env[env])
        print(f"  {env:8s} | sigma={sigmas_env[env]:.6e} | w_raw={w_raw_env[env]:.6e} | "
              f"w_norm={w_norm_env[env]:.6e} | manual={manual:.3f} | w_used={w_used:.6e}")

    # store into each env trial dict
    for env in env_order:
        manual = float(DELTA_EP_ENV_WEIGHTS.get(env, 1.0))
        w_used = manual * float(w_norm_env[env])
        for tr in env_meta[env]:
            env_meta[env][tr]["w_env"] = np.float32(w_used)

else:
    print("\n[ENV WEIGHTS] using manual DELTA_EP_ENV_WEIGHTS only:")
    for env in env_order:
        w_used = float(DELTA_EP_ENV_WEIGHTS.get(env, 1.0))
        print(f"  {env:8s} | w_used={w_used:.6e}")
        for tr in env_meta[env]:
            env_meta[env][tr]["w_env"] = np.float32(w_used)

X_phys_list = []       # each: (T, 8)
theta_phys_list = []   # each: (T,)
rhs_phys_list = []     # each: (T,)  (this is tau_h)

for tr in passive_trials:
    emg_raw, theta_deg, dtheta_deg, ddtheta_deg, torque_env = load_data(
        subject_num=subject,
        trial_num=tr,
        n_samples=N_samples
    )

    # normalized EMG envelopes: (8, T)
    X_all = make_envelopes(emg_raw, fs=Fs, fc=emg_fc_hz)
    X_all = normalize_by_p95(X_all, p95_vec)

    # physics target: (T,)
    theta_rad, tau_h = compute_tau_h(theta_deg, dtheta_deg, ddtheta_deg, torque_env)

    # convert to time-major input for the model: (T, 8)
    X_trial = X_all.T.astype(np.float32)

    # strict checks (no trimming)
    assert X_trial.shape[0] == theta_rad.shape[0], f"passive tr{tr}: X vs theta mismatch"
    assert X_trial.shape[0] == tau_h.shape[0],     f"passive tr{tr}: X vs tau_h mismatch"

    X_phys_list.append(X_trial)
    theta_phys_list.append(theta_rad.astype(np.float32))
    rhs_phys_list.append(tau_h.astype(np.float32))



def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _clear_dir(path: str):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

def _timestamp() -> str:
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

def _subject_dir(subject_num: int) -> str:
    return os.path.join(SAVE_ROOT, f"S{subject_num:02d}")

def _run_dir(subject_num: int, iteration_idx: int, seed: int) -> str:
    return os.path.join(_subject_dir(subject_num), f"iter{iteration_idx:03d}_seed{seed:d}")

def _best_dir(subject_num: int) -> str:
    return os.path.join(_subject_dir(subject_num), "best")

def _save_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def _save_npz(path: str, **kwargs):
    np.savez_compressed(path, **kwargs)

def _state_dict_cpu(model: nn.Module) -> dict:
    sd = model.state_dict()
    out = {}
    for k, v in sd.items():
        out[k] = v.detach().cpu() if torch.is_tensor(v) else v
    return out

def _save_models_pt(path: str, ep_baseline: nn.Module, ep_joint: nn.Module, k_model: nn.Module, extra: dict):
    pack = {
        "ep_baseline_state": _state_dict_cpu(ep_baseline),
        "ep_joint_state": _state_dict_cpu(ep_joint),
        "k_model_state": _state_dict_cpu(k_model),
        "extra": extra,
    }
    torch.save(pack, path)

def _save_best_payload(subject_num: int, iteration_idx: int, seed: int, payload: dict, update_best_dir: bool = True):
    subj_dir = _subject_dir(subject_num)
    _ensure_dir(subj_dir)

    run_dir  = _run_dir(subject_num, iteration_idx, seed)
    best_dir = _best_dir(subject_num)

    _clear_dir(run_dir)
    if update_best_dir:
        _clear_dir(best_dir)

    # 1) meta
    meta = payload.get("meta", {})
    _save_json(os.path.join(run_dir, "meta.json"), meta)
    if update_best_dir:
        _save_json(os.path.join(best_dir, "meta.json"), meta)

    # 2) models
    if SAVE_MODEL_WEIGHTS:
        _save_models_pt(os.path.join(run_dir, "models.pt"),
                        payload["ep_baseline"], payload["ep_joint"], payload["k_model"],
                        payload.get("extra", {}))
        if update_best_dir:
            _save_models_pt(os.path.join(best_dir, "models.pt"),
                            payload["ep_baseline"], payload["ep_joint"], payload["k_model"],
                            payload.get("extra", {}))

    # 3) normalization
    norm = payload.get("norm", {})
    if norm:
        _save_npz(os.path.join(run_dir, "normalization.npz"), **norm)
        if update_best_dir:
            _save_npz(os.path.join(best_dir, "normalization.npz"), **norm)

    # 4) train trials
    if SAVE_TRAIN_TRIAL_DATA:
        for trd in payload.get("train_trials", []):
            env = trd["env"]
            tr  = trd["trial"]
            fname = f"TRAIN_{env}_tr{tr}_S{subject_num:02d}_iter{iteration_idx:03d}_seed{seed}.npz"

            pack = dict(
                subject=np.int32(subject_num),
                iteration=np.int32(iteration_idx),
                seed=np.int32(seed),
                env=np.array(env),
                trial=np.int32(tr),

                t=trd["t"].astype(np.float32),
                theta=trd["theta"].astype(np.float32),
                tau_h=trd["tau_h"].astype(np.float32),
                tau_pred=trd["tau_pred"].astype(np.float32),
                ep_base=trd["ep_base"].astype(np.float32),
                ep_final=trd["ep_final"].astype(np.float32),
                k_final=trd["k_final"].astype(np.float32),
                r2=np.float32(trd["r2"]),
            )

            # OPTIONAL: extra loss diagnostics (additive, won’t break old loaders)
            if "loss_extra" in trd: pack["loss_extra"] = np.float32(trd["loss_extra"])
            if "loss_tau" in trd:   pack["loss_tau"]   = np.float32(trd["loss_tau"])
            if "loss_total" in trd: pack["loss_total"] = np.float32(trd["loss_total"])

            _save_npz(os.path.join(run_dir, fname), **pack)
            if update_best_dir:
                _save_npz(os.path.join(best_dir, fname), **pack)

    # 5) test trials
    if SAVE_TEST_TRIAL_DATA:
        for ted in payload.get("test_trials", []):
            env = ted["env"]
            tr  = ted["trial"]
            fname = f"TEST_{env}_tr{tr}_S{subject_num:02d}_iter{iteration_idx:03d}_seed{seed}.npz"

            pack = dict(
                subject=np.int32(subject_num),
                iteration=np.int32(iteration_idx),
                seed=np.int32(seed),
                env=np.array(env),
                trial=np.int32(tr),

                t=ted["t"].astype(np.float32),
                theta=ted["theta"].astype(np.float32),
                tau_h=ted["tau_h"].astype(np.float32),
                tau_pred=ted["tau_pred"].astype(np.float32),
                ep_base=ted["ep_base"].astype(np.float32),
                ep_final=ted["ep_final"].astype(np.float32),
                k_final=ted["k_final"].astype(np.float32),
                r2=np.float32(ted["r2"]),
            )

            if "loss_extra" in ted: pack["loss_extra"] = np.float32(ted["loss_extra"])
            if "loss_tau" in ted:   pack["loss_tau"]   = np.float32(ted["loss_tau"])
            if "loss_total" in ted: pack["loss_total"] = np.float32(ted["loss_total"])

            _save_npz(os.path.join(run_dir, fname), **pack)
            if update_best_dir:
                _save_npz(os.path.join(best_dir, fname), **pack)

    if update_best_dir:
        with open(os.path.join(best_dir, "BEST_POINTER.txt"), "w", encoding="utf-8") as f:
            f.write(f"Best so far saved from: {run_dir}\n")

    return run_dir, (best_dir if update_best_dir else None)


def compute_extra_loss_from_sequences(theta, ep_final, k_final, tau_pred, Fs, opts):

    dt = 1.0 / Fs

    theta_prev = theta[:-1]
    theta_dot  = (theta[1:] - theta_prev) / dt

    ep_prev = ep_final[:-1]
    ep_dot  = (ep_final[1:] - ep_prev) / dt

    k_prev = k_final[:-1]
    k_dot  = (k_final[1:] - k_prev) / dt

    tau_prev = tau_pred[:-1]
    tau_dot  = (tau_pred[1:] - tau_prev) / dt

    z_prev = (ep_prev - theta_prev)

    def mse_sq(x):
        x = np.asarray(x, dtype=np.float32)
        return float(np.mean(x * x)) if x.size > 0 else float("nan")

    loss_extra = 0.0

    if opts["USE_K_EPEPDOT_TERM"]:
        raw = k_prev * (ep_prev * ep_dot)
        loss_extra += opts["EP_POWER_LAMBDA"] * mse_sq(raw)

    if opts["USE_K_EP_THETADOT_TERM"]:
        raw = k_prev * (ep_prev * theta_dot)
        loss_extra += opts["K_EP_THETADOT_LAMBDA"] * mse_sq(raw)

    if opts["USE_K_THETA_EPDOT_TERM"]:
        raw = k_prev * (theta_prev * ep_dot)
        loss_extra += opts["K_THETA_EPDOT_LAMBDA"] * mse_sq(raw)

    if opts["USE_TAUDOT_XEP_TERM"]:
        raw = tau_dot * ep_prev
        loss_extra += opts["TAUDOT_XEP_LAMBDA"] * mse_sq(raw)

    if opts["USE_TAU_XEPDOT_TERM"]:
        raw = tau_prev * ep_dot
        loss_extra += opts["TAU_XEPDOT_LAMBDA"] * mse_sq(raw)

    if opts["USE_KDOT_Z2_TERM"]:
        raw = 0.5 * k_dot * (z_prev ** 2)
        loss_extra += opts["KDOT_POWER_LAMBDA"] * mse_sq(raw)

    if opts["USE_G_TERM"]:
        inv_k = 1.0 / (k_prev + opts["G_EPS"])
        d_invk_dt = -k_dot * (inv_k ** 2)
        g_raw = (
            0.5 * (tau_prev * tau_dot) * inv_k
            + 0.5 * d_invk_dt * (tau_prev ** 2)
            + tau_prev * theta_dot
        )
        loss_extra += opts["G_LAMBDA"] * mse_sq(g_raw)

    return float(loss_extra)

class PhysicsSeqDataset(Dataset):

    def __init__(self, X_list, theta_list, rhs_list, seq_len, stride):
        self.X = []
        self.theta = []
        self.rhs = []
        ## here we are converting data into windowed data
        for X_full, th_full, rhs_full in zip(X_list, theta_list, rhs_list):
            T = X_full.shape[0]
            assert th_full.shape[0] == T
            assert rhs_full.shape[0] == T

            if T < seq_len:
                continue

            for start in range(0, T - seq_len + 1, stride):
                end = start + seq_len
                self.X.append(X_full[start:end].astype(np.float32))
                self.theta.append(th_full[start:end].astype(np.float32))
                self.rhs.append(rhs_full[start:end].astype(np.float32))

        if len(self.X) == 0:
            raise RuntimeError("PhysicsSeqDataset is empty. Reduce seq_len or check trial length.")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),      # (L,8)
            torch.from_numpy(self.theta[idx]),  # (L,)
            torch.from_numpy(self.rhs[idx]),    # (L,)
        )

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=posenc_max_len):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(1))  # (max_len,1,d)

    def forward(self, x):  # x: (T,B,d)
        T = x.size(0)
        if T > self.pe.size(0):
            raise ValueError(f"Sequence length {T} exceeds posenc_max_len {self.pe.size(0)}")
        return x + self.pe[:T]

def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

class EPTransformerNet(nn.Module):
    def __init__(self, in_dim=8, d_model=trans_d_model):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=trans_nhead,
            dim_feedforward=trans_dim_ff,
            dropout=trans_dropout,
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=trans_nlayers)
        self.posenc = PositionalEncoding(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (B,T,8)
        x = self.input_proj(x)      # (B,T,d)
        x = x.transpose(0, 1)       # (T,B,d)
        x = self.posenc(x)
        T = x.size(0)
        m = causal_mask(T, x.device)
        x = self.encoder(x, mask=m)
        x = self.out(x)             # (T,B,1)
        x = x.transpose(0, 1)       # (B,T,1)
        return x.squeeze(-1)        # (B,T)

def train_ep_physics(X_list, theta_list, rhs_list):
    ds = PhysicsSeqDataset(X_list, theta_list, rhs_list, seq_len=seq_len, stride=seq_stride)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    ep_model = EPTransformerNet(in_dim=8).to(device)

    # learn scalar K (positive) via logK
    logK = torch.nn.Parameter(torch.tensor(np.log(0.45), dtype=torch.float32, device=device))

    opt = torch.optim.Adam(list(ep_model.parameters()) + [logK], lr=lr)

    for epoch in range(1, epochs + 1):
        ep_model.train()
        total = 0.0
        n = 0

        for Xb, thetab, rhsb in loader:
            Xb = Xb.to(device)           # (B,L,8)
            thetab = thetab.to(device)   # (B,L)
            rhsb = rhsb.to(device)       # (B,L)

            opt.zero_grad()

            ep_hat = ep_model(Xb)        # (B,L)
            K_val = torch.exp(logK)      # scalar
            tau_model = K_val * (ep_hat - thetab)

            loss = F.mse_loss(tau_model, rhsb)
            loss.backward()
            opt.step()

            total += float(loss.item()) * Xb.size(0)
            n += Xb.size(0)

        if (epoch % print_every == 0) or (epoch == 1) or (epoch == epochs):
            K_curr = float(torch.exp(logK).detach().cpu().item())
            print(f"[EP][epoch {epoch:03d}] mse={total/max(1,n):.6e} | K_passive={K_curr:.6f}")

    K_passive = float(torch.exp(logK).detach().cpu().item())
    ep_model.eval()
    return ep_model, K_passive

ep_model, K_passive = train_ep_physics(X_phys_list, theta_phys_list, rhs_phys_list)
print(f"\nTrained passive EP model. Learned K_passive = {K_passive:.6f} Nm/rad\n")

# keep a frozen copy as baseline EP (used later as EP_base)
ep_baseline = deepcopy(ep_model).to(device).eval()




class KTransformerNet(nn.Module):
    def __init__(self, in_dim=8, d_model=32):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=2,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.posenc = PositionalEncoding(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (B,T,8)
        x = self.input_proj(x)      # (B,T,d)
        x = x.transpose(0, 1)       # (T,B,d)
        x = self.posenc(x)
        T = x.size(0)
        m = causal_mask(T, x.device)
        x = self.encoder(x, mask=m)
        x = self.out(x)             # (T,B,1)
        x = x.transpose(0, 1)       # (B,T,1)
        x = F.softplus(x)           # ensure K >= 0
        return x.squeeze(-1)        # (B,T)

class EnvWindowDataset(Dataset):

    def __init__(self, env_meta, env_order, win_len, stride):
        self.items = []
        self.env_meta = env_meta
        self.env_order = env_order
        self.win_len = int(win_len)
        self.stride = int(stride)

        for env_name in env_order:
            for tr, d in env_meta[env_name].items():
                T = d["X_all"].shape[1]
                assert d["theta_rad"].shape[0] == T
                assert d["tau_h"].shape[0] == T
                if T < self.win_len:
                    continue
                for start in range(0, T - self.win_len + 1, self.stride):
                    self.items.append((env_name, tr, start))

        if len(self.items) == 0:
            raise RuntimeError("EnvWindowDataset is empty. Reduce joint_len or check env trial lengths.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        env_name, tr, start = self.items[idx]
        d = self.env_meta[env_name][tr]
        end = start + self.win_len

        X_all = d["X_all"][:, start:end].T.astype(np.float32)  # (L,8)
        theta = d["theta_rad"][start:end].astype(np.float32)   # (L,)
        tau_h = d["tau_h"][start:end].astype(np.float32)       # (L,)

        env_id = np.int64(env_to_id[env_name])
        w_env  = np.float32(d.get("w_env", 1.0))

        return (
            torch.from_numpy(X_all),
            torch.from_numpy(theta),
            torch.from_numpy(tau_h),
            torch.tensor(w_env, dtype=torch.float32),
            torch.tensor(env_id, dtype=torch.int64),
        )

def train_joint_ep_k(ep_model, env_meta):
    ds = EnvWindowDataset(env_meta, env_order, win_len=joint_len, stride=joint_stride)
    loader = DataLoader(ds, batch_size=joint_batch, shuffle=True, drop_last=False)

    k_model = KTransformerNet(in_dim=8, d_model=32).to(device)

    opt = torch.optim.Adam(list(ep_model.parameters()) + list(k_model.parameters()), lr=joint_lr)

    for epoch in range(1, joint_epochs + 1):
        ep_model.train()
        k_model.train()

        total = 0.0
        n = 0

        for X_all_win, theta_win, tau_h_win, w_env, env_id in loader:
            X_all_win = X_all_win.to(device)        # (B,L,8)
            theta_win = theta_win.to(device)        # (B,L)
            tau_h_win = tau_h_win.to(device)        # (B,L)

            opt.zero_grad()

            ep_hat = ep_model(X_all_win)            # (B,L)
            K_hat  = k_model(X_all_win)             # (B,L)
            tau_pred = K_hat * (ep_hat - theta_win) # (B,L)

            # -------------------------
            # Torque loss (ALWAYS ON) -- env-weighting applies ONLY here
            # -------------------------
            err2 = (tau_pred - tau_h_win) ** 2          # (B,L)
            L_tau_b = err2.mean(dim=1)                 # (B,) per-window

            if USE_INVVAR_ENV_WEIGHTS:
                w_env = w_env.to(device)               # (B,)
                w_sum = w_env.sum() + 1e-8
                L_tau = (w_env * L_tau_b).sum() / w_sum
            else:
                L_tau = L_tau_b.mean()

            # -------------------------
            # Optional terms (NOT env-weighted)
            # Use dt = 1/Fs because you are not downsampling here.
            # -------------------------
            dt = 1.0 / Fs

            theta_prev = theta_win[:, :-1]
            theta_dot  = (theta_win[:, 1:] - theta_prev) / dt

            ep_prev = ep_hat[:, :-1]
            ep_dot  = (ep_hat[:, 1:] - ep_prev) / dt

            k_prev = K_hat[:, :-1]
            k_dot  = (K_hat[:, 1:] - k_prev) / dt

            tau_prev = tau_pred[:, :-1]
            tau_dot  = (tau_pred[:, 1:] - tau_prev) / dt

            z_prev = (ep_prev - theta_prev)

            def _sq(x): return x ** 2

            L_extra = torch.tensor(0.0, device=device)

            # (D1) K(θEP * θ̇EP)
            if USE_K_EPEPDOT_TERM:
                raw = k_prev * (ep_prev * ep_dot)
                L_extra = L_extra + EP_POWER_LAMBDA * _sq(raw).mean()

            # (D2) K(θEP * θ̇)
            if USE_K_EP_THETADOT_TERM:
                raw = k_prev * (ep_prev * theta_dot)
                L_extra = L_extra + K_EP_THETADOT_LAMBDA * _sq(raw).mean()

            # (D3) K(θ * θ̇EP)
            if USE_K_THETA_EPDOT_TERM:
                raw = k_prev * (theta_prev * ep_dot)
                L_extra = L_extra + K_THETA_EPDOT_LAMBDA * _sq(raw).mean()

            # (E1) τ̇ * θEP
            if USE_TAUDOT_XEP_TERM:
                raw = tau_dot * ep_prev
                L_extra = L_extra + TAUDOT_XEP_LAMBDA * _sq(raw).mean()

            # (E2) τ * θ̇EP
            if USE_TAU_XEPDOT_TERM:
                raw = tau_prev * ep_dot
                L_extra = L_extra + TAU_XEPDOT_LAMBDA * _sq(raw).mean()

            # (F) 0.5 * K̇ * z^2
            if USE_KDOT_Z2_TERM:
                raw = 0.5 * k_dot * (z_prev ** 2)
                L_extra = L_extra + KDOT_POWER_LAMBDA * _sq(raw).mean()

            # (G) g(t) = (1/2K) τ τ̇ + (1/2) d/dt(1/K) τ^2 + τ θ̇
            if USE_G_TERM:
                inv_k = 1.0 / (k_prev + G_EPS)
                d_invk_dt = -k_dot * (inv_k ** 2)
                g_raw = (
                    0.5 * (tau_prev * tau_dot) * inv_k
                    + 0.5 * d_invk_dt * (tau_prev ** 2)
                    + tau_prev * theta_dot
                )  # shape: (B, L-1)

                if G_REDUCTION.lower() == "mse":
                    # square-per-sample then average over time+batch
                    g_loss = (g_raw ** 2).mean()

                elif G_REDUCTION.lower() == "mos":
                    # average over time first (signs can cancel), then square
                    # per-window mean: (B,)
                    g_mean_per_win = g_raw.mean(dim=1)
                    g_loss = (g_mean_per_win ** 2).mean()

                else:
                    raise ValueError(f"Unknown G_REDUCTION={G_REDUCTION}. Use 'mse' or 'mos'.")

                L_extra = L_extra + G_LAMBDA * g_loss

            # FINAL
            loss = L_tau + L_extra
            loss.backward()
            opt.step()

            total += float(loss.item()) * X_all_win.size(0)
            n += X_all_win.size(0)

        if (epoch % 10 == 0) or (epoch == 1) or (epoch == joint_epochs):
            print(f"[JOINT][epoch {epoch:03d}] mse={total/max(1,n):.6e}")

    ep_model.eval()
    k_model.eval()
    return ep_model, k_model

ep_model, k_model = train_joint_ep_k(ep_model, env_meta)
print("\nJoint EP+K training done.\n")


def r2_safe(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) < 2:
        return float("nan")
    return float(r2_score(y_true, y_pred))

@torch.no_grad()
def predict_full_sequence_ep(ep_model, X_all):
    """
    X_all: (8, T) numpy
    returns ep_hat: (T,) numpy
    """
    ep_model.eval()
    X = torch.from_numpy(X_all.T.astype(np.float32)).unsqueeze(0).to(device)  # (1,T,8)
    ep_hat = ep_model(X)[0].detach().cpu().numpy().astype(np.float32)         # (T,)
    return ep_hat

@torch.no_grad()
def predict_full_sequence_k(k_model, X_all):
    """
    X_all: (8, T) numpy
    returns k_hat: (T,) numpy
    """
    k_model.eval()
    X = torch.from_numpy(X_all.T.astype(np.float32)).unsqueeze(0).to(device)  # (1,T,8)
    k_hat = k_model(X)[0].detach().cpu().numpy().astype(np.float32)           # (T,)
    return k_hat

hist_len = seq_len   # you want 600-history; keep consistent

def r2_safe(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) < 2:
        return float("nan")
    return float(r2_score(y_true, y_pred))

@torch.no_grad()
def sliding_ep(ep_model, X_all, hist_len, win_batch=256):
    """
    Sliding-window EP prediction in batches to avoid OOM.

    X_all: (8,T) numpy
    returns ep_hat: (T,) numpy, zeros before t0=hist_len-1
    """
    ep_model.eval()
    T = X_all.shape[1]
    ep_hat = np.zeros(T, dtype=np.float32)
    t0 = hist_len - 1
    if T <= t0:
        return ep_hat

    # (T,8) on GPU
    X = torch.from_numpy(X_all.T.astype(np.float32)).to(device)

    # windows: W is a VIEW (no copy) but still huge in count
    W = X.unfold(0, hist_len, 1)  # shape is typically (N, 8, hist_len)

    # force to (N, hist_len, 8)
    if W.shape[1] == 8 and W.shape[2] == hist_len:
        W = W.transpose(1, 2).contiguous()  # (N, hist_len, 8)
    else:
        # if torch gives already (N, hist_len, 8), keep it
        W = W.contiguous()

    N = W.shape[0]

    # process windows in chunks
    out_last = torch.empty(N, device="cpu", dtype=torch.float32)

    for i in range(0, N, win_batch):
        j = min(i + win_batch, N)
        Wb = W[i:j]                 # (B, hist_len, 8)
        ep_seq = ep_model(Wb)        # (B, hist_len)
        out_last[i:j] = ep_seq[:, -1].detach().cpu()

    ep_hat[t0:] = out_last.numpy()
    return ep_hat
@torch.no_grad()
def sliding_ep_k_tau(ep_model, k_model, X_all, theta, hist_len, win_batch=256):
    """
    Sliding-window EP,K,tau prediction in batches to avoid OOM.

    X_all: (8,T) numpy
    theta: (T,) numpy
    returns ep_hat, k_hat, tau_hat (each (T,), zeros before t0)
    """
    ep_model.eval()
    k_model.eval()

    T = X_all.shape[1]
    ep_hat  = np.zeros(T, dtype=np.float32)
    k_hat   = np.zeros(T, dtype=np.float32)
    tau_hat = np.zeros(T, dtype=np.float32)

    t0 = hist_len - 1
    if T <= t0:
        return ep_hat, k_hat, tau_hat

    X = torch.from_numpy(X_all.T.astype(np.float32)).to(device)  # (T,8)
    W = X.unfold(0, hist_len, 1)                                 # (N,8,hist_len) usually

    # force to (N, hist_len, 8)
    if W.shape[1] == 8 and W.shape[2] == hist_len:
        W = W.transpose(1, 2).contiguous()
    else:
        W = W.contiguous()

    N = W.shape[0]

    ep_last_cpu = torch.empty(N, device="cpu", dtype=torch.float32)
    k_last_cpu  = torch.empty(N, device="cpu", dtype=torch.float32)

    for i in range(0, N, win_batch):
        j = min(i + win_batch, N)
        Wb = W[i:j]              # (B, hist_len, 8)

        ep_seq = ep_model(Wb)    # (B, hist_len)
        k_seq  = k_model(Wb)     # (B, hist_len)

        ep_last_cpu[i:j] = ep_seq[:, -1].detach().cpu()
        k_last_cpu[i:j]  = k_seq[:, -1].detach().cpu()

    ep_hat[t0:] = ep_last_cpu.numpy()
    k_hat[t0:]  = k_last_cpu.numpy()

    theta_f = theta.astype(np.float32)
    tau_hat[t0:] = k_hat[t0:] * (ep_hat[t0:] - theta_f[t0:])
    return ep_hat, k_hat, tau_hat

print("\n================ TEST (SLIDING WINDOW) ================\n")

r2_by_env = {}
for env_name in env_order:
    trials = list(test_trials.get(env_name, []))
    if len(trials) == 0:
        continue

    r2_list = []
    for tr in trials:
        d = test_meta[env_name][tr]
        X_all = d["X_all"]         # (8,T)
        theta = d["theta_rad"]     # (T,)
        tau_h = d["tau_h"]         # (T,)

        # strict checks (no trimming)
        T = X_all.shape[1]
        assert theta.shape[0] == T, f"TEST {env_name} tr{tr}: theta mismatch"
        assert tau_h.shape[0] == T, f"TEST {env_name} tr{tr}: tau_h mismatch"

        # baseline EP (EP_base)
        ep_base = sliding_ep(ep_baseline, X_all, hist_len=hist_len)

        # joint EP+K (EP_final, K_final, tau_pred)
        ep_final, k_final, tau_pred = sliding_ep_k_tau(ep_model, k_model, X_all, theta, hist_len=hist_len)

        # IMPORTANT: only score where predictions exist (after warmup)
        t0 = hist_len - 1
        r2 = r2_safe(tau_h[t0:], tau_pred[t0:])
        r2_list.append(r2)

        print(f"[TEST] {env_name:8s} tr{tr:02d} | R²(after warmup {t0}) = {r2:.4f}")

    r2_env = float(np.mean(r2_list)) if len(r2_list) else float("nan")
    r2_by_env[env_name] = r2_env
    print(f"[TEST] {env_name:8s} mean R² = {r2_env:.4f}\n")
mean_r2= float(np.mean([r2_by_env[e] for e in env_order if e in r2_by_env]))

# =========================
# BUILD + SAVE PAYLOAD (same structure)
# =========================
os.makedirs(SAVE_ROOT, exist_ok=True)

t0 = hist_len - 1  # warmup index used in your R²

loss_opts = dict(
    USE_K_EPEPDOT_TERM=USE_K_EPEPDOT_TERM, EP_POWER_LAMBDA=EP_POWER_LAMBDA,
    USE_K_EP_THETADOT_TERM=USE_K_EP_THETADOT_TERM, K_EP_THETADOT_LAMBDA=K_EP_THETADOT_LAMBDA,
    USE_K_THETA_EPDOT_TERM=USE_K_THETA_EPDOT_TERM, K_THETA_EPDOT_LAMBDA=K_THETA_EPDOT_LAMBDA,
    USE_TAUDOT_XEP_TERM=USE_TAUDOT_XEP_TERM, TAUDOT_XEP_LAMBDA=TAUDOT_XEP_LAMBDA,
    USE_TAU_XEPDOT_TERM=USE_TAU_XEPDOT_TERM, TAU_XEPDOT_LAMBDA=TAU_XEPDOT_LAMBDA,
    USE_KDOT_Z2_TERM=USE_KDOT_Z2_TERM, KDOT_POWER_LAMBDA=KDOT_POWER_LAMBDA,
    USE_G_TERM=USE_G_TERM, G_LAMBDA=G_LAMBDA, G_EPS=G_EPS,
)

# --- Build TEST payload list ---
payload_test_trials = []

for env_name in env_order:
    for tr in test_trials.get(env_name, []):
        d = test_meta[env_name][tr]
        X_all = d["X_all"]
        theta = d["theta_rad"]
        tau_h = d["tau_h"]

        ep_base = sliding_ep(ep_baseline, X_all, hist_len=hist_len)
        ep_final, k_final, tau_pred = sliding_ep_k_tau(ep_model, k_model, X_all, theta, hist_len=hist_len)

        # time vector
        T = X_all.shape[1]
        t = (np.arange(T, dtype=np.float32) / np.float32(Fs))

        # r2 after warmup
        r2 = r2_safe(tau_h[t0:], tau_pred[t0:])

        # extra loss diagnostics (optional)
        loss_tau = float(np.mean((tau_pred[t0:] - tau_h[t0:])**2)) if (T - t0) > 0 else float("nan")
        loss_extra = compute_extra_loss_from_sequences(theta, ep_final, k_final, tau_pred, Fs, loss_opts)
        loss_total = float(loss_tau + loss_extra) if np.isfinite(loss_tau) else float("nan")

        payload_test_trials.append(dict(
            env=env_name,
            trial=int(tr),
            t=t,
            theta=theta,
            tau_h=tau_h,
            tau_pred=tau_pred,
            ep_base=ep_base,
            ep_final=ep_final,
            k_final=k_final,
            r2=float(r2),

            # extra loss info (additive)
            loss_tau=loss_tau,
            loss_extra=loss_extra,
            loss_total=loss_total,
        ))

# --- Build TRAIN payload list (same fields) ---
payload_train_trials = []

for env_name in env_order:
    for tr in env_trials.get(env_name, []):
        d = env_meta[env_name][tr]
        X_all = d["X_all"]
        theta = d["theta_rad"]
        tau_h = d["tau_h"]

        ep_base = sliding_ep(ep_baseline, X_all, hist_len=hist_len)
        ep_final, k_final, tau_pred = sliding_ep_k_tau(ep_model, k_model, X_all, theta, hist_len=hist_len)

        T = X_all.shape[1]
        t = (np.arange(T, dtype=np.float32) / np.float32(Fs))
        r2 = r2_safe(tau_h[t0:], tau_pred[t0:])

        loss_tau = float(np.mean((tau_pred[t0:] - tau_h[t0:])**2)) if (T - t0) > 0 else float("nan")
        loss_extra = compute_extra_loss_from_sequences(theta, ep_final, k_final, tau_pred, Fs, loss_opts)
        loss_total = float(loss_tau + loss_extra) if np.isfinite(loss_tau) else float("nan")

        payload_train_trials.append(dict(
            env=env_name,
            trial=int(tr),
            t=t,
            theta=theta,
            tau_h=tau_h,
            tau_pred=tau_pred,
            ep_base=ep_base,
            ep_final=ep_final,
            k_final=k_final,
            r2=float(r2),

            loss_tau=loss_tau,
            loss_extra=loss_extra,
            loss_total=loss_total,
        ))

# --- meta.json (same idea as before, add loss config only) ---
meta = dict(
    subject=int(subject),
    iter=int(ITER_IDX),
    seed=int(SEED),
    timestamp=_timestamp(),
    r2_by_env={k: float(v) for k, v in r2_by_env.items()},
    mean_r2=float(mean_r2),
    warmup=int(t0),
    config=dict(
        Fs=float(Fs),
        hist_len=int(hist_len),
        seq_len=int(seq_len),
        joint_len=int(joint_len),
        joint_stride=int(joint_stride),
        USE_INVVAR_ENV_WEIGHTS=bool(USE_INVVAR_ENV_WEIGHTS),
        loss_options=loss_opts,  # <= this is your “extra loss info”
    )
)

norm = dict(
    p95=np.asarray(p95_vec, dtype=np.float32),
    fs=np.float32(Fs),
)

save_payload = dict(
    meta=meta,
    ep_baseline=ep_baseline,
    ep_joint=ep_model,
    k_model=k_model,
    extra=dict(K_passive=float(K_passive)),
    norm=norm,
    train_trials=payload_train_trials,
    test_trials=payload_test_trials,
)

run_dir, best_dir = _save_best_payload(
    int(subject), int(ITER_IDX), int(SEED),
    save_payload, update_best_dir=bool(UPDATE_BEST_DIR)
)

print(f"[SAVE] wrote run_dir:\n  {run_dir}")
if best_dir is not None:
    print(f"[SAVE] updated best_dir:\n  {best_dir}")

print("============== SUMMARY ==============")
for e in env_order:
    if e in r2_by_env:
        print(f"  {e:8s}: {r2_by_env[e]:.4f}")
print(f"  mean    : {mean_r2:.4f}")
print("=====================================\n")
