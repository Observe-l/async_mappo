"""Evaluate forecasting backbones adapted to scalar Scania RUL regression."""

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scania.train_rul import (
    ID, ROOT, TIME, eligible_readouts, fit_window_preprocessing, load_trajectories, vehicle_split, window_data,
)


UPSTREAM = ("FEDformer", "Autoformer", "Informer", "Pyraformer")
MULTIMODAL = ("TimeVLM", "TimeMRA")


class TemporalBlock(nn.Module):
    def __init__(self, method, length, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.method = method
        if method == "PATr":
            self.qk = nn.Linear(width, 2 * width)
            self.gates = nn.ModuleList([
                nn.Sequential(nn.Linear(length, 64), nn.ReLU(), nn.Linear(64, 64),
                              nn.ReLU(), nn.Linear(64, 2))
                for _ in range(heads)
            ])
        else:
            self.qk = nn.Conv1d(width, 2 * width, kernel_size=3)
            positions = torch.arange(length)
            lag = positions[:, None] - positions[None, :]
            power_of_two = (lag > 0) & ((lag & (lag - 1)) == 0)
            visible = (lag >= 0) & ((lag <= math.ceil(math.log2(length))) | power_of_two)
            self.register_buffer("visible", visible)
        self.value = nn.Linear(width, width)
        self.projection = nn.Linear(width, width)
        self.norm_attention = nn.LayerNorm(width)
        self.norm_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch, length, width = x.shape
        if self.method == "PATr":
            qk = self.qk(x)
        else:
            qk = self.qk(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        q, k = [item.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
                for item in qk.chunk(2, dim=-1)]
        v = self.value(x).reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
        if self.method == "PATr":
            weights = (q @ k.transpose(-1, -2) / math.sqrt(self.head_width)).softmax(dim=-1)
            attended = weights @ v
            gates = torch.stack([gate(weights[:, i].transpose(-1, -2))
                                 for i, gate in enumerate(self.gates)], dim=1).softmax(dim=-1)
            attended = gates[..., :1] * attended + gates[..., 1:] * v.mean(dim=2, keepdim=True)
        else:
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)
        x = self.norm_attention(x + self.dropout(self.projection(attended.transpose(1, 2).reshape(batch, length, width))))
        return self.norm_ffn(x + self.dropout(self.ffn(x)))


class TemporalRegressor(nn.Module):
    def __init__(self, method, features, length, width, heads, blocks):
        super().__init__()
        self.method = method
        self.input_projection = nn.Linear(features, width)
        self.position = nn.Parameter(torch.empty(1, length, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*(TemporalBlock(method, length, width, heads) for _ in range(blocks)))
        self.output = nn.Linear(width, 1)

    def forward(self, x):
        h = self.blocks(self.input_projection(x) + self.position)
        pooled = h.mean(dim=1) if self.method == "PATr" else h[:, -1]
        return self.output(pooled)


class TSLRegressor(nn.Module):
    def __init__(self, name, source, features, length, args):
        super().__init__()
        sys.path.insert(0, str(source.resolve()))
        module = importlib.import_module(f"models.{name}")
        configs = SimpleNamespace(
            task_name="classification", seq_len=length, label_len=length // 2,
            pred_len=1, enc_in=features, dec_in=features, c_out=features,
            num_class=1, d_model=args.width, d_ff=2 * args.width, n_heads=args.heads,
            e_layers=args.blocks, d_layers=1, dropout=0.1, activation="gelu",
            embed="timeF", freq="h", moving_avg=5, factor=1, distil=False,
        )
        self.backbone = module.Model(configs)

    def forward(self, x):
        visible = x.new_ones(x.shape[:2])
        return self.backbone(x, visible, None, None)


class TimeVLMRegressor(nn.Module):
    def __init__(self, source, features, args):
        super().__init__()
        sys.path.insert(0, str(source.resolve()))
        module = importlib.import_module("src.TimeVLM.model")
        # Keep a multi-dimensional fusion output before the final scalar RUL readout.
        config = SimpleNamespace(
            vlm_type="clip", gpu=0, use_gpu=True, finetune_vlm=False, use_mem_gate=True,
            patch_memory_size=100, patch_len=8, stride=4, padding=4, top_k=5,
            d_model=args.width, pred_len=4, seq_len=args.window, dropout=0.1,
            three_channel_image=True, image_size=56, periodicity=5, norm_const=0.4,
            learnable_image=True, save_images=False, content="Scania Component X telemetry",
        )
        self.backbone = module.Model(config)
        self.output = nn.Linear(4 * features, 1)
        bank = self.backbone.patch_memory_bank
        self.register_buffer("memory_bank", bank.patches)
        update = bank.update

        def update_during_training(patches):
            if self.training:
                update(patches)

        bank.update = update_during_training
        self.backbone.learnable_image_module.requires_grad_(False)

    @torch.no_grad()
    def cache_inputs(self, data, offsets, batch_size):
        # The upstream image path converts to uint8 before frozen CLIP; cache both embeddings.
        self.eval()
        manager = self.backbone.vlm_manager
        clip = manager.model
        image_processor = manager.processor.image_processor
        device = offsets.device
        ids = torch.arange(len(data[0]), device=device)
        prompt = self.backbone.text_augmented_learner(
            batch(data, ids[:1], offsets)[0].cpu(), self.backbone.config.content, 4, len(offsets)
        )
        text_tokens = manager.processor(text=prompt, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text = F.normalize(clip.get_text_features(**text_tokens).float(), dim=-1)
        collected = []
        for indices in ids.split(batch_size):
            x = batch(data, indices, offsets)[0]
            x, _, _ = self.backbone._normalize_input(x)
            images = self.backbone.vision_augmented_learner(x, 56, len(offsets), 5)
            pixels = image_processor(images=list(images.cpu()), input_data_format="channels_first",
                                     return_tensors="pt").pixel_values.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vision = F.normalize(clip.get_image_features(pixel_values=pixels).float(), dim=-1)
            collected.append(vision)
        return torch.cat(collected), text

    def forward(self, x, cached, ids):
        x, means, stdev = self.backbone._normalize_input(x)
        vision, text = cached
        outputs = self.backbone.forward_prediction(x, vision[ids], text.expand(len(x), -1))
        outputs = self.backbone._denormalize_output(outputs, means, stdev)
        return self.output(outputs.flatten(1))


class TimeMRARegressor(nn.Module):
    def __init__(self, source, features, args):
        super().__init__()
        sys.path.insert(0, str((source / "Long-term_Forecasting").resolve()))
        module = importlib.import_module("models.TimeMRA")
        variables = args.mra_variables or features
        self.input_projection = nn.Linear(features, variables) if variables != features else nn.Identity()
        config = SimpleNamespace(seq_len=args.window, pred_len=1, d_model=args.width, n_heads=args.heads,
                                 d_ff=2 * args.width, enc_in=variables, dropout=0.1,
                                 gpt_layers=args.mra_gpt_layers, pretrain=True, freeze=True)
        self.backbone = module.TimeMRA(config, torch.device("cuda"))
        llm = self.backbone.llm_encoder.llm
        llm.config.output_attentions = False
        llm.config.output_hidden_states = False
        llm.config.use_cache = False
        self.output = nn.Linear(variables, 1)

    @torch.no_grad()
    def initialize(self, data, offsets):
        # Estimate periods on causal training windows, with no concatenation across vehicles.
        ids = torch.arange(len(data[0]), device=offsets.device)
        amplitude = torch.zeros(len(offsets) // 2 + 1, device=offsets.device)
        for indices in ids.split(1024):
            x = self.input_projection(batch(data, indices, offsets)[0])
            amplitude += torch.fft.rfft(x, dim=1).abs().sum(dim=(0, 2))
        bins = (amplitude[1:].topk(3).indices + 1).tolist()
        self.backbone.periods = sorted({len(offsets) // index for index in bins}, reverse=True)
        self.eval()
        # The upstream modules create projections on their first call. Include those in AdamW.
        self(batch(data, ids[:2], offsets)[0])

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.output(self.backbone(self.input_projection(x)).squeeze(1)).float()

    def training_loss(self, mse):
        return self.backbone.compute_total_loss(mse)


def prepare(rows, prep, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in window_data(rows, prep))


def batch(data, indices, offsets):
    matrix, starts, target = data
    window_indices = torch.maximum(indices[:, None] + offsets, starts[indices, None])
    return matrix[window_indices], target[indices]


def fit_model(args, train_rows, columns, eval_rows, epochs, select_epoch):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    prep = fit_window_preprocessing(train_rows, columns, args.min_history_frames)
    train = prepare(train_rows, prep, device)
    evaluation = prepare(eval_rows, prep, device)
    if args.model == "TimeVLM":
        model = TimeVLMRegressor(args.model_source, len(columns), args)
    elif args.model == "TimeMRA":
        model = TimeMRARegressor(args.model_source, len(columns), args)
    elif args.model in UPSTREAM:
        model = TSLRegressor(args.model, args.tslib, len(columns), args.window, args)
    else:
        model = TemporalRegressor(args.model, len(columns), args.window, args.width, args.heads, args.blocks)
    model.to(device)
    offsets = torch.arange(1 - args.window, 1, device=device)
    train_cache = eval_cache = None
    if args.model == "TimeVLM":
        print("Caching frozen CLIP embeddings for the training and evaluation windows", flush=True)
        train_cache = model.cache_inputs(train, offsets, args.cache_batch_size)
        eval_cache = model.cache_inputs(evaluation, offsets, args.cache_batch_size)
        print("CLIP embeddings cached", flush=True)
    elif args.model == "TimeMRA":
        model.initialize(train, offsets)
        print(f"Initialized TimeMRA training periods: {model.backbone.periods}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    train_ids = torch.as_tensor(
        np.flatnonzero(eligible_readouts(train_rows, args.min_history_frames)), device=device,
    )
    eval_mask = eligible_readouts(eval_rows, args.min_history_frames)
    eval_ids = torch.as_tensor(np.flatnonzero(eval_mask), device=device)
    train_size = len(train_ids)
    if not len(eval_ids):
        raise ValueError("No evaluation readouts satisfy the minimum history")
    history = []
    best_epoch = 0
    best_rmse = float("inf")

    def forward(x, ids, cached):
        return model(x, cached, ids) if cached is not None else model(x)

    @torch.inference_mode()
    def predict():
        model.eval()
        z = torch.cat([forward(batch(evaluation, indices, offsets)[0], indices, eval_cache)
                       for indices in eval_ids.split(args.batch_size)]).flatten().cpu().numpy().astype(np.float64)
        return np.maximum(0, z * prep["target_scale"] + prep["target_mean"])

    for epoch in range(1, epochs + 1):
        model.train()
        sse = torch.zeros((), device=device)
        order = train_ids[torch.randperm(train_size, device=device)]
        for step, indices in enumerate(order.split(args.batch_size), 1):
            x, y = batch(train, indices, offsets)
            optimizer.zero_grad(set_to_none=True)
            mse = F.mse_loss(forward(x, indices, train_cache), y)
            loss = model.training_loss(mse) if args.model == "TimeMRA" else mse
            loss.backward()
            optimizer.step()
            sse += mse.detach() * len(indices)
            if args.model == "TimeMRA" and step % 500 == 0:
                print(f"Epoch {epoch}, batch {step}/{math.ceil(train_size / args.batch_size)}", flush=True)
        record = {"epoch": epoch, "train_mse_standardized": sse.item() / train_size}
        if select_epoch:
            prediction = predict()
            error = prediction - eval_rows.loc[eval_mask, "rul"].to_numpy()
            rmse = float(np.sqrt(np.mean(error ** 2)))
            if not np.isfinite(rmse):
                raise RuntimeError("Validation RMSE is not finite")
            record["validation_rmse"] = rmse
            if rmse < best_rmse:
                best_epoch, best_rmse = epoch, rmse
        history.append(record)
        print(json.dumps(record), flush=True)
        if select_epoch and epoch - best_epoch >= args.patience:
            break
    if select_epoch:
        return best_epoch, history, None
    return predict(), history, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(*UPSTREAM, "PATr", "LogTrans", *MULTIMODAL))
    parser.add_argument("--tslib", type=Path, default=Path("/tmp/scania-baselines/tslib"))
    parser.add_argument("--model-source", type=Path, help="Local upstream checkout for TimeVLM or TimeMRA")
    parser.add_argument("--cache-batch-size", type=int, default=128)
    parser.add_argument("--mra-gpt-layers", type=int, default=3)
    parser.add_argument("--mra-variables", type=int, help="Project telemetry to this many latent variables before TimeMRA")
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "results/scania_rul/gcpatr_complete_75_25/gcpatr/split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scania_rul/sequence_baselines_75_25")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--min-history-frames", type=int, default=1)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.min_history_frames < 1:
        parser.error("Minimum history frames must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required for this benchmark")
    if args.model in MULTIMODAL and args.model_source is None:
        parser.error("Use --model-source for a multimodal model")
    if args.mra_gpt_layers < 1 or (args.mra_variables is not None and args.mra_variables < 1):
        parser.error("TimeMRA layer count and latent variable count must be positive")
    if min(args.window, args.width, args.heads, args.blocks, args.batch_size, args.epochs, args.patience) <= 0 or args.width % args.heads:
        parser.error("Dimensions and training settings must be positive, and width must be divisible by heads")
    rows, columns = load_trajectories(args.dataset, complete_case_telemetry=True)
    train_ids, test_ids, fit_ids, val_ids = vehicle_split(rows[ID].unique(), args.seed, args.split)
    fit, val, train, test = (rows[rows[ID].isin(ids)] for ids in (fit_ids, val_ids, train_ids, test_ids))
    destination = args.output / args.model
    destination.mkdir(parents=True, exist_ok=False)
    print(f"{args.model}: {len(train_ids)} train and {len(test_ids)} test vehicles, {len(columns)} features", flush=True)
    best, validation_history, _ = fit_model(args, fit, columns, val, args.epochs, True)
    prediction, refit_history, model = fit_model(args, train, columns, test, best, False)
    test = test.loc[eligible_readouts(test, args.min_history_frames)]
    mse = float(np.mean((prediction - test["rul"].to_numpy()) ** 2))
    if not np.isfinite(mse):
        raise RuntimeError("Test MSE is not finite")
    metrics = {
        "model": args.model, "window": args.window, "features": len(columns), "width": args.width,
        "heads": args.heads, "blocks": args.blocks, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "test_vehicles": test[ID].nunique(), "test_windows": len(test), "best_epoch": best,
        "min_history_frames": args.min_history_frames,
        "validation_rmse": next(r["validation_rmse"] for r in validation_history if r["epoch"] == best),
        "test_mse": mse, "test_rmse": mse ** 0.5, "seed": args.seed,
    }
    if args.model == "TimeMRA":
        metrics.update(gpt_layers=args.mra_gpt_layers, latent_variables=args.mra_variables or len(columns),
                       training_periods=model.backbone.periods)
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    (destination / "history.json").write_text(json.dumps({"validation": validation_history, "refit": refit_history}, indent=2))
    test[[ID, TIME, "rul"]].assign(predicted_rul=prediction).to_csv(destination / "test_predictions.csv", index=False)
    torch.save(model.state_dict(), destination / "model.pt")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
