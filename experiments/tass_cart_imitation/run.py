"""Collect demonstrations, train, evaluate, and replay the TASS imitation experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import threading
import time

import numpy as np
import psutil
import torch

from cart import run_episode
from model import CONDITIONS, ImitationPolicy


HERE = Path(__file__).resolve().parent
GIB = 1024**3


class BudgetExceeded(RuntimeError):
    pass


class Run:
    def __init__(self, config, output):
        self.config = config
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.root_process = psutil.Process()
        available = psutil.virtual_memory().available
        self.memory_limit = self.rss() + available * config["limits"]["available_ram_fraction"]
        self.free_floor = config["limits"]["minimum_free_ram_gib"] * GIB
        self.storage_limit = config["limits"]["storage_gib"] * GIB
        self.peak = 0
        self.started = self.last_report = time.monotonic()
        self.cancel = threading.Event()
        snapshot = output / "experiment.json"
        if snapshot.exists() and json.loads(snapshot.read_text(encoding="utf-8")) != config:
            raise ValueError("Output already has different settings. Use a new --output directory.")
        snapshot.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    def rss(self):
        total = self.root_process.memory_info().rss
        for child in self.root_process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return total

    def guard(self):
        if self.cancel.is_set():
            raise BudgetExceeded("작업 중단 요청")
        current = self.rss()
        self.peak = max(self.peak, current)
        if current >= self.memory_limit or psutil.virtual_memory().available < self.free_floor:
            raise BudgetExceeded(f"RAM 한도 접근 ({current / GIB:.2f} GiB)")

    def room(self, estimated):
        used = sum(file.stat().st_size for file in self.output.rglob("*") if file.is_file())
        if used + estimated > self.storage_limit or shutil.disk_usage(self.output).free < estimated:
            raise BudgetExceeded(f"저장 한도 접근 ({used / GIB:.2f} GiB 사용)")
        return used

    def progress(self, phase, condition, lanes, *, force=False, **fields):
        now = time.monotonic()
        settings = self.config["visualization"]
        if settings["console"] and (force or now - self.last_report >= settings["progress_seconds"]):
            self.last_report = now
            cells = {
                "단계": phase, "조건": condition, "병렬": lanes, "경과": f"{now-self.started:.1f}s",
                "RAM 현재/최대 GiB": f"{self.rss()/GIB:.2f}/{self.peak/GIB:.2f}", **fields,
            }
            message = " | ".join(f"{key} {value}" for key, value in cells.items())
            if sys.stdout.isatty():
                print("\r\033[2K" + message, end="\n" if force else "", flush=True)
            else:
                print(message, flush=True)

    def event(self, message):
        print(f"\n{message}", flush=True)

    def episode_file(self, path, arrays):
        self.room(sum(value.nbytes for value in arrays.values()) + 65536)
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def jobs(config, split):
    collection = config["collection"]
    settings = config["evaluation"] if split == "evaluation" else collection
    count = settings["episodes"] if split == "evaluation" else settings[f"{split}_episodes"]
    stages = settings["stages"] if split == "evaluation" else settings["train_stages"]
    stream = {"train": 0, "validation": 1, "evaluation": 2}[split]
    for index, sequence in enumerate(np.random.SeedSequence([config["seed"], stream]).spawn(count)):
        yield index, int(sequence.generate_state(1)[0]), stages[index % len(stages)]


def run_parallel(run, tasks, workers, execute):
    """Keep completed episodes and live renderers bounded by the worker count."""
    pending = iter(tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}

        def submit():
            task = next(pending, None)
            if task is not None:
                run.guard()
                active[pool.submit(execute, *task[1:])] = task[0]

        try:
            for _ in range(workers):
                submit()
            while active:
                future = next(as_completed(active))
                index = active.pop(future)
                yield index, future.result(), len(active)
                submit()
        except BaseException:
            run.cancel.set()
            for future in active:
                future.cancel()
            raise


def summarize(rows):
    steps = sum(row["steps"] for row in rows)
    return {
        "episodes": len(rows), "steps": steps,
        "tracking_rate": sum(row["tracked_steps"] for row in rows) / max(steps, 1),
        "mean_distance_error_m": sum(row["distance_error_sum"] for row in rows) / max(steps, 1),
        "collisions": sum(row["collisions"] for row in rows),
        "invalid_episodes": sum(row["invalid"] for row in rows),
    }


def collect(run):
    config = run.config
    workers = config["collection"]["workers"]
    for split in ("train", "validation"):
        directory = run.output / "data" / split
        directory.mkdir(parents=True, exist_ok=True)
        all_tasks = list(jobs(config, split))
        tasks = [task for task in all_tasks if not (directory / f"{task[0]:05}.npz").exists()]
        existing = len(all_tasks) - len(tasks)
        start = time.monotonic()
        rows = []
        for index, row, active in run_parallel(
            run, tasks, workers, lambda seed, stage: run_episode(config, seed, stage, run.guard),
        ):
            arrays = row.pop("arrays", None)
            rows.append(row)
            if row["invalid"] or arrays is None:
                run.event(f"시범 {split}/{index}: 비정상 출력으로 제외")
            else:
                run.episode_file(directory / f"{index:05}.npz", arrays)
            totals = summarize(rows)
            run.progress("수집", split, active, force=len(rows) == len(tasks), **{
                "완료": f"{existing+len(rows)-totals['invalid_episodes']}/{len(all_tasks)}",
                "스텝/s": f"{totals['steps']/max(time.monotonic()-start, 0.001):.1f}",
                "추종 유지율": f"{totals['tracking_rate']:.1%}", "충돌": totals["collisions"],
                "중단": totals["invalid_episodes"], "저장 GiB": f"{run.room(0)/GIB:.2f}",
            })
        if sum(path.is_file() for path in directory.glob("*.npz")) != len(all_tasks):
            raise RuntimeError(f"Incomplete {split} data. Run collect again to replace missing episodes.")


def sequences(files, device):
    examples = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            examples.append((torch.from_numpy(data["receptors"]), torch.from_numpy(data["actions"])))
    length = max(len(actions) for _, actions in examples)
    width = examples[0][0].shape[1]
    samples = torch.zeros((len(files), length, width))
    commands = torch.zeros((len(files), length, 2))
    mask = torch.zeros((len(files), length), dtype=torch.bool)
    for index, (receptors, actions) in enumerate(examples):
        steps = len(actions)
        samples[index, :steps], commands[index, :steps], mask[index, :steps] = receptors, actions, True
    return samples.to(device), commands.to(device), mask.to(device)


def model_for(run, condition, device, *, training=False):
    run.guard()
    if condition != "direct":
        config = run.config
        nodes = np.load(Path(config["circuit"]) / "body_ids.npy", mmap_mode="r").size
        edges = np.load(Path(config["circuit"]) / "indices.npy", mmap_mode="r").size
        settings = config["training"]
        # Conservative preflight for CSR creation and truncated recurrent activations.
        estimate = 32 * edges + 40 * nodes
        if training and condition == "joint":
            estimate += 28 * nodes * settings["batch_episodes"] * settings["sequence_length"]
        if estimate + run.rss() >= run.memory_limit:
            raise BudgetExceeded("예상 RAM이 한도를 넘습니다. 배치 또는 연속 스텝 수를 줄이세요.")
        if device.type == "cuda" and estimate > torch.cuda.mem_get_info(device)[0]:
            raise BudgetExceeded("예상 GPU 메모리가 가용량을 넘습니다. 배치 또는 연속 스텝 수를 줄이세요.")
    torch.manual_seed(run.config["seed"])
    return ImitationPolicy(run.config, condition, device)


def batches(files, size):
    for index in range(0, len(files), size):
        yield files[index:index + size]


@torch.no_grad()
def validation(run, model, files, device):
    error = steps = 0
    for group in batches(files, run.config["training"]["batch_episodes"]):
        run.guard()
        data, expected, mask = sequences(group, device)
        state = model.initial(len(group))
        for tick in range(data.shape[1]):
            state, predicted = model(state, data[:, tick])
            error += (predicted - expected[:, tick]).abs()[mask[:, tick]].sum().item()
        steps += int(mask.sum().item())
    return error / (2 * steps)


def checkpoint(run, path, model, optimizer, epoch, group, validation_mae):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "epoch": epoch, "group": group, "validation_mae": validation_mae}
    run.room(sum(t.numel() * t.element_size() for t in model.state_dict().values()) * 4 + 65536)
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    run.event(f"체크포인트 저장 {path.name} · 에폭 {epoch} · 다음 배치 {group}")


def train(run, condition, device):
    config, start = run.config, time.monotonic()
    settings = config["training"]
    files = {}
    for split in ("train", "validation"):
        directory = run.output / "data" / split
        files[split] = [directory / f"{index:05}.npz" for index, _, _ in jobs(config, split)]
        if not all(path.is_file() for path in files[split]):
            raise ValueError("Run collect first. Training and validation episodes are required.")
    model = model_for(run, condition, device, training=True)
    optimizer = model.optimizer(settings)
    path = run.output / f"{condition}.pt"
    first_epoch = first_group = total_steps = 0
    validation_mae = None
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch, first_group = saved["epoch"], saved["group"]
        validation_mae = saved["validation_mae"]
        del saved
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    batch_size = settings["batch_episodes"]
    for epoch in range(first_epoch, settings["epochs"]):
        order = np.random.default_rng([config["seed"], epoch]).permutation(len(files["train"]))
        groups = list(batches([files["train"][index] for index in order], batch_size))
        for group_index in range(first_group if epoch == first_epoch else 0, len(groups)):
            run.guard()
            group = groups[group_index]
            data, expected, mask = sequences(group, device)
            state = model.initial(len(group))
            for first in range(0, data.shape[1], settings["sequence_length"]):
                run.guard()
                stop = min(first + settings["sequence_length"], data.shape[1])
                outputs = []
                optimizer.zero_grad(set_to_none=True)
                for tick in range(first, stop):
                    state, predicted = model(state, data[:, tick])
                    outputs.append(predicted)
                errors = (torch.stack(outputs, dim=1) - expected[:, first:stop])[mask[:, first:stop]]
                loss = errors.square().mean()
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite imitation loss. Last complete checkpoint retained.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, settings["max_gradient_norm"], error_if_nonfinite=True)
                optimizer.step()
                if state is not None:
                    state = state.detach()
                steps = len(errors)
                total_steps += steps
                left, right = errors.detach().abs().mean(dim=0).tolist()
                run.progress("학습", condition, len(group), **{
                    "에폭": f"{epoch+1}/{settings['epochs']}", "배치": f"{group_index+1}/{len(groups)}",
                    "스텝/s": f"{total_steps/max(time.monotonic()-start, 0.001):.1f}",
                    "좌/우 MAE": f"{left:.4f}/{right:.4f}", "검증 MAE": validation_mae,
                    "체크포인트": path.name if path.exists() else "없음",
                })
                del outputs, errors, loss, predicted
            if (group_index + 1) % settings["checkpoint_every_batches"] == 0 or group_index + 1 == len(groups):
                checkpoint(run, path, model, optimizer, epoch, group_index + 1, validation_mae)
        validation_mae = validation(run, model, files["validation"], device)
        run.event(f"{condition}: 에폭 {epoch+1} 검증 MAE {validation_mae:.4f}")
        checkpoint(run, path, model, optimizer, epoch + 1, 0, validation_mae)
    return model


def write_csv(run, name, rows):
    if not rows:
        return
    run.room(65536 + 1024 * len(rows))
    with (run.output / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run, condition, device, workers, *, record=True):
    path = run.output / f"{condition}.pt"
    if not path.is_file():
        raise ValueError(f"Train {condition} before evaluation.")
    model = model_for(run, condition, device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    model.eval()
    config = run.config
    directory = run.output / "evaluation" / condition
    if record:
        directory.mkdir(parents=True, exist_ok=True)

    def episode(seed, stage):
        state = model.initial(1)

        @torch.no_grad()
        def action(receptors):
            nonlocal state
            state, command = model(state, torch.as_tensor(receptors, device=device)[None])
            return command[0].cpu().numpy()

        return run_episode(config, seed, stage, run.guard, action, record, workers == 1)

    tasks = list(jobs(config, "evaluation"))
    rows = []
    run.peak = run.rss()
    started = time.monotonic()
    for index, row, active in run_parallel(run, tasks, workers, episode):
        arrays = row.pop("arrays", None)
        rows.append(row)
        if row["invalid"]:
            run.event(f"평가 {condition}/{index}: 비정상 출력으로 정지")
        if record and arrays is not None:
            run.episode_file(directory / f"{index:05}.npz", arrays)
        totals = summarize(rows)
        run.progress("평가" if record else "벤치마크", condition, active,
                     force=len(rows) == len(tasks), **{
                         "완료": f"{len(rows)}/{len(tasks)}", "유지율": f"{totals['tracking_rate']:.1%}",
                         "거리 오차 m": f"{totals['mean_distance_error_m']:.3f}",
                         "충돌": totals["collisions"],
                         "단일 추론 ms": (f"{1000*sum(r['inference_seconds'] for r in rows)/max(totals['steps'], 1):.2f}"
                                        if workers == 1 else "단일 실행에서 측정"),
                     })
    summary = {"condition": condition, "workers": workers, **summarize(rows)}
    summary["steps_per_second"] = summary["steps"] / max(time.monotonic() - started, 0.001)
    summary["peak_ram_gib"] = run.peak / GIB
    if workers == 1:
        summary["single_inference_ms"] = 1000 * sum(row["inference_seconds"] for row in rows) / max(summary["steps"], 1)
    if record:
        write_csv(run, f"evaluation-{condition}.csv", rows)
    return summary


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in ("circuit", "arena", "output"):
        config[key] = str((path.parent / config[key]).resolve())
    positive = [
        config["collection"][key] for key in ("train_episodes", "validation_episodes", "workers")
    ] + [
        config["training"][key] for key in ("epochs", "batch_episodes", "sequence_length", "checkpoint_every_batches")
    ] + [
        config["evaluation"][key] for key in ("episodes", "workers")
    ] + config["evaluation"]["benchmark_workers"] + [
        config["vision"]["eye_width"], config["vision"]["eye_height"],
        config["environment"]["max_episode_steps"], config["environment"]["physics_steps_per_action"],
        config["torch_threads"],
    ]
    if any(type(value) is not int or value < 1 for value in positive):
        raise ValueError("Episode counts, workers, batch sizes and frame dimensions must be positive integers.")
    if config["vision"]["eye_width"] % 2:
        raise ValueError("eye_width must be even so the frame can be split into two halves.")
    if config["network"]["weight_training"] != "source_gain" or config["network"].get("wind_input"):
        raise ValueError("This experiment requires source_gain and camera-only sensory input.")
    if not 0 < config["limits"]["available_ram_fraction"] <= 1 or config["limits"]["storage_gib"] <= 0:
        raise ValueError("RAM fraction must be in (0, 1] and storage_gib must be positive.")
    for stages in (config["collection"]["train_stages"], config["evaluation"]["stages"]):
        if not stages or any(stage not in (1, 2, 3) for stage in stages):
            raise ValueError("Specify one or more target stages from 1, 2, 3.")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["collect", "train", "evaluate", "benchmark", "replay"])
    parser.add_argument("--config", type=Path, default=HERE / "experiment.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--episode", type=Path, help="Replay a saved .npz episode")
    args = parser.parse_args()
    if args.phase == "replay":
        if args.episode is None:
            parser.error("replay requires --episode")
        from visualize import replay
        replay(args.episode)
        return
    config = read_config(args.config.resolve())
    output = args.output.resolve() if args.output else Path(config["output"])
    run = Run(config, output)
    if args.phase == "collect":
        collect(run)
        return
    torch.set_num_threads(config["torch_threads"])
    setting = config["device"]
    if setting == "auto":
        setting = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(setting)
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    if args.phase == "train":
        for condition in conditions:
            train(run, condition, device)
        return
    rows = []
    for condition in conditions:
        if args.phase == "evaluate":
            workers = config["evaluation"]["workers"]
            row = evaluate(run, condition, device, workers)
            if workers != 1:
                single = evaluate(run, condition, device, 1, record=False)
                row["single_inference_ms"] = single["single_inference_ms"]
            rows.append(row)
        else:
            baseline = None
            for workers in sorted(set([1, *config["evaluation"]["benchmark_workers"]])):
                row = evaluate(run, condition, device, workers, record=False)
                row.setdefault("single_inference_ms", None)
                baseline = row["steps_per_second"] if baseline is None else baseline
                row["speedup"] = row["steps_per_second"] / max(baseline, 0.001)
                rows.append(row)
                run.event(f"{condition} · {workers}개 · {row['steps_per_second']:.1f} 스텝/s · "
                          f"{row['speedup']:.2f}배 · RAM {row['peak_ram_gib']:.2f} GiB")
    name = args.phase if args.condition == "all" else f"{args.phase}-{args.condition}"
    write_csv(run, f"{name}.csv", rows)
    if config["visualization"]["save_plots"]:
        from visualize import plot_results
        run.room(2 * 1024**2)
        plot_results(run.output, name, rows, benchmark=args.phase == "benchmark")


if __name__ == "__main__":
    try:
        main()
    except (BudgetExceeded, KeyboardInterrupt) as error:
        raise SystemExit(f"실험 중단: {error or '사용자 요청'}. 마지막 정상 체크포인트와 완료 기록을 보존했습니다.")
