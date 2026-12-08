#!/usr/bin/env python3
"""算法镜像接入规范 1.0 —— L2 动态自检工具（只依赖 Python 标准库，Python >= 3.10）。

用一份自带生成的小样本数据集把镜像真跑一遍，逐项核对它交回的文件，产出
conformance-report.json。全部通过时以 0 退出。

  python3 fd_algo_conformance.py --image my-algo:1.2.0 --manifest algorithm.json
  python3 fd_algo_conformance.py --local "python3 entrypoint.py" --manifest algorithm.json

docker 模式以规范要求的全部限制启动容器（无网络、只读根文件系统、去除 capability、
非 root、数据集只读）；--local 直接驱动入口命令，任务文件里写宿主机路径，调试用。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0"
REQUIRED_COMMANDS = ("selfcheck", "describe", "train")
OPTIONAL_COMMANDS = ("evaluate", "calibrate", "predict", "export")
CLASSES = [
    {"id": 0, "name": "background", "sources": []},
    {"id": 1, "name": "defect", "sources": []},
]
SIZE = 32
SPLIT_PLAN = (("train", 4), ("val", 4), ("calibration", 2), ("test", 2))
CANCEL_GRACE_SECONDS = 10.0


class Failed(Exception):
    """One check did not hold; the message is what the report shows."""


def need(condition: bool, message: str) -> None:
    if not condition:
        raise Failed(message)


# ---- sample dataset ----------------------------------------------------------


def _png(pixels: list[list[int]]) -> bytes:
    """An 8-bit grayscale PNG, stored uncompressed so the file stays tiny and exact."""
    raw = b"".join(b"\x00" + bytes(row) for row in pixels)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", len(pixels[0]), len(pixels), 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 0))
        + chunk(b"IEND", b"")
    )


def build_dataset(root: Path, splits: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Write the sample dataset under *root*; files of splits outside *splits* are left out.

    The manifest always lists every sample, so a ``train`` run that touches a
    ``test`` / ``calibration`` file fails on a missing file.
    """
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    samples = []
    index = 0
    for split, count in SPLIT_PLAN:
        for position in range(count):
            index += 1
            defect = position % 2 == 1
            sample_id = f"s{index:03d}"
            base = 20 + index
            image = [[base + (60 if defect else 0)] * SIZE for _ in range(SIZE)]
            mask = [[0] * SIZE for _ in range(SIZE)]
            sample: dict[str, Any] = {
                "id": sample_id,
                "image": f"images/{sample_id}.png",
                "mask": f"masks/{sample_id}.png",
                "label": "NG" if defect else "OK",
                "split": split,
            }
            if defect:
                x0, y0, x1, y1 = 8, 10, 19, 21
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        image[y][x], mask[y][x] = 255, 1
                sample["objects"] = [
                    {
                        "class_id": 1,
                        "geometry_type": "bbox",
                        "geometry": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1},
                    }
                ]
            if splits is None or split in splits:
                (root / sample["image"]).write_bytes(_png(image))
                (root / sample["mask"]).write_bytes(_png(mask))
            samples.append(sample)
    document = {
        "schema_version": 1,
        "dataset_id": "fd-conformance-sample",
        "mask_encoding": "class_id",
        "class_names": [c["name"] for c in CLASSES],
        "samples": samples,
    }
    (root / "manifest.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    return document


# ---- runners -----------------------------------------------------------------


class Runner:
    """Launches one sub-command; ``path`` maps a host path to what the image sees."""

    name = "local"

    def __init__(self, args: argparse.Namespace, workspace: Path) -> None:
        self.args, self.workspace = args, workspace

    def path(self, host: Path) -> str:
        return str(host)

    def argv(
        self, command: str, job: Path | None, data: Path | None, env: dict[str, str]
    ) -> list[str]:
        raise NotImplementedError

    def terminate(self, process: subprocess.Popen[str]) -> None:
        process.send_signal(signal.SIGTERM)

    def run(
        self,
        command: str,
        job: Path | None = None,
        *,
        data: Path | None = None,
        output: Path | None = None,
        timeout: float = 300.0,
        during: Callable[[subprocess.Popen[str]], None] | None = None,
    ) -> tuple[int, str, str]:
        env = {
            "FD_CONTRACT_VERSION": CONTRACT_VERSION,
            "FD_COMMAND": command,
            "FD_WORKSPACE": self.path(self.workspace),
            "FD_RUN_ID": "conformance",
            "FD_DEVICE": "0" if _gpu_enabled(self.args) else "cpu",
        }
        if job is not None:
            env["FD_JOB_FILE"] = self.path(job)
        if data is not None:
            env["FD_DATA_DIR"] = self.path(data)
        if output is not None:
            env["FD_OUTPUT_DIR"] = self.path(output)
        self._data = data
        process = subprocess.Popen(  # noqa: S603 - argv built here, no shell
            self.argv(command, job, data, env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, **env},
        )
        if during is not None:
            during(process)
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            out, err = process.communicate()
            raise Failed(f"{command} 超过 {timeout:.0f} 秒未结束") from None
        return process.returncode, out, err


class LocalRunner(Runner):
    def argv(
        self, command: str, job: Path | None, data: Path | None, env: dict[str, str]
    ) -> list[str]:
        return [*shlex.split(self.args.local), command, *(["--job", str(job)] if job else [])]


def _gpu_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "gpus", None)) or args.gpu is not None


def _hand_over(workspace: Path, user: str) -> None:
    """As root for another uid: hand it the workspace (the container's only writable place)."""
    if os.geteuid() != 0:
        return
    uid, _, gid = user.partition(":")
    if not uid.isdigit() or not gid.isdigit():
        return
    for root, dirs, files in os.walk(workspace):
        for name in [*dirs, *files]:
            os.chown(os.path.join(root, name), int(uid), int(gid), follow_symlinks=False)
    os.chown(workspace, int(uid), int(gid))


class DockerRunner(Runner):
    name = "docker"
    _container = ""

    def path(self, host: Path) -> str:
        data = getattr(self, "_data", None)
        if data is not None and (host == data or data in host.parents):
            return "/workspace/data" + str(host)[len(str(data)) :]
        return "/workspace" + str(host)[len(str(self.workspace)) :]

    def argv(
        self, command: str, job: Path | None, data: Path | None, env: dict[str, str]
    ) -> list[str]:
        self._container = f"{self.args.container_prefix}-{uuid.uuid4().hex[:10]}"
        user = self.args.user or f"{os.getuid()}:{os.getgid()}"
        _hand_over(self.workspace, user)
        line = [
            "docker",
            "run",
            "--rm",
            "--name",
            self._container,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=1g,mode=1777",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            user,
            "--env",
            "HOME=/tmp",
            "--shm-size",
            self.args.shm_size,
            "--volume",
            f"{self.workspace}:/workspace",
        ]
        if data is not None:
            line += ["--volume", f"{data}:/workspace/data:ro"]
        if self.args.gpus:
            line += ["--gpus", self.args.gpus]
        elif self.args.gpu is not None:
            line += ["--gpus", f"device={self.args.gpu}"]
        for key, value in sorted(env.items()):
            line += ["--env", f"{key}={value}"]
        line += [self.args.image, command]
        return line + (["--job", self.path(job)] if job else [])

    def terminate(self, process: subprocess.Popen[str]) -> None:
        subprocess.run(  # noqa: S603,S607 - fixed argv
            ["docker", "stop", "--time", str(int(CANCEL_GRACE_SECONDS)), self._container],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


# ---- checks ------------------------------------------------------------------


def read_json(path: Path, what: str) -> dict[str, Any]:
    need(path.is_file(), f"缺少 {what}（{path.name}）")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise Failed(f"{what} 不是合法 JSON：{error}") from None
    need(isinstance(document, dict), f"{what} 顶层必须是对象")
    checked: dict[str, Any] = document
    return checked


def finite_metrics(metrics: Any, what: str) -> dict[str, float]:
    need(isinstance(metrics, dict), f"{what} 的 metrics 必须是对象")
    for key, value in metrics.items():
        ok = (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )
        need(ok, f"{what} 的指标 {key} 不是有限数值（测不出的指标应省略）")
    checked: dict[str, float] = metrics
    return checked


def default_train(manifest: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    properties = manifest["hyperparameters"]["schema"]["properties"]
    train = {name: spec.get("default") for name, spec in properties.items()}
    train.update(overrides)
    spec = properties["epochs"]
    train["epochs"] = max(
        spec.get("minimum", 1), min(train["epochs"], spec.get("maximum", train["epochs"]))
    )
    return train


class Session:
    def __init__(self, args: argparse.Namespace, manifest: dict[str, Any], workspace: Path) -> None:
        self.args, self.manifest, self.workspace = args, manifest, workspace
        self.runner: Runner = (
            DockerRunner(args, workspace) if args.image else LocalRunner(args, workspace)
        )
        self.data_train = workspace.parent / "data-train"
        self.data_full = workspace.parent / "data-full"
        build_dataset(self.data_train, ("train", "val"))
        self.dataset = build_dataset(self.data_full)
        (workspace / "data").mkdir(parents=True, exist_ok=True)  # the read-only mount point
        self.checkpoint: Path | None = None
        self.thresholds: Path | None = None
        self.results: list[dict[str, str]] = []

    def job(self, command: str, output: Path, data: Path | None, **extra: Any) -> Path:
        self.runner._data = data  # so path() maps dataset paths for this job
        document: dict[str, Any] = {
            "schema_version": 1,
            "contract_version": self.manifest.get("contract_version", CONTRACT_VERSION),
            "command": command,
            "run_id": "conformance",
            "task_type": self.manifest["task_types"][0],
            "class_mode": "binary",
            "classes": CLASSES,
            "device": "0" if _gpu_enabled(self.args) else "cpu",
            "output": {"dir": self.runner.path(output)},
            "augment": {"ops": {}},
        }
        if data is not None:
            document["data"] = {
                "root": self.runner.path(data),
                "manifest": self.runner.path(data / "manifest.json"),
                "format": "fd-manifest-v1",
            }
        document.update(extra)
        path = self.workspace / f"job-{command}-{uuid.uuid4().hex[:6]}.json"
        path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def post_dir(self) -> Path:
        directory = self.workspace / "post" / uuid.uuid4().hex[:8]
        directory.mkdir(parents=True)
        return directory

    def host(self, reported: str) -> Path:
        """A path the image reported, as the host path it must have been written to."""
        prefix = self.runner.path(self.workspace)
        need(
            reported == prefix or reported.startswith(prefix + "/"), f"路径不在工作区内：{reported}"
        )
        return self.workspace / reported[len(prefix) :].lstrip("/")

    # -- individual checks --

    def check_manifest(self) -> str:
        m = self.manifest
        need(m.get("manifest_version") == 1, "manifest_version 必须为 1")
        need(m.get("contract_version") == CONTRACT_VERSION, f"本工具只检查规范 {CONTRACT_VERSION}")
        for command in REQUIRED_COMMANDS:
            need(m.get("commands", {}).get(command) is True, f"子命令 {command} 必须实现")
        properties = m.get("hyperparameters", {}).get("schema", {}).get("properties", {})
        need("epochs" in properties, "必须声明通用参数 epochs")
        for name, spec in properties.items():
            need("default" in spec, f"参数 {name} 必须有默认值")
        need("fd-manifest-v1" in m.get("data", {}).get("formats", []), "必须接受 fd-manifest-v1")
        return f"{m['algorithm']['id']} {m['algorithm']['version']}"

    def check_describe(self) -> str:
        code, out, err = self.runner.run("describe", timeout=60)
        need(code == 0, f"describe 退出码 {code}：{err.strip()[-300:]}")
        try:
            described = json.loads(out)
        except ValueError:
            raise Failed("describe 的标准输出不是 JSON") from None
        need(described == self.manifest, "describe 输出与 --manifest 给出的清单不一致")
        return "一致"

    def check_selfcheck(self) -> str:
        started = time.monotonic()
        code, out, err = self.runner.run("selfcheck", timeout=60)
        need(code == 0, f"selfcheck 退出码 {code}：{err.strip()[-300:]}")
        lines = [line for line in out.splitlines() if line.strip()]
        need(bool(lines), "selfcheck 没有输出")
        try:
            report = json.loads(lines[-1])
        except ValueError:
            raise Failed("selfcheck 最后一行不是 JSON") from None
        need(report.get("status") == "ok", f"selfcheck status = {report.get('status')!r}")
        need(
            report.get("contract_version") == self.manifest["contract_version"],
            "contract_version 与清单不符",
        )
        need(
            report.get("algorithm", {}).get("id") == self.manifest["algorithm"]["id"],
            "algorithm.id 与清单不符",
        )
        return f"{time.monotonic() - started:.1f} 秒"

    def check_train(self) -> str:
        run_dir = self.workspace / "run" / "job"
        before = {p for p in self.workspace.rglob("*") if p.is_file()}
        epochs = default_train(self.manifest, epochs=2)["epochs"]
        job = self.job(
            "train",
            run_dir,
            self.data_train,
            train=default_train(self.manifest, epochs=2),
            model={
                "init_checkpoint": None,
                "from_scratch": not self.manifest["artifacts"].get("base_weights"),
                "arch": (self.manifest["artifacts"].get("base_weights") or [{}])[0].get("arch"),
            },
        )
        code, _out, err = self.runner.run(
            "train", job, data=self.data_train, output=run_dir, timeout=self.args.train_timeout
        )
        need(code == 0, f"train 退出码 {code}：{err.strip()[-400:]}")
        state = read_json(run_dir / "state.json", "state.json")
        need(state.get("status") == "succeeded", f"state.json 终态为 {state.get('status')!r}")
        lines = (
            [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if (run_dir / "metrics.jsonl").is_file()
            else []
        )
        need(bool(lines), "metrics.jsonl 缺失或为空")
        seen = [line.get("epoch") for line in lines if line.get("event") == "epoch_end"]
        need(
            seen == list(range(1, len(seen) + 1)) and 1 <= len(seen) <= epochs,
            f"epoch 序列应为 1..n（n ≤ {epochs}），实际 {seen}",
        )
        for line in lines:
            metrics = finite_metrics(line.get("metrics"), f"第 {line.get('epoch')} 轮")
            for required in ("train/loss", "val/loss"):
                need(required in metrics, f"第 {line.get('epoch')} 轮缺少 {required}")
        result = read_json(run_dir / "result.json", "result.json")
        need(result.get("status") == "succeeded", f"result.json status = {result.get('status')!r}")
        need(isinstance(result.get("checkpoint"), str), "result.json 缺少 checkpoint")
        checkpoint = self.host(result["checkpoint"])
        need(
            checkpoint.is_file() and checkpoint.stat().st_size > 0,
            "checkpoint 指向的权重不存在或为空",
        )
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        need(result.get("checkpoint_sha256") == digest, "checkpoint_sha256 与权重文件不符")
        need(
            result.get("class_names") == {str(c["id"]): c["name"] for c in CLASSES},
            "class_names 与任务文件的类别表不一致",
        )
        need(
            result.get("epochs_completed") == len(seen),
            "epochs_completed 与 metrics.jsonl 的轮数不符",
        )
        finite_metrics(result.get("metrics", {}), "result.json")
        stray = sorted(
            str(p.relative_to(self.workspace))
            for p in self.workspace.rglob("*")
            if p.is_file() and p not in before and run_dir not in p.parents and p != job
        )
        need(not stray, f"写到了运行目录之外：{stray[:5]}")
        model_dir = self.workspace / "model"
        model_dir.mkdir(exist_ok=True)
        self.checkpoint = model_dir / checkpoint.name
        shutil.copyfile(checkpoint, self.checkpoint)
        return f"{len(seen)} 轮，权重 {checkpoint.name}"

    def check_invalid_job(self) -> str:
        run_dir = self.workspace / "run-invalid" / "job"
        train = {**default_train(self.manifest, epochs=1), "fd_conformance_unknown_param": 1}
        job = self.job("train", run_dir, self.data_train, train=train)
        code, _out, _err = self.runner.run(
            "train", job, data=self.data_train, output=run_dir, timeout=120
        )
        need(code == 2, f"带未知训练参数的任务应以退出码 2 结束，实际 {code}")
        return "退出码 2"

    def check_cancel(self) -> str:
        run_dir = self.workspace / "run-cancel" / "job"
        spec = self.manifest["hyperparameters"]["schema"]["properties"]["epochs"]
        overrides = {"epochs": spec.get("maximum", 1000), **self.args.cancel_params}
        job = self.job(
            "train", run_dir, self.data_train, train=default_train(self.manifest, **overrides)
        )
        timing: dict[str, float] = {}

        def during(process: subprocess.Popen[str]) -> None:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if (
                        json.loads((run_dir / "state.json").read_text(encoding="utf-8")).get(
                            "status"
                        )
                        == "running"
                    ):
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.05)
            need(process.poll() is None, "训练在发出取消前就结束了（可用 --cancel-param 放慢每轮）")
            timing["sent"] = time.monotonic()
            self.runner.terminate(process)
            try:
                process.wait(timeout=CANCEL_GRACE_SECONDS + 5)
            except subprocess.TimeoutExpired:
                process.kill()
                raise Failed(f"收到终止信号后 {CANCEL_GRACE_SECONDS:.0f} 秒内未退出") from None
            timing["took"] = time.monotonic() - timing["sent"]

        code, _out, _err = self.runner.run(
            "train", job, data=self.data_train, output=run_dir, timeout=180, during=during
        )
        need(
            timing.get("took", 99) <= CANCEL_GRACE_SECONDS,
            f"退出用了 {timing.get('took', 0):.1f} 秒",
        )
        need(code in (130, 143), f"取消后的退出码应为 130 / 143，实际 {code}")
        state = read_json(run_dir / "state.json", "state.json")
        need(
            state.get("status") == "cancelled",
            f"state.json 应为 cancelled，实际 {state.get('status')!r}",
        )
        return f"{timing['took']:.1f} 秒内退出"

    def _post(self, command: str, file_name: str, **extra: Any) -> dict[str, Any]:
        need(self.checkpoint is not None, "需要先通过 train")
        assert self.checkpoint is not None
        output = self.post_dir()
        job = self.job(
            command, output, self.data_full, checkpoint=self.runner.path(self.checkpoint), **extra
        )
        code, _out, err = self.runner.run(
            command, job, data=self.data_full, output=output, timeout=300
        )
        need(code == 0, f"{command} 退出码 {code}：{err.strip()[-400:]}")
        document = read_json(output / file_name, file_name)
        document["__dir__"] = str(output)
        return document

    def check_evaluate(self) -> str:
        document = self._post("evaluate", "evaluation.json", split="test")
        need(
            document.get("status") == "succeeded" and document.get("split") == "test",
            "status / split 不符",
        )
        return f"{len(finite_metrics(document.get('metrics'), 'evaluation.json'))} 项指标"

    def check_calibrate(self) -> str:
        document = self._post("calibrate", "thresholds.json", split="calibration")
        need(document.get("status") == "succeeded", "status 不为 succeeded")
        need(isinstance(document.get("imgsz"), int), "缺少 imgsz")
        need(bool(finite_metrics(document.get("thresholds"), "thresholds.json")), "thresholds 为空")
        self.thresholds = Path(document["__dir__"]) / "thresholds.json"
        return "阈值 " + "、".join(document["thresholds"])

    def check_predict(self) -> str:
        test = [s for s in self.dataset["samples"] if s["split"] == "test"]
        images = [
            {
                "id": s["id"],
                "path": self.runner.path(self.data_full / s["image"]),
                "width": SIZE,
                "height": SIZE,
            }
            for s in test
        ]
        extra: dict[str, Any] = {"images": images}
        if self.thresholds is not None:
            extra["thresholds"] = self.runner.path(self.thresholds)
        document = self._post("predict", "predictions.json", **extra)
        items: list[dict[str, Any]] = document.get("items") or []
        need(
            isinstance(items, list) and {i.get("image") for i in items} == {s["id"] for s in test},
            "items 应为每张图一项",
        )
        for item in items:
            need(item.get("decision") in ("ok", "ng", None), f"{item['image']} 的 decision 不合法")
            need(
                isinstance(item.get("processing_ms"), (int, float)),
                f"{item['image']} 缺少 processing_ms",
            )
            need(isinstance(item.get("objects"), list), f"{item['image']} 缺少 objects")
            for obj in item["objects"]:
                need(obj.get("class_id") in (0, 1), f"{item['image']} 的 class_id 不在类别表内")
                need(
                    obj.get("geometry_type") in ("bbox", "polygon", "mask"), "geometry_type 不合法"
                )
                need(0 <= float(obj.get("confidence", -1)) <= 1, "confidence 应在 0–1")
                if obj["geometry_type"] == "bbox":
                    g = obj.get("geometry", {})
                    need(
                        0 <= g.get("x_min", -1) <= g.get("x_max", -1) <= SIZE
                        and 0 <= g.get("y_min", -1) <= g.get("y_max", -1) <= SIZE,
                        f"{item['image']} 的框不在图内",
                    )
        return f"{len(items)} 张图"

    def check_export(self) -> str:
        need(self.checkpoint is not None, "需要先通过 train")
        assert self.checkpoint is not None
        export = self.manifest["export"]
        target = export["formats"][0]
        artifact = self.checkpoint.with_suffix(
            "." + {"onnx": "onnx", "tensorrt": "engine", "openvino": "openvino"}[target]
        )
        imgsz = (
            self.manifest["hyperparameters"]["schema"]["properties"]
            .get("imgsz", {})
            .get("default", SIZE)
        )
        job = self.job(
            "export",
            self.checkpoint.parent,
            None,
            checkpoint=self.runner.path(self.checkpoint),
            export={
                "target_format": target,
                "precision": "fp32",
                "opset": export.get("default_opset"),
                "dynamic_shape": False,
                "graph_optimization": True,
                "imgsz": imgsz,
                "output": self.runner.path(artifact),
            },
        )
        code, _out, err = self.runner.run("export", job, output=self.checkpoint.parent, timeout=600)
        need(code == 0, f"export 退出码 {code}：{err.strip()[-400:]}")
        need(artifact.exists(), f"导出产物不存在：{artifact.name}")
        # The platform reads ``<product file name>.export.json``
        # (model.onnx -> model.onnx.export.json).
        report = read_json(artifact.with_name(artifact.name + ".export.json"), "导出报告")
        need(
            report.get("status") == "succeeded" and report.get("format") == target,
            "导出报告 status / format 不符",
        )
        need(
            bool(report.get("inputs")) and bool(report.get("outputs")),
            "导出报告缺少输入 / 输出签名",
        )
        finite_metrics(report.get("parity", {}), "导出报告 parity")
        return f"{target}，{artifact.name}"

    def check_unsupported(self) -> str:
        missing = [c for c in OPTIONAL_COMMANDS if not self.manifest["commands"].get(c)]
        if not missing:
            return "全部子命令均已实现"
        job = self.job(missing[0], self.post_dir(), None)
        code, _out, _err = self.runner.run(missing[0], job, timeout=60)
        need(code == 5, f"未实现的子命令 {missing[0]} 应以退出码 5 结束，实际 {code}")
        return f"{missing[0]} → 退出码 5"

    # -- driver --

    def run_all(self) -> bool:
        commands = (
            self.manifest.get("commands", {})
            if isinstance(self.manifest.get("commands"), dict)
            else {}
        )
        plan: list[tuple[str, str, Callable[[], str], bool]] = [
            ("manifest", "接入清单核心规则", self.check_manifest, True),
            ("describe", "describe 与清单一致", self.check_describe, True),
            ("selfcheck", "selfcheck 健康检查", self.check_selfcheck, True),
            ("train", "训练并交回状态 / 指标 / 结果", self.check_train, True),
            ("train-invalid-job", "非法任务文件以退出码 2 结束", self.check_invalid_job, True),
            ("cancel", "取消：10 秒内退出", self.check_cancel, True),
            ("evaluate", "评估", self.check_evaluate, bool(commands.get("evaluate"))),
            ("calibrate", "标定", self.check_calibrate, bool(commands.get("calibrate"))),
            ("predict", "推理", self.check_predict, bool(commands.get("predict"))),
            ("export", "导出", self.check_export, bool(commands.get("export"))),
            ("unsupported", "未实现的子命令以退出码 5 结束", self.check_unsupported, True),
        ]
        for check_id, title, function, applicable in plan:
            if not applicable or check_id in self.args.skip:
                detail = "清单声明未实现" if not applicable else "按 --skip 跳过"
                self.results.append(
                    {"id": check_id, "title": title, "status": "skipped", "detail": detail}
                )
                continue
            try:
                detail, status = function(), "passed"
            except Failed as failure:
                detail, status = str(failure), "failed"
            except Exception as error:  # noqa: BLE001 - a broken output file must not crash the tool
                detail, status = f"{type(error).__name__}: {error}", "failed"
            self.results.append(
                {"id": check_id, "title": title, "status": status, "detail": detail}
            )
            print(f"[{'通过' if status == 'passed' else '失败'}] {check_id}: {detail}")
            if status == "failed" and check_id == "manifest":
                break
        return all(r["status"] != "failed" for r in self.results) and any(
            r["status"] == "passed" for r in self.results
        )


def _key_value(text: str) -> tuple[str, Any]:
    key, _, value = text.partition("=")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="算法镜像接入规范 1.0 L2 动态自检")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--image", help="要检查的镜像引用（docker 模式）")
    target.add_argument("--local", help="直接驱动的入口命令，如 'python3 entrypoint.py'")
    parser.add_argument("--manifest", required=True, type=Path, help="接入清单 algorithm.json")
    parser.add_argument("--report", type=Path, default=Path("conformance-report.json"))
    parser.add_argument("--workdir", type=Path, help="保留工作区的目录（须为空或不存在）")
    parser.add_argument("--gpu", type=int, help="docker 模式传 --gpus device=N；缺省按 CPU 运行")
    parser.add_argument(
        "--gpus", help="docker 模式原样传给 --gpus（如 all、device=0），优先于 --gpu"
    )
    parser.add_argument(
        "--user", help="docker 模式容器的 uid:gid（缺省为当前用户）；以 root 运行时把工作区交给它"
    )
    parser.add_argument("--container-prefix", default="fd-conformance", help="docker 容器名前缀")
    parser.add_argument("--shm-size", default="2g")
    parser.add_argument("--train-timeout", type=float, default=1800.0)
    parser.add_argument("--skip", action="append", default=[], help="跳过某项检查（可重复）")
    parser.add_argument(
        "--cancel-param",
        action="append",
        default=[],
        type=_key_value,
        help="取消检查时额外的训练参数 name=value（可重复），用于放慢每轮",
    )
    args = parser.parse_args(argv)
    args.cancel_params = dict(args.cancel_param)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"无法读取清单：{error}", file=sys.stderr)
        return 2
    keep = args.workdir is not None
    root = args.workdir.resolve() if keep else Path(tempfile.mkdtemp(prefix="fd-conformance-"))
    workspace = root / "workspace"
    try:
        workspace.mkdir(parents=True, exist_ok=False)
        session = Session(args, manifest, workspace)
        passed = session.run_all()
        algorithm = (
            manifest.get("algorithm", {}) if isinstance(manifest.get("algorithm"), dict) else {}
        )
        report = {
            "schema_version": 1,
            "contract_version": CONTRACT_VERSION,
            "algorithm": {
                "id": str(algorithm.get("id", "")),
                "version": str(algorithm.get("version", "")),
            },
            "runner": session.runner.name,
            "passed": passed,
            "checks": session.results,
        }
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n{'全部通过' if passed else '未通过'}；报告：{args.report}")
        return 0 if passed else 1
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
