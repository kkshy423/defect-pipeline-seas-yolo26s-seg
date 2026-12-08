# SeaS 缺陷生成 + YOLO26s-seg 全监督

这套源码对应 FAC-DET 1.0 算法 `defect-pipeline-seas-yolo26s-seg`。一次训练任务从已复核的真实数据快照取样，生成缺陷图和掩码，按缺陷面积及配额筛选，再将选中的样本加入 YOLO 实例分割训练。当前生成配置针对球塞底面。

| 入口 | 用途 |
| --- | --- |
| `runtime/entrypoint.py` | FAC-DET 作业入口，提供训练、标定、评估和推理 |
| `runtime/seas_event.py` | 整理真实样本，发起一轮生成，筛选合成图和掩码 |
| `assets/seas-backend/service.py` | 执行 SeaS 生成任务，包括训练、推理和生成结果校验 |
| `seas-patches/` | 交付镜像中用到的 SeaS 上游修改，附上游 MIT 许可 |
| `runtime/seas_yolo.py` | 将选中样本并入训练集，调用 YOLO26s-seg 训练 |

## 准备构建资产

构建环境使用 Linux x86-64、Docker 和 NVIDIA 容器运行时。已准备过原交付镜像的环境可以复用下列目录内的资产。

- `assets/models/yolo26s-seg.pt` 是 YOLO 基础权重，SHA-256 记录在 `assets.lock.json`。
- `assets/seas-reuse/assets/stable-diffusion-v1-4/` 存放扩散模型。随仓库提供的 `asset_manifest.json` 列出了来源、版本和各文件的校验值。
- `assets/seas-reuse/vendor/SeaS/` 存放固定版本的 SeaS 源码和 Git 元数据。新工作区可执行下面的命令准备同一版本。

```bash
git clone --config core.autocrlf=false --no-checkout \
  https://github.com/HUST-SLOW/SeaS.git assets/seas-reuse/vendor/SeaS
git -C assets/seas-reuse/vendor/SeaS checkout --detach 4645d3bda982855388bfc46fd1ceebc66b48c3f7
cp -a seas-patches/datasets seas-patches/models assets/seas-reuse/vendor/SeaS/
```

资产就位后，从仓库根目录运行 `bash build.sh 0 ../seas-yolo-delivery`。脚本按 `requirements/` 安装依赖，运行 FAC-DET 容器自检，然后导出镜像和报告。部署平台已登记的 `1.0.0` 时使用原交付 TAR 和对应的清单，后续上线改版按平台版本规则登记。

## 选择训练模式

- **协议自检 / 仅 YOLO** 是构建自检使用的默认模式。
- **SeaS 短测 + YOLO** 用较短的生成和训练流程验证作业接入。
- **SeaS 正式 + YOLO** 使用原生成训练步数和 100 轮全监督训练。24 GiB 是镜像登记清单的单卡调度值。

启用 SeaS 时，训练集至少要有 20 张已复核的真实 OK 图和 20 张带有效掩码的真实 NG 图。核对训练快照后设置 `seas_reviewed_snapshot=true`。入训合成图记录在 `training_manifest.json` 的 `synthetic_ng` 条目中，最终权重是 `last.pt`。

## 源码版本

共享训练和数据代码取自 [defect-pipeline 主线提交](https://github.com/ninghaok/defect-pipeline/commit/106d671806e1edec00b3081d251bbe95c00f0fda)。SeaS 上游版本与补丁校验值记录在 `assets.lock.json`。平台清单、模式预设和任务数据格式随源码保留。

## 项目报告

[四类工业缺陷增强训练对比.docx](docs/%E5%9B%9B%E7%B1%BB%E5%B7%A5%E4%B8%9A%E7%BC%BA%E9%99%B7%E5%A2%9E%E5%BC%BA%E8%AE%AD%E7%BB%83%E5%AF%B9%E6%AF%94.docx)
