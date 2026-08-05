#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
"""
Training script using the new "LazyConfig" python config files.

This scripts reads a given python config file and runs the training or evaluation.
It can be used to train any models or dataset as long as they can be
instantiated by the recursive construction defined in the given config file.

Besides lazy construction of models, dataloader, etc., this scripts expects a
few common configuration parameters currently defined in "configs/common/train.py".
To add more complicated training logic, you can easily add other configs
in the config file and implement a new train_net.py to handle them.
"""
import logging
import os
import sys
import time
from pprint import pprint
from omegaconf import OmegaConf

import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate
from detectron2.engine import (
    SimpleTrainer,
    default_argument_parser,
    default_setup,
    hooks,
    launch,
)
from detectron2.engine.defaults import create_ddp_model
from detectron2.evaluation import inference_on_dataset, print_csv_format
from detectron2.utils import comm
from detectron2.utils.events import CommonMetricPrinter, JSONWriter, TensorboardXWriter
from detectron2.utils.file_io import PathManager
from detrex.modeling import ema
from detrex.utils import WandbWriter, setup_dist_args
from torch.nn.parallel import DataParallel, DistributedDataParallel
from tools.mytools import *
from SAR.sar import *
from SAR.ae_model_baseline import *

# current_dir = os.path.dirname(__file__)
# print("当前文件的目录:", current_dir) # /data/weihao/OV-DINO-main/ovdino/./tools

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
)

from tools.lora import *

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import pdb

class Trainer(SimpleTrainer):
    """
    We've combine Simple and AMP Trainer together.
    """
    def __init__(
        self,
        model,
        dataloader,
        optimizer,
        amp=False,
        clip_grad_params=None,
        grad_scaler=None,
    ):
        super().__init__(model=model, data_loader=dataloader, optimizer=optimizer)

        unsupported = (
            "AMPTrainer does not support single-process multi-device training!"
        )
        if isinstance(model, DistributedDataParallel):
            assert not (model.device_ids and len(model.device_ids) > 1), unsupported
        assert not isinstance(model, DataParallel), unsupported

        if amp:
            if grad_scaler is None:
                from torch.cuda.amp import GradScaler
                grad_scaler = GradScaler()
        self.grad_scaler = grad_scaler

        # set True to use amp training
        self.amp = amp

        # gradient clip hyper-params
        self.clip_grad_params = clip_grad_params

    def run_step(self):
        """
        Implement the standard training logic described above.
        """
        assert self.model.training, "[Trainer] model was changed to eval mode!"
        assert torch.cuda.is_available(), "[Trainer] CUDA is required for AMP training!"
        from torch.amp import autocast

        start = time.perf_counter()
        """
        If you want to do something with the data, you can wrap the dataloader.
        """
        data = next(self._data_loader_iter)

        data_time = time.perf_counter() - start

        """
        If you want to do something with the losses, you can wrap the model.
        """
        with autocast(device_type="cuda", enabled=self.amp):
            loss_dict = self.model(data)
            if isinstance(loss_dict, torch.Tensor):
                losses = loss_dict
                loss_dict = {"total_loss": loss_dict}
            else:
                losses = sum(loss_dict.values())

        """
        If you need to accumulate gradients or do something similar, you can
        wrap the optimizer with your custom `zero_grad()` method.
        """
        self.optimizer.zero_grad()

        if self.amp:
            self.grad_scaler.scale(losses).backward()
            if self.clip_grad_params is not None:
                self.grad_scaler.unscale_(self.optimizer)
                self.clip_grads(self.model.parameters())
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            losses.backward()
            if self.clip_grad_params is not None:
                self.clip_grads(self.model.parameters())
            self.optimizer.step()

        self._write_metrics(loss_dict, data_time)

    def clip_grads(self, params):
        params = list(filter(lambda p: p.requires_grad and p.grad is not None, params))
        if len(params) > 0:
            return torch.nn.utils.clip_grad_norm_(
                parameters=params,
                **self.clip_grad_params,
            )

    def state_dict(self):
        ret = super().state_dict()
        if self.grad_scaler and self.amp:
            ret["grad_scaler"] = self.grad_scaler.state_dict()
        return ret

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.grad_scaler and self.amp:
            self.grad_scaler.load_state_dict(state_dict["grad_scaler"])


def do_test(cfg, model, eval_only=False):
    logger = logging.getLogger("detectron2")

    # import pdb;pdb.set_trace()

    if eval_only:
        logger.info("Run evaluation under eval-only mode")
        if (
            cfg.train.model_ema.enabled
            and cfg.train.model_ema.use_ema_weights_for_eval_only
        ):
            logger.info("Run evaluation with EMA.")
        else:
            logger.info("Run evaluation without EMA.")
        if "evaluator" in cfg.dataloader:
            ret = inference_on_dataset(
                model,
                instantiate(cfg.dataloader.test),
                instantiate(cfg.dataloader.evaluator),
            )
            print_csv_format(ret)
        return ret

    logger.info("Run evaluation without EMA.")
    if "evaluator" in cfg.dataloader:
        ret = inference_on_dataset(
            model,
            instantiate(cfg.dataloader.test),
            instantiate(cfg.dataloader.evaluator),
        )
        print_csv_format(ret)

        if cfg.train.model_ema.enabled:
            logger.info("Run evaluation with EMA.")
            with ema.apply_model_ema_and_restore(model):
                if "evaluator" in cfg.dataloader:
                    ema_ret = inference_on_dataset(
                        model,
                        instantiate(cfg.dataloader.test),
                        instantiate(cfg.dataloader.evaluator),
                    )
                    print_csv_format(ema_ret)
                    ret.update(ema_ret)
        return ret


def do_train(args, cfg):
    """
    Args:
        cfg: an object with the following attributes:
            model: instantiate to a module
            dataloader.{train,test}: instantiate to dataloaders
            dataloader.evaluator: instantiate to evaluator for test set
            optimizer: instantaite to an optimizer
            lr_multiplier: instantiate to a fvcore scheduler
            train: other misc config defined in `configs/common/train.py`, including:
                output_dir (str)
                init_checkpoint (str)
                amp.enabled (bool)
                max_iter (int)
                eval_period, log_period (int)
                device (str)
                checkpointer (dict)
                ddp (dict)
    """

    # build training loader
    train_loader = instantiate(cfg.dataloader.train)

    dataset = train_loader.dataset
    if hasattr(dataset, 'dataset'):
        dataset = dataset.dataset  # 解封装内部数据集

    for idx, sample in enumerate(dataset):
        if "category_names" in sample:
            category_names = sample["category_names"]
            break

    # import pdb; pdb.set_trace()
    
    cfg.model.category_names = category_names
    
    model = instantiate(cfg.model)
    logger = logging.getLogger("detectron2")
    # logger.info("Model:\n{}".format(model))

    # lora
    inject_lora_into_swin_qkv(model.backbone, r=4, alpha=1.0)
    # inject_lora_into_bert_attn(model.language_backbone.lang_model, r=4, alpha=1.0)
    
    model.to(cfg.train.device)

    # 设置可训练参数
    trainable_modules = ["text_prompt", "text_key", "lora", "label_enc"]
    target_params = configure_trainable_params(
        model,
        trainable_modules,
        freeze=False,
        save_to_file=cfg.train.output_dir
    )
    # freeze_modules = ["language_backbone", "backbone", "transformer.encoder", "neck"]
    # target_params = configure_trainable_params(
    #     model,
    #     freeze_modules,
    #     freeze=True,
    #     save_to_file=cfg.train.output_dir
    # )

    if is_main_process():
        weight_dict = model.criterion.weight_dict
        # 打印或记录每个损失的权重
        with open(f"{cfg.train.output_dir}/Loss_weights.txt", "w") as f:
            for loss_name, weight in weight_dict.items():
                output = f"{loss_name}: {weight}\n"
                f.write(output)        # 写入文件
        print(f"Loss weights have been saved to {cfg.train.output_dir}")
        
        total_params, trainable_params = count_model_parameters(model)
        print(f"模型总参数量: {total_params:,}") # 166,368,560 
        print(f"可训练参数量: {trainable_params:,}") #
        
    # instantiate optimizer
    cfg.optimizer.params.model = model

    optim = instantiate(cfg.optimizer)

    # create ddp model
    model = create_ddp_model(model, **cfg.train.ddp)

    # build model ema
    ema.may_build_model_ema(cfg, model)

    trainer = Trainer(
        model=model,
        dataloader=train_loader,
        optimizer=optim,
        amp=cfg.train.amp.enabled,
        clip_grad_params=(
            cfg.train.clip_grad.params if cfg.train.clip_grad.enabled else None
        ),
        # arg=cfg.arg,
    )

    checkpointer = DetectionCheckpointer(
        model,
        cfg.train.output_dir,
        trainer=trainer,
        # save model ema
        **ema.may_get_ema_checkpointer(cfg, model),
    )

    if comm.is_main_process():
        # writers = default_writers(cfg.train.output_dir, cfg.train.max_iter)
        output_dir = cfg.train.output_dir
        PathManager.mkdirs(output_dir)
        writers = [
            CommonMetricPrinter(cfg.train.max_iter),
            JSONWriter(os.path.join(output_dir, "metrics.json")),
            TensorboardXWriter(output_dir),
        ]
        if cfg.train.wandb.enabled:
            PathManager.mkdirs(cfg.train.wandb.params.dir)
            writers.append(WandbWriter(cfg))

    trainer.register_hooks(
        [
            hooks.IterationTimer(),
            ema.EMAHook(cfg, model) if cfg.train.model_ema.enabled else None,
            hooks.LRScheduler(scheduler=instantiate(cfg.lr_multiplier)),
            (
                hooks.PeriodicCheckpointer(checkpointer, **cfg.train.checkpointer)
                if comm.is_main_process()
                else None
            ),
            hooks.EvalHook(cfg.train.eval_period, lambda: do_test(cfg, model)),
            (
                hooks.PeriodicWriter(
                    writers,
                    period=cfg.train.log_period,
                )
                if comm.is_main_process()
                else None
            ),
        ]
    )
    
    # print("!!!arg.resume",args.resume) # True
    checkpointer.resume_or_load(cfg.train.init_checkpoint, resume=args.resume)
    if args.resume and checkpointer.has_checkpoint():
        # The checkpoint stores the training iteration that just finished, thus we start
        # at the next iteration
        start_iter = trainer.iter + 1
    else:
        start_iter = 0
    trainer.train(start_iter, cfg.train.max_iter)


def main(args):
    # Perform common setup tasks like logging, config backup...
    cfg = LazyConfig.load(args.config_file)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)
    default_setup(cfg, args)

    # Enable fast debugging by running several iterations to check for any bugs.
    if cfg.train.fast_dev_run.enabled:
        cfg.train.max_iter = 20
        cfg.train.eval_period = 10
        cfg.train.log_period = 1

    if args.eval_only:
        cfg.model.eval_only = True
        model = instantiate(cfg.model)  # 通过配置文件实例化模型
        inject_lora_into_swin_qkv(model.backbone, r=4, alpha=1.0)
        # inject_lora_into_bert_attn(model.language_backbone.lang_model, r=4, alpha=1.0)
        model.to(cfg.train.device)  # 将模型加载到指定设备（如GPU或CPU）
        model = create_ddp_model(model)  # 如果使用分布式数据并行（DDP），则转换模型

        # using ema for evaluation
        ema.may_build_model_ema(cfg, model)
        DetectionCheckpointer(model, **ema.may_get_ema_checkpointer(cfg, model)).load(
            cfg.train.init_checkpoint
        )
        # Apply ema state for evaluation
        if (
            cfg.train.model_ema.enabled
            and cfg.train.model_ema.use_ema_weights_for_eval_only
        ):
            ema.apply_model_ema(model)
        print(do_test(cfg, model, eval_only=True))
    else:
        do_train(args, cfg)
    



if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    # set up distributed training automatically.
    # support: num_gpus.
    # TODO: support num_machines, machine_rank, dist_url.
    setup_dist_args(args)

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url="auto",
        args=(args,),
    )