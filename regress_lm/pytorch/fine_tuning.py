# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch implementation of a local finetuner."""

import dataclasses
import math
from typing import Callable, Iterator, Sequence, cast
import peft
from regress_lm import core
from regress_lm.pytorch import data_utils
from regress_lm.pytorch import ema as ema_lib
from regress_lm.pytorch import optimizers as optimizers_lib
import torch
from torch import nn
from torch import optim
from torch import utils


class _EarlyStoppingTracker:
  """Tracks valid loss, saves the best model state, and detects overfitting."""

  def __init__(self, patience: int | None = None):
    """Initializes the tracker.

    Args:
      patience: The number of epochs to wait for improvement before stopping. If
        None, early stopping is disabled.
    """
    self.patience = patience
    self.best_loss = float("inf")
    self.best_state = None
    # Counter for epochs without improvement.
    self.epochs_without_improvement = 0

  def update(self, current_loss: float, model: nn.Module):
    """Updates the tracker with the latest validation loss."""
    if current_loss < self.best_loss:
      # We have a new best loss, so we save the weights and reset the counter.
      self.best_loss = current_loss
      # NOTE: Keep cloned tensors on GPU to avoid CPU transfer slowdowns.
      self.best_state = {
          k: v.clone().detach() for k, v in model.state_dict().items()
      }
      self.epochs_without_improvement = 0
    else:
      # The loss did not improve, so we increment the counter.
      self.epochs_without_improvement += 1

  def should_stop(self) -> bool:
    """Returns True if training should stop, based on the patience counter."""
    if self.patience is None:  # Early stopping is disabled.
      return False
    return self.epochs_without_improvement >= self.patience


def _cycle_loader(dataloader: utils.data.DataLoader):
  while True:
    for batch in dataloader:
      yield batch


NamedParameters = optimizers_lib.NamedParameters

# Safe default from PEFT documentation.
LINEAR_TARGET_MODULES = "all-linear"


@dataclasses.dataclass(frozen=True)
class EpochState:
  """Snapshot of fine-tuner state after one validation, passed to callbacks."""

  epoch: int
  val_loss: float
  best_val_loss: float
  is_best: bool

  # Reference to the target model for state_dict() access.
  # repr=False hides from print().
  model: nn.Module = dataclasses.field(repr=False)


class PyTorchFineTuner(core.FineTuner):
  """Performs standard full fine-tuning, updating all model weights in-place."""

  def __init__(
      self,
      model: core.Model[torch.Tensor],
      optimizer_factory: Callable[[NamedParameters], optim.Optimizer],
      *,
      max_epochs: int = 100,
      batch_size: int | None = None,
      batch_size_per_device: int | None = None,
      patience: int | None = 1,
      max_steps_per_epoch: int | None = None,
      evals_per_epoch: int = 1,
      ema_decay: float | None = None,
      ema_warmup: float = 1.0,
      # LoRA-specific args.
      use_lora: bool = False,
      lora_r: int = 8,
      lora_alpha: int = 16,
      lora_dropout: float = 0.0,
      target_modules: Sequence[str] | str = LINEAR_TARGET_MODULES,
  ):
    """Initializes the fine-tuner.

    Args:
      model: The PyTorch model / nn.Module to be fine-tuned.
      optimizer_factory: Factory method for creating the optimizer.
      max_epochs: The maximum number of epochs to train for.
      batch_size: The desired *effective* batch size. If None, performs
        full-batch gradient descent (uses the entire dataset as one batch).
      batch_size_per_device: The maximum batch size that can fit on the GPU. If
        the effective `batch_size` is larger than this, gradient accumulation
        will be used automatically.
      patience: The number of validation checks to wait for improvement before
        early stopping. If None, early stopping is disabled.
      max_steps_per_epoch: Maximum gradient updates per epoch. If None, uses the
        full dataset. Setting this turns each "epoch" into a fixed-size training
        interval, useful for large datasets where a full pass takes too long
        between validation/checkpointing.
      evals_per_epoch: Number of validation / early-stopping checks per epoch
        (each epoch is split into this many training intervals).
      ema_decay: If set (e.g. 0.998), validation, early stopping and the final
        weights use an EMA of the trainable parameters (best with mini-batches).
      ema_warmup: Decay warm-up constant of the EMA (see `ema.ParameterEMA`).
        The default 1 averages all iterates until the EMA window is reached,
        which suits short runs from already good weights.
      use_lora: Performs PEFT using LoRA.
      lora_r: The rank of LoRA.
      lora_alpha: The alpha of LoRA.
      lora_dropout: The dropout of LoRA.
      target_modules: The target modules of LoRA.
    """
    self.model = cast(nn.Module, model)
    self.optimizer_factory = optimizer_factory
    self.max_epochs = max_epochs
    self.batch_size = batch_size
    self.batch_size_per_device = batch_size_per_device
    self.patience = patience
    self.max_steps_per_epoch = max_steps_per_epoch
    self.evals_per_epoch = evals_per_epoch
    self.ema_decay = ema_decay
    self.ema_warmup = ema_warmup
    self._ema = ema_lib.ParameterEMA(self.model, None)  # Replaced per run.
    self._orig_requires_grad: dict[str, bool] = {}
    self._lora_merged = False

    if use_lora:
      self._orig_requires_grad = {
          name: p.requires_grad for name, p in self.model.named_parameters()
      }
      if not isinstance(target_modules, str):
        target_modules = list(target_modules)
      self.lora_config = peft.LoraConfig(
          r=lora_r,
          lora_alpha=lora_alpha,
          lora_dropout=lora_dropout,
          target_modules=target_modules,
          bias="none",
      )
      self.lora_wrapper = peft.get_peft_model(self.model, self.lora_config)  # pyrefly: ignore[bad-argument-type]
      self.optimizer = optimizer_factory(self.lora_wrapper.named_parameters())  # pyrefly: ignore[bad-argument-type]
    else:
      self.lora_wrapper = None
      self.optimizer = optimizer_factory(self.model.named_parameters())  # pyrefly: ignore[bad-argument-type]

  @property
  def target_model(self) -> nn.Module:
    return self.lora_wrapper or self.model

  def fine_tune(
      self,
      examples: Sequence[core.Example],
      validation_examples: Sequence[core.Example] | None = None,
      seed: int | None = None,
      epoch_end_callback: Callable[[EpochState], None] | None = print,
  ) -> None:
    """Fine-tunes the model using the provided examples.

    Args:
      examples: Training examples.
      validation_examples: Validation examples for early stopping. If None, uses
        training examples.
      seed: Random seed for data shuffling.
      epoch_end_callback: Optional callback called after each validation check
        with an `EpochState` snapshot. Useful for checkpointing or logging.

    Raises:
      RuntimeError: If called again after LoRA weights were merged and unloaded.
    """
    if self._lora_merged:
      raise RuntimeError("LoRA weights were already merged.")
    validation_examples = validation_examples or examples

    g = torch.Generator()
    if seed is not None:
      g.manual_seed(seed)

    effective_batch_size = self.batch_size or len(examples)
    micro_batch_size = effective_batch_size
    if self.batch_size_per_device is not None:
      micro_batch_size = min(effective_batch_size, self.batch_size_per_device)
    grad_acc_steps = math.ceil(effective_batch_size / micro_batch_size)
    num_updates_per_epoch = math.ceil(len(examples) / effective_batch_size)
    if self.max_steps_per_epoch is not None:
      num_updates_per_epoch = min(
          num_updates_per_epoch, self.max_steps_per_epoch
      )

    converter = self.target_model.converter
    train_tensors = converter.convert_examples(examples)
    valid_tensors = converter.convert_examples(validation_examples)

    trim = converter.trim_padding
    collate = data_utils.Compose([utils.data.default_collate, trim])
    train_dl = utils.data.DataLoader(
        data_utils.DictTensorDataset(train_tensors),
        batch_size=micro_batch_size,
        shuffle=True,
        generator=g,
        drop_last=False,
        collate_fn=collate,
    )
    train_iter = _cycle_loader(train_dl)

    valid_dl = utils.data.DataLoader(
        data_utils.DictTensorDataset(valid_tensors),
        batch_size=micro_batch_size,
        # Length-sorted batches need less padding; the mean loss is unchanged.
        sampler=valid_tensors["input_token_lens"].argsort(descending=True),
        drop_last=False,
        collate_fn=collate,
    )

    # Perform an initial validation run before training
    tracker = _EarlyStoppingTracker(patience=self.patience)
    initial_val_loss = self._run_validation_epoch(valid_dl)
    tracker.update(initial_val_loss, self.target_model)

    self._ema = ema_lib.ParameterEMA(
        self.target_model, self.ema_decay, self.ema_warmup
    )
    num_updates = math.ceil(num_updates_per_epoch / self.evals_per_epoch)
    for interval in range(self.max_epochs * self.evals_per_epoch):
      self._run_training_epoch(train_iter, num_updates, grad_acc_steps)
      with self._ema.average_parameters(self.target_model):
        val_loss = self._run_validation_epoch(valid_dl)
        is_best = val_loss < tracker.best_loss
        tracker.update(val_loss, self.target_model)
        if epoch_end_callback is not None:
          state = EpochState(
              epoch=interval // self.evals_per_epoch,
              val_loss=val_loss,
              best_val_loss=tracker.best_loss,
              is_best=is_best,
              model=self.target_model,
          )
          epoch_end_callback(state)
      if tracker.should_stop():
        break

    if tracker.best_state:
      self.target_model.load_state_dict(tracker.best_state)

    if self.lora_wrapper:
      self.lora_wrapper.merge_and_unload()
      self.lora_wrapper = None
      self._lora_merged = True
      for name, p in self.model.named_parameters():
        p.requires_grad_(self._orig_requires_grad.get(name, p.requires_grad))

  def _run_training_epoch(
      self,
      train_dl: Iterator[dict[str, torch.Tensor]],
      num_updates: int,
      grad_acc_steps: int,
  ):
    self.target_model.train()

    for _ in range(num_updates):
      self.optimizer.zero_grad()

      for _ in range(grad_acc_steps):
        batch = next(train_dl)
        losses, _ = self.target_model.compute_losses_and_metrics(batch)
        (losses.mean() / grad_acc_steps).backward()

      self.optimizer.step()
      self._ema.update(self.target_model)

  def _run_validation_epoch(self, valid_dl: utils.data.DataLoader) -> float:
    self.target_model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
      for valid_batch in valid_dl:
        losses, _ = self.target_model.compute_losses_and_metrics(valid_batch)
        total_loss += losses.sum().item()
        total_samples += len(losses)

    return total_loss / total_samples
