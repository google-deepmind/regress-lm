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

"""Custom Pytorch optimizers."""

from collections.abc import Callable, Sequence

from torch import nn
from torch import optim

NamedParameters = list[tuple[str, nn.Parameter]]


def unnamed(
    factory: Callable[[list[nn.Parameter]], optim.Optimizer],
) -> Callable[[NamedParameters], optim.Optimizer]:
  return lambda named_params: factory([p for _, p in named_params])


class HybridOptimizer(optim.Optimizer):
  """Wraps two optimizers (e.g. Muon + AdamW) behind a single interface."""

  def __init__(
      self, optimizer_1: optim.Optimizer, optimizer_2: optim.Optimizer
  ):
    self.optimizer_1 = optimizer_1
    self.optimizer_2 = optimizer_2
    self.defaults = {}
    self.state = {}  # pyrefly: ignore[bad-assignment]

  @property
  def param_groups(self):
    return self.optimizer_1.param_groups + self.optimizer_2.param_groups

  @param_groups.setter
  def param_groups(self, _):
    pass

  def step(self, closure=None):
    self.optimizer_1.step()
    self.optimizer_2.step()

  def zero_grad(self, set_to_none: bool = True):
    self.optimizer_1.zero_grad(set_to_none=set_to_none)
    self.optimizer_2.zero_grad(set_to_none=set_to_none)

  def state_dict(self):
    return {
        "optimizer_1": self.optimizer_1.state_dict(),
        "optimizer_2": self.optimizer_2.state_dict(),
    }

  def load_state_dict(self, sd):
    self.optimizer_1.load_state_dict(sd["optimizer_1"])
    self.optimizer_2.load_state_dict(sd["optimizer_2"])


DEFAULT_NON_MUON_NAMES = (
    "embed",  # Catches encoder.embedding and embed_tokens
    "tgt_tok_emb",  # Catches self.tgt_tok_emb (not matched by "embed")
    "shared",  # Standard for tied weights
    "generator",  # Catches self.generator (MLP to decoder vocab)
    "lm_head",  # Safety for T5Gemma/Transformers backends
    "output",  # Safety for various encoder types
)


def muon_adamw(
    params: NamedParameters,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    non_muon_names: Sequence[str] = DEFAULT_NON_MUON_NAMES,
):
  """Returns a hybrid optimizer with Muon and AdamW."""
  excluded = tuple(s.lower() for s in non_muon_names)
  muon_params, adamw_no_decay = [], []

  for name, p in params:
    if p.ndim == 2 and not any(s in name.lower() for s in excluded):
      muon_params.append(p)
    else:
      # Biases, LayerNorm scales, embeddings, and output heads (even if 2D)
      # are never weight-decayed to avoid logit shrinkage and embedding decay.
      adamw_no_decay.append(p)

  adamw_opt = optim.AdamW(adamw_no_decay, lr=lr, weight_decay=0.0)
  if not muon_params:
    return adamw_opt
  muon_opt = optim.Muon(
      muon_params,
      lr=lr,
      weight_decay=weight_decay,
      adjust_lr_fn="match_rms_adamw",
  )
  return HybridOptimizer(muon_opt, adamw_opt)
