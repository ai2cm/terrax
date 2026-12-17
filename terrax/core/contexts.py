# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inputs of a component with the state it reads besides its fields.

A model whose state is held by the caller (`functional_api.FunctionalModel`)
calls its components with `Inputs`: the dict of fields a component would be
given, and a `Context` of the values that a component of a stateful model
reads from state held in modules: dynamic inputs at the time of the state,
samples of random processes and values of diagnostics.

Transforms take `Inputs` in `transforms.TransformABC.call_with_inputs`. By
default it calls the transform with the fields and returns the result with the
same context, so most transforms need no change to be called this way. The
transforms that read the context, and those that call other transforms and so
pass the context on, implement `call_with_inputs` themselves.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import coordax as cx
from flax import nnx
import jax


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Context:
  """Values of the state of a model that its components read.

  Attributes:
    dynamic_inputs: Dynamic inputs at the time of the state, by the key of
      their dataset and by name.
    randomness: Samples of random processes, by name.
    diagnostics: Values of diagnostics, by name.
  """

  dynamic_inputs: dict[str, dict[str, cx.Field]] = dataclasses.field(
      default_factory=dict
  )
  randomness: dict[str, cx.Field] = dataclasses.field(default_factory=dict)
  diagnostics: dict[str, cx.Field] = dataclasses.field(default_factory=dict)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Inputs:
  """Fields given to a component, with the context of the model calling it.

  Attributes:
    fields: Fields by name.
    context: Values of the state of the model that components read.
  """

  fields: dict[str, cx.Field]
  context: Context

  def replace_fields(self, fields: dict[str, cx.Field]) -> Inputs:
    """Returns inputs of `fields` alone, with the context of these inputs."""
    return Inputs(fields, self.context)


def call_with_context(
    transform: Callable[[dict[str, cx.Field]], dict[str, cx.Field]],
    fields: dict[str, cx.Field],
    context: Context,
) -> dict[str, cx.Field]:
  """Returns `transform` of `fields`, called with `context` if it takes one.

  A `transforms.TransformABC` takes one, through its `call_with_inputs`. The
  `typing.Transform` protocol asks only for `__call__`, so that a transform
  that is not a `TransformABC` is called with the fields alone.
  """
  call_with_inputs = getattr(transform, 'call_with_inputs', None)
  if call_with_inputs is None:
    return transform(fields)
  return call_with_inputs(Inputs(fields, context)).fields


def observe_with_context(
    operator: Any,
    fields: dict[str, cx.Field],
    context: Context,
    query: dict[str, Any],
) -> dict[str, cx.Field]:
  """Returns observations of `fields`, made with `context` if it is taken.

  An `observation_operators.ObservationOperatorABC` takes one, through its
  `observe_with_inputs`. The `typing.ObservationOperator` protocol asks only
  for `observe`, so that any other operator observes the fields alone.
  """
  observe_with_inputs = getattr(operator, 'observe_with_inputs', None)
  if observe_with_inputs is None:
    return operator.observe(fields, query)
  return observe_with_inputs(Inputs(fields, context), query)


def output_shapes_with_context(
    transform: Callable[[dict[str, cx.Field]], dict[str, cx.Field]],
    input_shapes: dict[str, cx.Field],
    context_shapes: Context,
) -> dict[str, cx.Field]:
  """Returns shapes of the fields `call_with_context` returns."""
  return nnx.eval_shape(
      call_with_context, transform, input_shapes, context_shapes
  )
