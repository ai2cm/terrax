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

"""Inputs of a component that carry the state it reads besides its fields.

A model whose state is held by the caller (`functional_api.FunctionalModel`)
calls its components with `Inputs`: the fields a component would be given as a
dict, and a `Context` of the values that a component of a stateful model reads
from state held in modules: dynamic inputs at the time of the state, samples of
random processes and values of diagnostics.

`Inputs` is a read-only mapping of its fields, so a transform reads it as it
reads a dict. The context is a required argument of its constructor: a
transform given `Inputs` returns `Inputs`, most simply
`inputs.with_fields(...)`, so the context reaches every transform called after
it unless a transform builds `Inputs` with another context on purpose.
`transforms.TransformABC` raises if a transform is given `Inputs` and returns
anything else. A transform given a dict returns a dict, as before.

`Inputs` is not a pytree: a function that maps over the leaves of a dict of
fields would otherwise also map over the context. Pass it `inputs.fields`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import dataclasses
from typing import TypeVar

import coordax as cx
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


class Inputs(Mapping[str, cx.Field]):
  """Fields given to a component, with the context of the model calling it."""

  def __init__(self, fields: Mapping[str, cx.Field], context: Context):
    """Initializes the inputs.

    Args:
      fields: Fields by name. If they are `Inputs`, only their fields are used.
      context: Values of the state of the model that components read.
    """
    self._fields = dict(fields)
    self._context = context

  @property
  def fields(self) -> dict[str, cx.Field]:
    """A copy of the fields, as a dict."""
    return dict(self._fields)

  @property
  def context(self) -> Context:
    return self._context

  def with_fields(self, fields: Mapping[str, cx.Field]) -> Inputs:
    """Returns inputs of `fields` with the context of these inputs."""
    return Inputs(fields, self._context)

  def __getitem__(self, key: str) -> cx.Field:
    return self._fields[key]

  def __iter__(self) -> Iterator[str]:
    return iter(self._fields)

  def __len__(self) -> int:
    return len(self._fields)

  def __or__(self, other: Mapping[str, cx.Field]) -> Inputs:
    return self.with_fields(self._fields | dict(other))

  def __ror__(self, other: Mapping[str, cx.Field]) -> Inputs:
    return self.with_fields(dict(other) | self._fields)

  def __repr__(self) -> str:
    return f'Inputs(fields={self._fields!r}, context={self._context!r})'


_T = TypeVar('_T')


def like(inputs: object, outputs: _T) -> _T | Inputs:
  """Returns `outputs` of a transform as the kind of inputs it was given.

  Args:
    inputs: What the transform was called with.
    outputs: Fields the transform computed.

  Returns:
    `outputs` if `inputs` is not `Inputs` or `outputs` already is, otherwise
    `Inputs` of `outputs` with the context of `inputs`.
  """
  # A transform takes a dict from a stateful model and `Inputs` from a
  # functional one; this is the one place the two are told apart.
  if isinstance(inputs, Inputs) and not isinstance(outputs, Inputs):
    return inputs.with_fields(outputs)  # pyrefly: ignore[bad-argument-type]
  return outputs


def fields_of(inputs: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
  """Returns the fields of `inputs` as a dict, which is `inputs` if a dict."""
  if isinstance(inputs, Inputs):
    return inputs.fields
  return inputs  # pyrefly: ignore[bad-return]


def check_outputs(transform: object, inputs: object, outputs: object) -> None:
  """Raises if a transform given `Inputs` returned something else."""
  if isinstance(inputs, Inputs) and not isinstance(outputs, Inputs):
    raise TypeError(
        f'{type(transform).__name__} was called with `Inputs` and returned'
        f' {type(outputs).__name__}, which has no context. Return'
        ' `contexts.like(inputs, outputs)` to keep the context of the inputs,'
        ' or build `contexts.Inputs` with the context to pass on.'
    )


def context_of(inputs: object, reader: object) -> Context:
  """Returns the context of `inputs`, raising if they have none."""
  if not isinstance(inputs, Inputs):
    raise TypeError(
        f'{type(reader).__name__} reads the context of `contexts.Inputs`, and'
        f' was called with {type(inputs).__name__}. It is called by a'
        ' `FunctionalModel`; a caller between the model and this transform'
        ' passed on a dict.'
    )
  return inputs.context
