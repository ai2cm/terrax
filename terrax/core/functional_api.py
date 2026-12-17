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

"""Models whose simulation state is held by the caller.

A `FunctionalModel` holds parameters and no simulation state: its methods take
the state as an argument and return the new state. The model is the only code
that builds a state. Its components are not given the state; the model calls
them with `contexts.Inputs` (for a transform, through `call_with_inputs`): the
fields they would be given by a stateful model and a `contexts.Context` of the
values they would read from state held in modules (dynamic inputs at the time
of the state, samples of random processes, values of diagnostics).

`StatefulModel` holds the state of a `FunctionalModel` in variables and
implements `api.Model` with it, so that the code written against `api.Model`
(vectorization, training, rollouts, `api.InferenceModel`) runs a functional
model unchanged. It is the only class of such a model that holds state.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import module_utils
from terrax.core import typing

DynamicInputs = dict[str, dict[str, cx.Field]]
# Prognostics by name, and the states of the random processes and of the
# diagnostics of a model by the name the model gives each.
State = typing.SimulationState[dict[str, typing.Pytree]]


def read_dynamic_input_coords(
    modules: Iterable[nnx.Module],
) -> dict[str, dict[str, cx.Coordinate]]:
  """Returns coordinates of the dynamic inputs that `modules` read.

  Args:
    modules: Components whose `FunctionalDynamicInputFeatures` declare the
      dynamic inputs they read from their context.

  Returns:
    Coordinates at one time, without the `timedelta` axis of the dataset, by
    the key of the dataset and by name.
  """
  coords: dict[str, dict[str, cx.Coordinate]] = {}
  for module in modules:
    for reader in module_utils.retrieve_subclass_modules(
        module, feature_transforms.FunctionalDynamicInputFeatures
    ):
      dataset = coords.setdefault(reader.observation_key, {})
      for name, coord in reader.keys_to_coords.items():
        if dataset.setdefault(name, coord) != coord:
          raise ValueError(
              f'Dynamic input {name!r} of {reader.observation_key!r} is read'
              f' on {dataset[name]} and on {coord}.'
          )
  return coords


def sliced_dynamic_inputs(
    modules: Iterable[nnx.Module],
    dynamic_inputs: DynamicInputs,
    time: cx.Field,
) -> DynamicInputs:
  """Returns the dynamic inputs that `modules` read, at `time`.

  Args:
    modules: Components, see `read_dynamic_input_coords`.
    dynamic_inputs: Datasets of dynamic inputs covering `time`.
    time: Time to slice the dynamic inputs at.

  Returns:
    The most recent values at `time`, for `contexts.Context.dynamic_inputs`.
  """
  return {
      key: dynamic_io.sliced_dynamic_inputs(
          dynamic_inputs, key, keys_to_coords, time
      )
      for key, keys_to_coords in read_dynamic_input_coords(modules).items()
  }


def check_holds_no_state(module: nnx.Module, component: str) -> None:
  """Raises if `module` holds simulation state or dynamic inputs.

  Nothing sets the dynamic inputs of a component of a functional model,
  samples or advances its random processes or resets its diagnostics. The
  model passes the values a component reads in `contexts.Inputs` instead.

  Args:
    module: Component of a functional model.
    component: Description of `module` used in errors.
  """
  state = nnx.state(
      module, nnx.Any(typing.SimulationVariable, typing.DynamicInput)
  )
  leaves = jax.tree_util.tree_leaves_with_path(
      state, is_leaf=lambda x: isinstance(x, nnx.Variable)
  )
  paths = sorted(
      '/'.join(
          str(getattr(k, 'key', getattr(k, 'idx', k)))
          for k in path
          if not isinstance(k, jax.tree_util.GetAttrKey)
      )
      for path, _ in leaves
  )
  if paths:
    raise ValueError(
        f'{component} holds state at {paths}, which nothing sets or advances.'
        ' Read dynamic inputs, random samples and diagnostic values from the'
        ' context of the inputs, with `FunctionalDynamicInputFeatures`,'
        ' `FunctionalRandomnessFeatures` and'
        ' `FunctionalDiagnosticValueFeatures`.'
    )


class FunctionalModel(nnx.Module, abc.ABC):
  """Base class for forecast systems whose state is held by the caller."""

  @abc.abstractmethod
  def initial_state(self, rng: cx.Field) -> State:
    """Returns a state to assimilate into.

    Args:
      rng: Key that the random processes of the model are sampled with.

    Returns:
      State with placeholder prognostics, random processes sampled with `rng`
      and diagnostics before any update.
    """

  @abc.abstractmethod
  def assimilate(
      self,
      state: State,
      inputs: typing.Observation,
      dynamic_inputs: DynamicInputs,
  ) -> State:
    """Returns `state` after assimilating `inputs`."""

  @abc.abstractmethod
  def advance(self, state: State, dynamic_inputs: DynamicInputs) -> State:
    """Returns `state` advanced by one timestep."""

  @abc.abstractmethod
  def observe(
      self,
      state: State,
      queries: typing.Queries,
      dynamic_inputs: DynamicInputs,
  ) -> typing.Observation:
    """Returns the observations of `state` that `queries` specify."""

  @property
  @abc.abstractmethod
  def timestep(self) -> np.timedelta64:
    """Returns the timestep of the model."""

  @property
  @abc.abstractmethod
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the specification of the inputs `assimilate` takes."""

  def diagnostic_values(self, state: State) -> dict[str, cx.Field]:
    """Returns the values of the diagnostics of `state`."""
    del state  # unused.
    return {}

  @property
  def dynamic_input_coords(self) -> dict[str, dict[str, cx.Coordinate]]:
    """Returns coordinates of the dynamic inputs read, by dataset and name.

    The coordinates are those of one time, without the `timedelta` axis of
    the dataset.
    """
    return {}

  @property
  def dynamic_inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns the specification of the dynamic inputs the model takes."""
    specs = {}
    for key, keys_to_coords in self.dynamic_input_coords.items():
      specs |= dynamic_io.dynamic_inputs_spec(key, keys_to_coords)
    return specs

  def __init_subclass__(cls, **kwargs):
    kwargs.setdefault('pytree', False)
    super().__init_subclass__(**kwargs)


class _StateVariables(nnx.Module, pytree=False):
  """Holds a pytree of fields in one variable for each field."""

  def __init__(self, tree: typing.Pytree, variable_type: type[nnx.Variable]):
    with_paths, self._treedef = jax.tree_util.tree_flatten_with_path(
        tree, is_leaf=cx.is_field
    )
    self._paths = tuple(jax.tree_util.keystr(path) for path, _ in with_paths)
    self.variables = nnx.Dict({
        path: variable_type(field)
        for path, (_, field) in zip(self._paths, with_paths)
    })

  def get_value(self) -> typing.Pytree:
    fields = [self.variables[path].get_value() for path in self._paths]
    return jax.tree.unflatten(self._treedef, fields)

  def set_value(self, tree: typing.Pytree) -> None:
    fields, treedef = jax.tree.flatten(tree, is_leaf=cx.is_field)
    if treedef != self._treedef:
      raise ValueError(
          f'State of structure {treedef} cannot be held in variables of'
          f' structure {self._treedef}.'
      )
    for path, field in zip(self._paths, fields):
      self.variables[path].set_value(field)


def _placeholder_dynamic_inputs(
    dynamic_input_coords: dict[str, dict[str, cx.Coordinate]],
) -> DynamicInputs:
  """Returns datasets of one time, as `DynamicInputSlice` holds when built."""
  timedelta = coordinates.TimeDelta(np.array([np.timedelta64(1, 'h')]))
  time = cx.field(jdt.to_datetime('1970-01-01T00')[np.newaxis], timedelta)
  datasets = {}
  for key, keys_to_coords in dynamic_input_coords.items():
    datasets[key] = {
        k: cx.field(
            jnp.nan * jnp.zeros(timedelta.shape + c.shape), timedelta, c
        )
        for k, c in keys_to_coords.items()
    }
    datasets[key]['time'] = time
  return datasets


def _placeholder_rng() -> cx.Field:
  return cx.field(jax.random.key(0))


@nnx.dataclass
class StatefulModel(api.Model):
  """Holds the state of a `FunctionalModel` and steps it in place.

  Attributes:
    model: The model that computes each new state.
    prognostics: Variables holding the prognostics.
    randomness: Variables holding the states of the random processes.
    diagnostics: Variables holding the states of the diagnostics.
    dynamic_inputs: Variables holding the dynamic inputs last given.
  """

  model: FunctionalModel = nnx.data()
  prognostics: _StateVariables = nnx.data(init=False)
  randomness: _StateVariables = nnx.data(init=False)
  diagnostics: _StateVariables = nnx.data(init=False)
  dynamic_inputs: _StateVariables = nnx.data(init=False)

  def __post_init__(self):
    state = self.model.initial_state(_placeholder_rng())
    if state.extras:
      raise ValueError(f'State extras are not supported: {state.extras}')
    self.prognostics = _StateVariables(state.prognostics, typing.Prognostic)
    self.randomness = _StateVariables(state.randomness, typing.Randomness)
    self.diagnostics = _StateVariables(state.diagnostics, typing.Diagnostic)
    self.dynamic_inputs = _StateVariables(
        _placeholder_dynamic_inputs(self.model.dynamic_input_coords),
        typing.DynamicInput,
    )

  def to_vectorized(self, vectorization_specs, **kwargs) -> api.VectorizedModel:
    # `init_randomness_vec_axes` vectorizes `RandomProcessModule` submodules,
    # which this model does not have: it would leave the randomness unsampled.
    if kwargs.get('init_randomness_vec_axes') is not None:
      raise ValueError(
          '`init_randomness_vec_axes` is not supported: the random processes of'
          ' a `FunctionalModel` are not `RandomProcessModule`s.'
      )
    return super().to_vectorized(vectorization_specs, **kwargs)

  def _state(self) -> State:
    return typing.SimulationState(
        prognostics=self.prognostics.get_value(),
        diagnostics=self.diagnostics.get_value(),
        randomness=self.randomness.get_value(),
    )

  def _set_state(self, state: State) -> None:
    self.prognostics.set_value(state.prognostics)
    self.diagnostics.set_value(state.diagnostics)
    self.randomness.set_value(state.randomness)

  @module_utils.ensure_unchanged_state_structure
  def assimilate(self, inputs: typing.Observation) -> None:
    dynamic_inputs = self.dynamic_inputs.get_value()
    self._set_state(
        self.model.assimilate(self._state(), inputs, dynamic_inputs)
    )

  @module_utils.ensure_unchanged_state_structure
  def advance(self) -> None:
    dynamic_inputs = self.dynamic_inputs.get_value()
    self._set_state(self.model.advance(self._state(), dynamic_inputs))

  def observe(self, queries: typing.Queries) -> typing.Observation:
    dynamic_inputs = self.dynamic_inputs.get_value()
    return self.model.observe(self._state(), queries, dynamic_inputs)

  @property
  def timestep(self) -> np.timedelta64:
    return self.model.timestep

  def update_dynamic_inputs(self, dynamic_inputs: DynamicInputs) -> None:
    datasets = {}
    for key, keys_to_coords in self.model.dynamic_input_coords.items():
      if key not in dynamic_inputs:
        raise ValueError(
            f'Observation key {key!r} not found in dynamic inputs:'
            f' {dynamic_inputs.keys()}'
        )
      datasets[key] = {k: dynamic_inputs[key][k] for k in keys_to_coords}
      datasets[key]['time'] = dynamic_inputs[key]['time']
    self.dynamic_inputs.set_value(datasets)

  @module_utils.ensure_unchanged_state_structure
  def initialize_random_processes(self, rng: cx.Field) -> None:
    self.randomness.set_value(self.model.initial_state(rng).randomness)

  @module_utils.ensure_unchanged_state_structure
  def reset_diagnostic_state(self) -> None:
    initial = self.model.initial_state(_placeholder_rng())
    self.diagnostics.set_value(initial.diagnostics)

  def diagnostic_values(self) -> typing.Pytree:
    return self.model.diagnostic_values(self._state())

  @property
  def dynamic_inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    return self.model.dynamic_inputs_spec

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    return self.model.inputs_spec
