# Copyright 2024 Google LLC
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

"""API for providing dynamic inputs to Terrax models."""

import abc
from typing import Protocol

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import typing

DynamicInput = typing.DynamicInput


def slice_data_by_time(
    time: typing.Array,
    available_time: typing.Array,
    array: typing.Array,
) -> typing.Array:
  """Returns slice of array at the time closest to `time`."""
  time_indices = jnp.arange(available_time.size)
  approx_index = jdt.interp(time, available_time, time_indices)
  index = jnp.floor(approx_index).astype(int)
  return jax.lax.dynamic_index_in_dim(array, index, keepdims=False)


class TimedInputProtocol(Protocol):
  """Protocol for modules that provide inputs indexed by time.

  This protocol covers two important module groups: (1) dynamic input modules,
  which provide time-indexed data for use as conditioning inputs, and (2)
  coupling modules, which assist in transferring information between different
  model components.
  """

  def __call__(self, time: cx.Field) -> typing.Fields:
    """Returns fields indexed by `time`."""
    ...


class DynamicInputModule(nnx.Module, abc.ABC):
  """Base class for modules that interface with dynamically supplied data."""

  @abc.abstractmethod
  def update_dynamic_inputs(self, dynamic_inputs):
    """Ingests relevant data from `dynamic_inputs` onto the internal state."""
    raise NotImplementedError()

  @abc.abstractmethod
  def __call__(self, time: cx.Field) -> typing.Fields:
    """Returns dynamic data at the specified time."""
    raise NotImplementedError()

  @property
  @abc.abstractmethod
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns coordinate specification of the data this module ingests."""
    raise NotImplementedError()


def _missing_key_error(observation_key: str, dynamic_inputs) -> ValueError:
  # TODO(dkochkov): Consider allowing partial updates.
  return ValueError(
      f'Observation key {observation_key!r} not found in dynamic'
      f' inputs: {dynamic_inputs.keys()}'
  )


def _time_and_data(
    inputs: dict[str, cx.Field],
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
) -> tuple[cx.Field, dict[str, cx.Field]]:
  """Returns the times and the checked variables of a dataset."""
  if 'time' not in inputs:
    raise ValueError(
        f'Dynamic inputs under key {observation_key!r} do not have the'
        f" required 'time' variable: {inputs.keys()}"
    )
  time = inputs['time']
  timedelta = cx.coords.extract(time.coordinate, coordinates.TimeDelta)
  data_dict = {}
  for k, c in keys_to_coords.items():
    if k not in inputs:
      # TODO(dkochkov): Consider allowing partial updates.
      raise ValueError(
          f'Key {k!r} not found in dynamic inputs: {inputs.keys()}'
      )
    v = inputs[k]
    v_timedelta = cx.coords.extract(v.coordinate, coordinates.TimeDelta)
    if v_timedelta != timedelta:
      raise ValueError(f'{v.coordinate=} does not contain {timedelta=}.')
    data_coord = cx.coords.replace_axes(v.coordinate, timedelta, cx.Scalar())
    if data_coord != c:
      raise ValueError(
          f'Coordinate mismatch for key {k!r}: {data_coord=} !='
          f' expected_coord={c}'
      )
    data_dict[k] = v
  return time, data_dict


def _slice(
    available_time: cx.Field, data: dict[str, cx.Field], time: cx.Field
) -> typing.Fields:
  """Returns `data` at the most recent of `available_time` for `time`."""
  outputs = {}
  for k, v in data.items():
    field_index_fn = cx.cmap(slice_data_by_time)
    outputs[k] = field_index_fn(
        time, available_time.untag('timedelta'), v.untag('timedelta')
    )
  return outputs


def sliced_dynamic_inputs(
    dynamic_inputs: dict[str, dict[str, cx.Field]],
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
    time: cx.Field,
) -> typing.Fields:
  """Returns variables of a dataset of dynamic inputs at the specified time.

  Gives what a `DynamicInputSlice` of `keys_to_coords` and `observation_key`
  returns for `time` after `update_dynamic_inputs(dynamic_inputs)`, for a
  caller that holds the dynamic inputs itself.

  Args:
    dynamic_inputs: Datasets by observation key.
    observation_key: Key of the dataset to slice.
    keys_to_coords: Coordinates of the variables to return, without the
      `timedelta` axis of the dataset.
    time: The time to slice at.

  Returns:
    Each variable at the most recent time of the dataset that is not after
    `time`, or at the first time of the dataset if `time` precedes it.
  """
  if observation_key not in dynamic_inputs:
    raise _missing_key_error(observation_key, dynamic_inputs)
  available_time, data = _time_and_data(
      dynamic_inputs[observation_key], observation_key, keys_to_coords
  )
  return _slice(available_time, data, time)


def dynamic_inputs_spec(
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
    optional: bool = False,
) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
  """Returns the specification of the data `sliced_dynamic_inputs` reads.

  Args:
    observation_key: Key of the dataset.
    keys_to_coords: Coordinates of the variables read, without the
      `timedelta` axis of the dataset.
    optional: Whether the specification allows the dataset to be absent.
      `sliced_dynamic_inputs` still raises for an absent dataset; a caller
      that allows absence must handle it before slicing.

  Returns:
    Specification of the variables and of `time`, by observation key.
  """
  wrap = data_specs.OptionalSpec if optional else lambda c: c
  specs = {
      k: wrap(data_specs.CoordSpec.with_any_timedelta(v))
      for k, v in keys_to_coords.items()
  }
  specs['time'] = wrap(data_specs.CoordSpec.with_any_timedelta(cx.Scalar()))
  return {observation_key: specs}


class DynamicInputSlice(DynamicInputModule):
  """Exposes inputs from the most recent available time slice."""

  def __init__(
      self,
      keys_to_coords: dict[str, cx.Coordinate],
      observation_key: str,
      time_axis: int = 0,
      optional_dynamic_spec: bool = False,
  ):
    self.keys_to_coords = keys_to_coords
    self.observation_key = observation_key
    self.time_axis = time_axis
    self.optional_dynamic_spec = optional_dynamic_spec
    mock_dt = coordinates.TimeDelta(np.array([np.timedelta64(1, 'h')]))
    self.time = DynamicInput(
        cx.field(jdt.to_datetime('1970-01-01T00')[np.newaxis], mock_dt)
    )
    dummy_data = {}
    for k, v in self.keys_to_coords.items():
      value = jnp.nan * jnp.zeros(mock_dt.shape + v.shape)
      dummy_data[k] = cx.field(value, mock_dt, v)
    self.data = DynamicInput(dummy_data)

  def update_dynamic_inputs(
      self, dynamic_inputs: dict[str, dict[str, cx.Field]]
  ) -> None:
    if self.observation_key not in dynamic_inputs:
      if self.optional_dynamic_spec:
        return
      raise _missing_key_error(self.observation_key, dynamic_inputs)
    time, data_dict = _time_and_data(
        dynamic_inputs[self.observation_key],
        self.observation_key,
        self.keys_to_coords,
    )
    self.time.set_value(time)
    self.data.set_value(data_dict)

  def __call__(self, time: cx.Field) -> typing.Fields:
    """Returns covariates at the specified time."""
    return _slice(self.time.get_value(), self.data.get_value(), time)

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns coordinate specification of the data this module ingests."""
    return dynamic_inputs_spec(
        self.observation_key, self.keys_to_coords, self.optional_dynamic_spec
    )
