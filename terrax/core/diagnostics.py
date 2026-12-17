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

"""Module-based API for calculating diagnostics of Terrax models."""

import abc
import dataclasses
from typing import Any, Protocol

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import contexts
from terrax.core import coordinates
from terrax.core import typing

Diagnostic = typing.Diagnostic


class DiagnosticModule(nnx.Module, abc.ABC):
  """Base API for diagnostic modules."""

  @abc.abstractmethod
  def diagnostic_values(self) -> typing.Pytree:
    """Returns formatted diagnostics computed from the internal module state."""

  @abc.abstractmethod
  def reset_diagnostic_state(self):
    """Resets the internal diagnostic state."""

  @abc.abstractmethod
  def __call__(self, *args, **kwargs) -> None:
    """Updates the internal module state from the inputs."""

  def __init_subclass__(cls, **kwargs):
    kwargs.setdefault('pytree', False)
    super().__init_subclass__(**kwargs)


class TemporalDiagnosticModule(DiagnosticModule):
  """Base class for diagnostics that track time."""

  @abc.abstractmethod
  def advance_clock(self, inputs, *args, **kwargs):
    """Updates the internal state to reflect a time increment."""


class Extract(Protocol):
  """Protocol for diagnostic methods that extract values from a method call."""

  def __call__(
      self,
      result: typing.Pytree,
      *args,
      **kwargs,
  ) -> dict[str, cx.Field]:
    """Extracts diagnostic fields from the callback method result and args."""


class FunctionalDiagnostic(nnx.Module, abc.ABC):
  """Base API for diagnostics whose state is held by the caller.

  The methods mirror those of `TemporalDiagnosticModule`, taking the state as
  an argument and returning the new state where the methods of a
  `DiagnosticModule` read and write the variables of the module. A subclass
  holds no state variables. A `DiagnosticModule` that holds the same state in
  variables is defined as a subclass of it, in the same file.
  """

  @abc.abstractmethod
  def initial_state(self) -> typing.Pytree:
    """Returns the state before any update."""

  @abc.abstractmethod
  def updated_state(
      self, state: typing.Pytree, inputs, *args, **kwargs
  ) -> typing.Pytree:
    """Returns `state` updated from the inputs."""

  @abc.abstractmethod
  def clock_advanced_state(
      self, state: typing.Pytree, inputs: dict[str, Any]
  ) -> typing.Pytree:
    """Returns `state` after a time increment."""

  @abc.abstractmethod
  def values_of_state(self, state: typing.Pytree) -> dict[str, cx.Field]:
    """Returns the formatted diagnostics of `state`."""

  def __init_subclass__(cls, **kwargs):
    kwargs.setdefault('pytree', False)
    super().__init_subclass__(**kwargs)


def _check_and_get_periods(
    interval: np.timedelta64, resolution: np.timedelta64, name: str = 'interval'
) -> int:
  """Checks interval bounds and returns the number of periods."""
  if interval % resolution != np.timedelta64(0, 's'):
    raise ValueError(
        f'{name}({interval}) must be a multiple of resolution({resolution}).'
    )
  periods = interval // resolution
  float_seconds = resolution / np.timedelta64(1, 's')
  if float_seconds != np.floor(float_seconds):
    raise ValueError(
        'resolution must be an integer number of seconds, but '
        f'resolution({resolution}) has {float_seconds} seconds.'
    )
  return int(periods)


def _get_timedelta(
    inputs: dict[str, Any],
    default_timedelta: np.timedelta64 | None,
) -> jdt.Timedelta:
  """Extracts timedelta from inputs or defaults."""
  timedelta = inputs.get('timedelta')
  if timedelta is None:
    if default_timedelta is None:
      raise ValueError(
          'Missing both `timedelta` in `inputs` and `default_timedelta` '
          f'got {inputs.keys()=}'
      )
    timedelta = jdt.to_timedelta(default_timedelta)
  else:
    if default_timedelta is not None:
      raise ValueError(
          'Specifying both `timedelta` in `inputs` and `default_timedelta` '
          f'is error-prone and not supported {inputs.keys()=}'
      )
  if not isinstance(timedelta, jdt.Timedelta):
    raise ValueError(f'timedelta must be Timedelta, got {type(timedelta)}')
  return timedelta


def _update_clock(
    dt: jdt.Timedelta, resolution: np.timedelta64
) -> tuple[jdt.Timedelta, jax.Array]:
  """Returns updated clock and a boolean indicating if resolution was reached."""
  is_update_step = (dt >= resolution).data
  recenter_timedelta = lambda t: t - resolution
  keep_timedelta = lambda t: t
  new_dt = jax.lax.cond(is_update_step, recenter_timedelta, keep_timedelta, dt)
  return new_dt, is_update_step


@nnx.dataclass
class FunctionalCumulativeDiagnostic(FunctionalDiagnostic):
  """Tracks cumulative values of fields in a state the caller holds.

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate]

  def initial_state(self) -> dict[str, cx.Field]:
    """Returns the state before any update, of zeros."""
    return {
        k: cx.field(jnp.zeros(c.shape), c)
        for k, c in self.extract_coords.items()
    }

  def updated_state(
      self, state: dict[str, cx.Field], inputs, *args, **kwargs
  ) -> dict[str, cx.Field]:
    """Returns `state` with the values extracted from the inputs added."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    return state | {k: v + state[k] for k, v in diagnostics.items()}

  def clock_advanced_state(
      self, state: dict[str, cx.Field], inputs: dict[str, Any]
  ) -> dict[str, cx.Field]:
    """Returns `state`, which does not depend on a clock."""
    del inputs  # unused.
    return state

  def values_of_state(self, state: dict[str, cx.Field]) -> dict[str, cx.Field]:
    """Returns the formatted diagnostics of `state`."""
    return dict(state)


@nnx.dataclass
class CumulativeDiagnostic(FunctionalCumulativeDiagnostic, DiagnosticModule):
  """Diagnostic that tracks cumulative value of a dictionary of fields.

  Holds the state of a `FunctionalCumulativeDiagnostic` in its variables.
  """

  def __post_init__(self):
    self.cumulatives = {
        k: Diagnostic(v) for k, v in self.initial_state().items()
    }

  def reset_diagnostic_state(self):
    """Resets the internal diagnostic state."""
    for k, v in self.cumulatives.items():
      v = v.get_value()  # get the underlying Field.
      self.cumulatives[k].set_value(cx.field(jnp.zeros(v.shape), v.coordinate))

  def diagnostic_values(self) -> typing.Pytree:
    return self.values_of_state(
        {k: v.get_value() for k, v in self.cumulatives.items()}
    )

  def __call__(self, inputs, *args, **kwargs):
    state = {k: v.get_value() for k, v in self.cumulatives.items()}
    for k, v in self.updated_state(state, inputs, *args, **kwargs).items():
      self.cumulatives[k].set_value(v)


@nnx.dataclass
class FunctionalInstantDiagnostic(FunctionalDiagnostic):
  """Tracks instant value of a dictionary of fields in a state the caller holds.

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate]

  def initial_state(self) -> dict[str, cx.Field]:
    """Returns the state before any update, of zeros."""
    return {
        k: cx.field(jnp.zeros(c.shape), c)
        for k, c in self.extract_coords.items()
    }

  def updated_state(
      self, state: dict[str, cx.Field], inputs, *args, **kwargs
  ) -> dict[str, cx.Field]:
    """Returns `state` with the values extracted from the inputs."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    unknown = set(diagnostics) - set(state)
    if unknown:
      raise KeyError(
          f'extract returned {sorted(unknown)}, which are not in'
          f' extract_coords: {sorted(state)}'
      )
    return state | diagnostics

  def clock_advanced_state(
      self, state: dict[str, cx.Field], inputs: dict[str, Any]
  ) -> dict[str, cx.Field]:
    """Returns `state`, which does not depend on a clock."""
    del inputs  # unused.
    return state

  def values_of_state(self, state: dict[str, cx.Field]) -> dict[str, cx.Field]:
    """Returns the formatted diagnostics of `state`."""
    return dict(state)


@nnx.dataclass
class InstantDiagnostic(FunctionalInstantDiagnostic, DiagnosticModule):
  """Diagnostic that tracks instant value of a dictionary of fields.

  Holds the state of a `FunctionalInstantDiagnostic` in its variables.
  """

  def __post_init__(self):
    self.instants = {k: Diagnostic(v) for k, v in self.initial_state().items()}

  def reset_diagnostic_state(self):
    """Resets the internal diagnostic state."""
    for k, v in self.instants.items():
      v = v.get_value()  # get the underlying Field.
      self.instants[k].set_value(cx.field(jnp.zeros(v.shape), v.coordinate))

  def diagnostic_values(self) -> typing.Pytree:
    return self.values_of_state(
        {k: v.get_value() for k, v in self.instants.items()}
    )

  def __call__(self, inputs, *args, **kwargs):
    state = {k: v.get_value() for k, v in self.instants.items()}
    for k, v in self.updated_state(state, inputs, *args, **kwargs).items():
      self.instants[k].set_value(v)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class IntervalDiagnosticState:
  """State of an `IntervalDiagnostic`, held outside the module.

  Attributes:
    dt_mod_freq: Time since the last sub-interval update.
    since_last_update: The accumulated values since the last sub-interval.
    latest_update: The accumulated values since the last clock advance when
      `accumulation_frequency` is set, otherwise empty.
    per_period: The accumulated values for each `resolution` sub-interval.
    instants: The most recent values when `include_instant` is set, otherwise
      empty.
  """

  dt_mod_freq: cx.Field
  since_last_update: dict[str, cx.Field]
  latest_update: dict[str, cx.Field]
  per_period: dict[str, cx.Field]
  instants: dict[str, cx.Field]


@nnx.dataclass
class FunctionalIntervalDiagnostic(FunctionalDiagnostic):
  """Tracks interval-accumulated values of fields in a state the caller holds.

  The state tracks values accumulated over time `interval`, discretized into
  sub-intervals of duration `resolution`. Time is held fixed between
  `clock_advanced_state` calls:
    * `updated_state` extracts diagnostic values and accumulates them for the
      current clock step (and updates `{k}_instant` immediately when
      `include_instant=True`).
    * `clock_advanced_state` advances the clock by `timedelta` (no larger than
      `resolution`). When `accumulation_frequency` is set, values accumulated
      since the previous clock advance are added to the sub-interval total
      only when the updated clock is a multiple of `accumulation_frequency`, and
      the per-step accumulator (`latest_update`) is reset to zero. When the
      clock reaches `resolution`, the completed sub-interval total is committed
      to `per_period`.

  `values_of_state` returns the accumulated values over the last completed
  `interval` (not including in-progress accumulation since the last completed
  `resolution` sub-interval), along with `{k}_instant` from the most recent
  `updated_state` if `include_instant=True`. If `include_dt_offset=True`,
  `timedelta_since_sub_interval` is also included, primarily for debugging.

  Examples::

    # 6-hour cumulative precipitation, with output resolution of up to 2 hours.
    six_hr = np.timedelta64(6, 'h')
    two_hr = np.timedelta64(2, 'h')
    FunctionalIntervalDiagnostic(
        get_precip, precip_coords, six_hr, resolution=two_hr
    )

    # weekly accumulated temperature, with output resolution of up to 1 day.
    # Note: To obtain a weekly mean, you must explicitly divide the result
    # by the number of accumulation steps (7 in this case) downstream.
    seven_days = np.timedelta64(7, 'D')
    one_day = np.timedelta64(1, 'D')
    FunctionalIntervalDiagnostic(
        get_temp, temp_coords, seven_days, resolution=one_day
    )

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
    interval: The total time interval or a dictionary of time intervals over
      which to compute accumulated diagnostics.
    resolution: The duration of sub-intervals over which values are accumulated.
    default_timedelta: Time increment to use in `clock_advanced_state` if
      explicit `timedelta` is not provided in the inputs. If specified,
      `resolution` (and `accumulation_frequency`, if set) must be a multiple of
      `default_timedelta`.
    accumulation_frequency: Optional frequency at which diagnostic values are
      accumulated in `clock_advanced_state`. If specified, `resolution` must be
      a multiple of `accumulation_frequency`.
    include_instant: Whether to include `{k}_instant` diagnostics with values
      from the most recent `updated_state`.
    include_dt_offset: Whether to include `timedelta_since_sub_interval` for the
      time since the last sub-interval update.
    interval_axis: The coordinate axis for the interval dimension.
    periods: The number of `resolution` sub-intervals that are tracked.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate]
  interval: np.timedelta64 | dict[str, np.timedelta64]
  resolution: np.timedelta64
  default_timedelta: np.timedelta64 | None = None
  accumulation_frequency: np.timedelta64 | None = None
  include_instant: bool = False
  include_dt_offset: bool = False
  interval_axis: coordinates.TimeDelta = nnx.static(init=False)
  periods: int = nnx.static(init=False)

  def __post_init__(self):
    if isinstance(self.interval, np.timedelta64):
      self._intervals = {'': self.interval}
    else:
      self._intervals = self.interval

    max_interval = np.timedelta64(0, 's')
    for name, interval in self._intervals.items():
      _check_and_get_periods(interval, self.resolution, f'interval[{name}]')
      max_interval = max(max_interval, interval)

    self.periods = _check_and_get_periods(
        max_interval, self.resolution, 'max_interval'
    )

    if self.accumulation_frequency is not None:
      if self.resolution % self.accumulation_frequency != np.timedelta64(
          0, 's'
      ):
        raise ValueError(
            f'{self.resolution=} must be a multiple of '
            f'{self.accumulation_frequency=}.'
        )
      if self.default_timedelta is not None:
        timedelta = self.default_timedelta
        if self.accumulation_frequency % timedelta != np.timedelta64(0, 's'):
          raise ValueError(
              f'{self.accumulation_frequency=} must be a multiple of '
              f'{self.default_timedelta=}.'
          )

    interval_deltas = np.arange(-self.periods, 0) * self.resolution
    self.interval_axis = coordinates.TimeDelta(interval_deltas)

  def initial_state(self) -> IntervalDiagnosticState:
    """Returns the state before any update, of zeros."""
    zeros = lambda c: cx.field(jnp.zeros(c.shape), c)
    with_intrvl = lambda c: cx.coords.compose(self.interval_axis, c)
    coords = self.extract_coords
    has_latest = self.accumulation_frequency is not None
    return IntervalDiagnosticState(
        dt_mod_freq=cx.field(jdt.Timedelta()),
        since_last_update={k: zeros(c) for k, c in coords.items()},
        latest_update=(
            {k: zeros(c) for k, c in coords.items()} if has_latest else {}
        ),
        per_period={k: zeros(with_intrvl(c)) for k, c in coords.items()},
        instants=(
            {k: zeros(c) for k, c in coords.items()}
            if self.include_instant
            else {}
        ),
    )

  def clock_advanced_state(
      self, state: IntervalDiagnosticState, inputs: dict[str, Any]
  ) -> IntervalDiagnosticState:
    """Returns `state` with the clock advanced and accumulations updated.

    Args:
      state: The state to advance.
      inputs: A dictionary holding `timedelta` when the module has no
        `default_timedelta`.
    """
    timedelta = _get_timedelta(inputs, self.default_timedelta)
    dt = state.dt_mod_freq + timedelta
    should_accumulate = None
    if self.accumulation_frequency is not None:
      freq = jdt.to_timedelta(self.accumulation_frequency)
      should_accumulate = (dt == freq * (dt // freq)).data
    new_dt, is_update_step = _update_clock(dt, self.resolution)

    new_since_last = {}
    new_latest = dict(state.latest_update)
    new_per_period = {}
    for k in self.extract_coords:
      per_period = state.per_period[k]
      since_last = state.since_last_update[k]
      if should_accumulate is not None:
        v = state.latest_update[k]
        inc = jax.lax.cond(
            should_accumulate,
            lambda x: x,
            cx.field(0.0).broadcast_like,
            v,
        )
        since_last = since_last + inc
        new_latest[k] = cx.field(0.0).broadcast_like(v)

      def _update_per_period(per_period, since_last):
        updated = jnp.concatenate([per_period[1:], since_last[None]])
        return jnp.where(is_update_step, updated, per_period)

      i_ax = self.interval_axis
      per_period = per_period.untag(i_ax)
      update_per_period = cx.cmap(_update_per_period, out_axes=per_period.dims)
      new_per_period[k] = update_per_period(per_period, since_last).tag(i_ax)
      new_since_last[k] = jax.lax.cond(
          is_update_step,
          cx.field(0.0).broadcast_like,
          lambda x: x,
          since_last,
      )
    return IntervalDiagnosticState(
        dt_mod_freq=new_dt,
        since_last_update=new_since_last,
        latest_update=new_latest,
        per_period=new_per_period,
        instants=state.instants,
    )

  def values_of_state(self, state: IntervalDiagnosticState) -> typing.Pytree:
    """Returns the formatted diagnostics of `state`."""
    values = {}
    periods = self.periods
    for name, interval in self._intervals.items():
      target_period = interval // self.resolution
      index = periods - int(target_period)
      for k, v in state.per_period.items():
        # pylint: disable=cell-var-from-loop
        sum_fn = cx.cmap(lambda x: jnp.sum(x[index:], axis=0))
        # pylint: enable=cell-var-from-loop
        sum_over_intervals = sum_fn(v.untag(self.interval_axis))
        out_key = f'{k}_{name}' if name else k
        values[out_key] = sum_over_intervals
    if self.include_instant:
      for k, v in state.instants.items():
        values[k + '_instant'] = v
    if self.include_dt_offset:
      values['timedelta_since_sub_interval'] = state.dt_mod_freq
    return values

  def updated_state(
      self, state: IntervalDiagnosticState, inputs, *args, **kwargs
  ) -> IntervalDiagnosticState:
    """Returns `state` with the values extracted from the inputs accumulated."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    to_latest = self.accumulation_frequency is not None
    target = dict(state.latest_update if to_latest else state.since_last_update)
    instants = dict(state.instants)
    for k, v in diagnostics.items():
      if k in self.extract_coords:
        target[k] = target[k] + v
        if self.include_instant:
          instants[k] = v.order_as(self.extract_coords[k])
    return IntervalDiagnosticState(
        dt_mod_freq=state.dt_mod_freq,
        since_last_update=state.since_last_update if to_latest else target,
        latest_update=target if to_latest else state.latest_update,
        per_period=state.per_period,
        instants=instants,
    )


@nnx.dataclass
class IntervalDiagnostic(
    FunctionalIntervalDiagnostic, TemporalDiagnosticModule
):
  """A diagnostic that tracks interval-accumulated values of fields.

  Holds the state of a `FunctionalIntervalDiagnostic`, which describes the
  accumulation and the constructor arguments, in its variables. Internal time
  is held fixed between `advance_clock` calls: `__call__` updates the state
  from the inputs, `advance_clock` advances the clock and `diagnostic_values`
  returns the formatted diagnostics.

  Attributes:
    dt_mod_freq: Time since the last sub-interval update.
    since_last_update: The accumulated values since the last sub-interval.
    latest_update: The accumulated values from `__call__` since the last
      `advance_clock` when `accumulation_frequency` is set.
    per_period: The accumulated values for each `resolution` sub-interval.
  """

  dt_mod_freq: typing.Diagnostic = nnx.data(init=False)
  since_last_update: dict[str, typing.Diagnostic] = nnx.data(
      init=False
  )
  latest_update: dict[str, typing.Diagnostic] = nnx.data(init=False)
  per_period: dict[str, typing.Diagnostic] = nnx.data(init=False)

  def __post_init__(self):
    super().__post_init__()
    state = self.initial_state()
    variables = lambda fields: {k: Diagnostic(v) for k, v in fields.items()}
    self.latest_update = variables(state.latest_update)
    self.dt_mod_freq = typing.Diagnostic(state.dt_mod_freq)
    self.since_last_update = variables(state.since_last_update)
    self.per_period = variables(state.per_period)
    if self.include_instant:
      self.instants = variables(state.instants)

  def reset_diagnostic_state(self):
    """Resets the internal diagnostic state."""
    self.dt_mod_freq.set_value(cx.field(jdt.Timedelta()))  # pyrefly: ignore[bad-argument-type]
    zeros_like = lambda v: cx.field(
        jnp.zeros_like(v.get_value().data), v.get_value().coordinate
    )
    for k in self.extract_coords:
      self.since_last_update[k].set_value(zeros_like(self.since_last_update[k]))
      self.per_period[k].set_value(zeros_like(self.per_period[k]))
      if self.accumulation_frequency is not None:
        self.latest_update[k].set_value(zeros_like(self.latest_update[k]))
      if self.include_instant:
        self.instants[k].set_value(zeros_like(self.instants[k]))

  def _state(self) -> IntervalDiagnosticState:
    """Returns the state held in the variables of this module."""
    values = lambda variables: {k: v.get_value() for k, v in variables.items()}
    return IntervalDiagnosticState(
        dt_mod_freq=self.dt_mod_freq.get_value(),
        since_last_update=values(self.since_last_update),
        latest_update=values(self.latest_update),
        per_period=values(self.per_period),
        instants=values(self.instants) if self.include_instant else {},
    )

  def _set_state(self, state: IntervalDiagnosticState) -> None:
    """Writes `state` to the variables of this module."""
    self.dt_mod_freq.set_value(state.dt_mod_freq)
    for k, v in state.since_last_update.items():
      self.since_last_update[k].set_value(v)
    for k, v in state.latest_update.items():
      self.latest_update[k].set_value(v)
    for k, v in state.per_period.items():
      self.per_period[k].set_value(v)
    for k, v in state.instants.items():
      self.instants[k].set_value(v)

  def advance_clock(self, inputs, *args, **kwargs):
    """Advances the internal clock and updates interval accumulations."""
    del args, kwargs  # unused.
    self._set_state(self.clock_advanced_state(self._state(), inputs))

  def diagnostic_values(self) -> typing.Pytree:
    """Returns formatted diagnostics computed from the internal module state."""
    return self.values_of_state(self._state())

  def __call__(self, inputs, *args, **kwargs):
    """Updates the internal module state from the inputs."""
    self._set_state(self.updated_state(self._state(), inputs, *args, **kwargs))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TimeOffsetDiagnosticState:
  """State of a `TimeOffsetDiagnostic`, held outside the module.

  Attributes:
    dt_mod_freq: Time since the last interval update.
    latest_update: The most recent extracted values.
    past_values: The stored values for each `resolution` step into the past.
  """

  dt_mod_freq: cx.Field
  latest_update: dict[str, cx.Field]
  past_values: dict[str, cx.Field]


@nnx.dataclass
class FunctionalTimeOffsetDiagnostic(FunctionalDiagnostic):
  """Tracks field values at past offsets in a state the caller holds.

  The state stores the values extracted at previous simulation steps, and
  `values_of_state` returns those with temporal `offset`. Time is held fixed
  between `clock_advanced_state` calls, which provide the temporal context for
  the values recorded by `updated_state`.

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
    offset: Timedelta or a dict of timedeltas to provide diagnostics for. If
      specified as a dict, the output keys include a suffix from the dict keys.
    resolution: The duration of sub-intervals at which values are stored. Must
      evenly divide `offset` and `default_timedelta` if specified.
    default_timedelta: Time increment to use in `clock_advanced_state` if
      explicit 'timedelta' of type jdt.Timedelta is not provided in the inputs.
    include_dt_offset: Whether to include an additional diagnostic for the time
      since the last sub-interval update, useful for debugging.
    output_mapping: Dict providing optional renaming for keys in diagnostic
      values mapping default suffixed keys to user-specified ones.
    offset_axis: The coordinate axis for the offset dimension.
    periods: The number of `resolution` steps into the past that are stored.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate] = nnx.static()
  offset: np.timedelta64 | dict[str, np.timedelta64] = nnx.static()
  resolution: np.timedelta64 = nnx.static()
  default_timedelta: np.timedelta64 | None = nnx.static(default=None)
  include_dt_offset: bool = nnx.static(default=False)
  output_mapping: dict[str, str] = nnx.static(default_factory=dict)
  offset_axis: coordinates.TimeDelta = nnx.static(init=False)
  periods: int = nnx.static(init=False)

  def __post_init__(self):
    if isinstance(self.offset, np.timedelta64):
      self._offsets = {'': self.offset}
    else:
      self._offsets = self.offset

    max_offset = np.timedelta64(0, 's')
    for name, offset in self._offsets.items():
      _check_and_get_periods(offset, self.resolution, f'offset[{name}]')
      max_offset = max(max_offset, offset)
    self.periods = _check_and_get_periods(
        max_offset, self.resolution, 'max_offset'
    )
    offset_deltas = np.arange(-self.periods, 1) * self.resolution
    self.offset_axis = coordinates.TimeDelta(offset_deltas)

  def initial_state(self) -> TimeOffsetDiagnosticState:
    """Returns the state before any update, of zeros."""
    zeros = lambda c: cx.field(jnp.zeros(c.shape), c)
    with_offset = lambda c: cx.coords.compose(self.offset_axis, c)
    coords = self.extract_coords
    return TimeOffsetDiagnosticState(
        dt_mod_freq=cx.field(jdt.Timedelta()),
        latest_update={k: zeros(c) for k, c in coords.items()},
        past_values={k: zeros(with_offset(c)) for k, c in coords.items()},
    )

  def clock_advanced_state(
      self, state: TimeOffsetDiagnosticState, inputs: dict[str, Any]
  ) -> TimeOffsetDiagnosticState:
    """Returns `state` with the clock advanced and past values updated.

    Args:
      state: The state to advance.
      inputs: A dictionary holding `timedelta` when the module has no
        `default_timedelta`.
    """
    timedelta = _get_timedelta(inputs, self.default_timedelta)
    dt = state.dt_mod_freq + timedelta
    new_dt, is_update_step = _update_clock(dt, self.resolution)

    new_past_values = {}
    for k in self.extract_coords:
      past = state.past_values[k]
      latest = state.latest_update[k]

      def _update_past(past, latest):
        updated = jnp.concatenate([past[1:], latest[None]])
        return jnp.where(is_update_step, updated, past)

      past = past.untag(self.offset_axis)
      update_past = cx.cmap(_update_past, out_axes=past.dims)
      new_past_values[k] = update_past(past, latest).tag(self.offset_axis)
    return TimeOffsetDiagnosticState(
        dt_mod_freq=new_dt,
        latest_update=state.latest_update,
        past_values=new_past_values,
    )

  def values_of_state(self, state: TimeOffsetDiagnosticState) -> typing.Pytree:
    """Returns the formatted diagnostics of `state`."""
    values = {}
    periods = self.periods
    for key_suffix, offset in self._offsets.items():
      target_period = offset // self.resolution
      index = periods - int(target_period)
      for k, field in state.past_values.items():
        # pylint: disable=cell-var-from-loop
        selected = cx.cmap(lambda x: x[index])(field.untag(self.offset_axis))
        # pylint: enable=cell-var-from-loop
        out_key = f'{k}_{key_suffix}' if key_suffix else k
        out_key = self.output_mapping.get(out_key, out_key)
        values[out_key] = selected

    if self.include_dt_offset:
      values['timedelta_since_sub_interval'] = state.dt_mod_freq
    return values

  def updated_state(
      self, state: TimeOffsetDiagnosticState, inputs, *args, **kwargs
  ) -> TimeOffsetDiagnosticState:
    """Returns `state` with the values extracted from the inputs recorded."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    latest_update = dict(state.latest_update)
    for k, v in diagnostics.items():
      if k in self.extract_coords:
        latest_update[k] = v
    return TimeOffsetDiagnosticState(
        dt_mod_freq=state.dt_mod_freq,
        latest_update=latest_update,
        past_values=state.past_values,
    )


@nnx.dataclass
class TimeOffsetDiagnostic(
    FunctionalTimeOffsetDiagnostic, TemporalDiagnosticModule
):
  """A diagnostic that tracks field values at given backwards-looking offset.

  This diagnostic enables retrieval of field values saved at previous simulation
  steps. A call to ``diagnostic_values`` returns values with teporal `offset`
  that are saved on the module's internal state. To provide the temporal context
  for the value updates, this module requires an explicit call to
  `advance_clock` method.

  Holds the state of a `FunctionalTimeOffsetDiagnostic`, which describes the
  constructor arguments, in its variables.

  Attributes:
    dt_mod_freq: Time since the last interval update.
    latest_update: The most recent values from `__call__`.
    past_values: The stored values for each `resolution` step into the past.
  """

  dt_mod_freq: typing.Diagnostic = nnx.data(init=False)
  latest_update: dict[str, typing.Diagnostic] = nnx.data(init=False)
  past_values: dict[str, typing.Diagnostic] = nnx.data(init=False)

  def __post_init__(self):
    super().__post_init__()
    state = self.initial_state()
    variables = lambda fields: {k: Diagnostic(v) for k, v in fields.items()}
    self.dt_mod_freq = typing.Diagnostic(state.dt_mod_freq)
    self.latest_update = variables(state.latest_update)
    self.past_values = variables(state.past_values)

  def reset_diagnostic_state(self):
    """Resets the internal diagnostic state."""
    self.dt_mod_freq.set_value(cx.field(jdt.Timedelta()))  # pyrefly: ignore[bad-argument-type]
    zeros_like = lambda v: cx.field(
        jnp.zeros_like(v.get_value().data), v.get_value().coordinate
    )
    for k in self.extract_coords:
      self.latest_update[k].set_value(zeros_like(self.latest_update[k]))
      self.past_values[k].set_value(zeros_like(self.past_values[k]))

  def _state(self) -> TimeOffsetDiagnosticState:
    """Returns the state held in the variables of this module."""
    values = lambda variables: {k: v.get_value() for k, v in variables.items()}
    return TimeOffsetDiagnosticState(
        dt_mod_freq=self.dt_mod_freq.get_value(),
        latest_update=values(self.latest_update),
        past_values=values(self.past_values),
    )

  def _set_state(self, state: TimeOffsetDiagnosticState) -> None:
    """Writes `state` to the variables of this module."""
    self.dt_mod_freq.set_value(state.dt_mod_freq)
    for k, v in state.latest_update.items():
      self.latest_update[k].set_value(v)
    for k, v in state.past_values.items():
      self.past_values[k].set_value(v)

  def advance_clock(self, inputs, *args, **kwargs):
    """Advances the internal clock and updates past values."""
    del args, kwargs  # unused.
    self._set_state(self.clock_advanced_state(self._state(), inputs))

  def diagnostic_values(self) -> typing.Pytree:
    """Returns formatted diagnostics computed from the internal module state."""
    return self.values_of_state(self._state())

  def __call__(self, inputs, *args, **kwargs):
    """Updates the internal module state from the inputs."""
    self._set_state(self.updated_state(self._state(), inputs, *args, **kwargs))


@nnx.dataclass
class ExtractTransformedOutputs(nnx.Module):
  """Extract module that applies `transform` to the diagnosed module outputs."""

  transform: typing.Transform = nnx.data()
  prognostics_arg_key: str | int | None = None

  def _extract_prognostics(
      self, result, *args, **kwargs
  ) -> dict[str, cx.Field]:
    if self.prognostics_arg_key is None:
      prognostics = result
    elif isinstance(self.prognostics_arg_key, int):
      prognostics = args[self.prognostics_arg_key]
    else:
      prognostics = kwargs.get(self.prognostics_arg_key)
    if not isinstance(prognostics, dict):
      raise ValueError(
          f'Prognostics must be a dictionary, got {type(prognostics)=} instead.'
      )
    return prognostics

  def __call__(self, result, *args, **kwargs) -> dict[str, cx.Field]:
    prognostics = self._extract_prognostics(result, *args, **kwargs)
    return self.transform(prognostics)


@nnx.dataclass
class ExtractFixedQueryObservations(nnx.Module):
  """Extract module that evaluates observation operator with a fixed query.

  This module extracts values by calling `observation_operator` with a fixed
  `query`. The prognostics data is extracted from the arguments passed to the
  `__call__` method, based on `prognostics_arg_key`. An optional `transform` can
  be applied to the results of the observation.

  Attributes:
    observation_operator: An ObservationOperator module to be evaluated.
    query: A fixed query for the `observation_operator` to generate outputs.
    prognostics_arg_key: The key or index used to extract the prognostics
      dictionary from the arguments passed to `__call__`. Prognostics are passed
      to the observation operator together with the `query`.
    transform: An optional function to apply to the outputs returned by the
      `observation_operator`.
  """

  observation_operator: typing.ObservationOperator = nnx.data()
  query: dict[str, cx.Coordinate | cx.Field] = nnx.data()
  prognostics_arg_key: str | int = 'prognostics'
  transform: typing.Transform | None = None

  def _extract_prognostics(self, *args, **kwargs) -> dict[str, cx.Field]:
    if isinstance(self.prognostics_arg_key, int):
      prognostics = args[self.prognostics_arg_key]
    else:
      prognostics = kwargs.get(self.prognostics_arg_key)
    if not isinstance(prognostics, dict):
      raise ValueError(
          f'Prognostics must be a dictionary, got {type(prognostics)=} instead.'
      )
    return prognostics

  def __call__(self, result, *args, **kwargs) -> dict[str, cx.Field]:
    del result  # unused.
    prognostics = self._extract_prognostics(*args, **kwargs)
    # A model whose state is held by the caller passes `context=`.
    context = kwargs.get('context', contexts.Context())
    extracted = contexts.observe_with_context(
        self.observation_operator, prognostics, context, self.query
    )
    if self.transform is not None:
      extracted = contexts.call_with_context(self.transform, extracted, context)
    return extracted
