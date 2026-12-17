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

"""Tests of models whose state is held by the caller."""

import dataclasses

from absl.testing import absltest
import chex
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import functional_api
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing

_T0 = jdt.Datetime.from_isoformat('2000-01-01')
_INCREMENT = 0.5
# Values of the dynamic input at `_T0` and one and two hours later.
_MODULATION = (2.0, 3.0, 4.0)
# population = population * modulation + increment, starting from 1.
_POPULATION_AFTER_1 = 1.0 * 2.0 + 0.5
_POPULATION_AFTER_2 = _POPULATION_AFTER_1 * 3.0 + 0.5
_TOTAL_AFTER_2 = _POPULATION_AFTER_1 + _POPULATION_AFTER_2


def _population(inputs):
  return {'total': inputs['population']}


@nnx.dataclass
class _Model(functional_api.FunctionalModel):
  """Multiplies a population by a dynamic input and tracks its total."""

  x: cx.Coordinate
  increment: nnx.Param = nnx.data(default_factory=lambda: nnx.Param(_INCREMENT))

  def __post_init__(self):
    self.total = diagnostics.FunctionalCumulativeDiagnostic(
        extract=_population, extract_coords={'total': self.x}
    )

  def initial_state(self, rng):
    del rng  # the model has no random processes.
    return typing.SimulationState(
        prognostics={
            'time': cx.field(_T0),
            'population': cx.field(jnp.zeros(self.x.shape), self.x),
        },
        diagnostics={'total': self.total.initial_state()},
        randomness={},
    )

  def assimilate(self, state, inputs, dynamic_inputs):
    del dynamic_inputs  # unused.
    data = inputs['prognostics']
    prognostics = {'time': data['time'], 'population': data['population']}
    return dataclasses.replace(state, prognostics=prognostics)

  def advance(self, state, dynamic_inputs):
    time = state.prognostics['time']
    modulation = dynamic_io.sliced_dynamic_inputs(
        dynamic_inputs, 'modulation', {'modulation': self.x}, time
    )['modulation']
    population = state.prognostics['population'] * modulation + self.increment
    total = self.total.updated_state(
        state.diagnostics['total'], {'population': population}
    )
    return typing.SimulationState(
        prognostics={'time': time + self.timestep, 'population': population},
        diagnostics={'total': total},
        randomness=state.randomness,
    )

  def observe(self, state, queries, dynamic_inputs):
    del dynamic_inputs  # unused.
    operator = observation_operators.DataObservationOperator(state.prognostics)
    return {
        k: operator.observe(state.prognostics, q) for k, q in queries.items()
    }

  def diagnostic_values(self, state):
    return self.total.values_of_state(state.diagnostics['total'])

  @property
  def timestep(self):
    return np.timedelta64(1, 'h')

  @property
  def inputs_spec(self):
    return {'prognostics': {'population': self.x, 'time': cx.Scalar()}}

  @property
  def dynamic_input_coords(self):
    return {'modulation': {'modulation': self.x}}


def _x() -> cx.Coordinate:
  return cx.SizedAxis('x', 3)


def _inputs(x):
  return {
      'prognostics': {
          'population': cx.field(jnp.ones(x.shape), x),
          'time': cx.field(_T0),
      }
  }


def _dynamic_inputs(x):
  timedelta = coordinates.TimeDelta(np.arange(3) * np.timedelta64(1, 'h'))
  values = jnp.asarray(_MODULATION)[:, np.newaxis] * jnp.ones(x.shape)
  return {
      'modulation': {
          'modulation': cx.field(values, timedelta, x),
          'time': cx.field(_T0 + timedelta.deltas, timedelta),
      }
  }


def _queries(x):
  return {'prognostics': {'population': x}}


def _full(x, value):
  return cx.field(np.full(x.shape, value, np.float32), x)


def _assert_fields_close(actual, expected):
  # float32 arithmetic on values of order 10.
  chex.assert_trees_all_close(actual, expected, rtol=1e-6)


class FunctionalModelTest(absltest.TestCase):

  def test_caller_holds_the_state(self):
    x = _x()
    model = _Model(x)
    dynamic_inputs = _dynamic_inputs(x)

    @jax.jit
    def run(inputs, dynamic_inputs):
      state = model.initial_state(cx.field(jax.random.key(0)))
      state = model.assimilate(state, inputs, dynamic_inputs)
      state = model.advance(state, dynamic_inputs)
      return model.advance(state, dynamic_inputs)

    state = run(_inputs(x), dynamic_inputs)
    with self.subTest('prognostics'):
      observed = model.observe(state, _queries(x), dynamic_inputs)
      _assert_fields_close(
          observed['prognostics']['population'], _full(x, _POPULATION_AFTER_2)
      )
    with self.subTest('diagnostics'):
      _assert_fields_close(
          model.diagnostic_values(state), {'total': _full(x, _TOTAL_AFTER_2)}
      )
    with self.subTest('holds_no_state_variables'):
      self.assertEmpty(nnx.state(model, typing.SimulationVariable))
      self.assertEmpty(nnx.state(model, typing.DynamicInput))

  def test_dynamic_inputs_spec(self):
    x = _x()
    expected = dynamic_io.DynamicInputSlice({'modulation': x}, 'modulation')
    self.assertEqual(_Model(x).dynamic_inputs_spec, expected.inputs_spec)


class StatefulModelTest(absltest.TestCase):

  def test_steps_in_place(self):
    x = _x()
    model = functional_api.StatefulModel(_Model(x))
    model.update_dynamic_inputs(_dynamic_inputs(x))
    model.assimilate(_inputs(x))
    model.advance()
    with self.subTest('after_one_step'):
      _assert_fields_close(
          model.observe(_queries(x))['prognostics']['population'],
          _full(x, _POPULATION_AFTER_1),
      )
    model.advance()
    with self.subTest('after_two_steps'):
      _assert_fields_close(
          model.observe(_queries(x))['prognostics']['population'],
          _full(x, _POPULATION_AFTER_2),
      )
    with self.subTest('diagnostic_values'):
      _assert_fields_close(
          model.diagnostic_values(), {'total': _full(x, _TOTAL_AFTER_2)}
      )
    with self.subTest('reset_diagnostic_state'):
      model.reset_diagnostic_state()
      _assert_fields_close(model.diagnostic_values(), {'total': _full(x, 0.0)})

  def test_state_is_in_variables_of_its_kind(self):
    x = _x()
    model = functional_api.StatefulModel(_Model(x))
    state = model.simulation_state
    # population, and the days and seconds of time.
    self.assertLen(jax.tree.leaves(state.prognostics), 3)
    self.assertLen(jax.tree.leaves(state.diagnostics), 1)
    self.assertEmpty(jax.tree.leaves(state.randomness))
    # modulation, and the days and seconds of its time.
    self.assertLen(jax.tree.leaves(nnx.state(model, typing.DynamicInput)), 3)

  def test_missing_dynamic_inputs_raise(self):
    model = functional_api.StatefulModel(_Model(_x()))
    with self.assertRaisesRegex(ValueError, "'modulation' not found"):
      model.update_dynamic_inputs({})

  def test_vectorizing_randomness_by_spec_raises(self):
    model = functional_api.StatefulModel(_Model(_x()))
    ensemble = cx.SizedAxis('ensemble', 2)
    with self.assertRaisesRegex(ValueError, 'init_randomness_vec_axes'):
      model.to_vectorized(
          {typing.SimulationVariable: ensemble},
          init_randomness_vec_axes=ensemble,
      )

  def test_vectorized_over_batch(self):
    x = _x()
    batch = cx.SizedAxis('batch', 2)
    # The second member of the batch has twice the population and modulation.
    scale = cx.field(jnp.asarray([1.0, 2.0]), batch)
    scaled = lambda f: f * scale if f.dtype == jnp.float32 else f
    replicated = lambda f: f.broadcast_like(
        cx.coords.compose(batch, f.coordinate)
    )
    batched = lambda tree: jax.tree.map(
        lambda f: scaled(replicated(f)), tree, is_leaf=cx.is_field
    )
    model = functional_api.StatefulModel(_Model(x)).to_vectorized({
        typing.SimulationVariable: batch,
        typing.DynamicInput: batch,
    })
    model.update_dynamic_inputs(batched(_dynamic_inputs(x)))
    model.assimilate(batched(_inputs(x)))
    model.advance()
    actual = model.observe(_queries(x))['prognostics']['population']
    # 1 * 2 + 0.5 and 2 * 4 + 0.5.
    expected = cx.field(
        np.asarray([2.5, 8.5], np.float32)[:, np.newaxis] * np.ones(x.shape),
        batch,
        x,
    )
    _assert_fields_close(actual, expected)

  def test_inference_model(self):
    x = _x()
    stateful = functional_api.StatefulModel(_Model(x))
    inference_model = api.InferenceModel.from_model_api(stateful)
    dynamic_inputs = _dynamic_inputs(x)
    state = inference_model.assimilate(_inputs(x), dynamic_inputs)
    state = inference_model.advance(state, dynamic_inputs)
    state = inference_model.advance(state, dynamic_inputs)
    observed = inference_model.observe(state, _queries(x), dynamic_inputs)
    _assert_fields_close(
        observed['prognostics']['population'], _full(x, _POPULATION_AFTER_2)
    )


class ComponentHelpersTest(absltest.TestCase):

  def _readers(self, x):
    read = feature_transforms.FunctionalDynamicInputFeatures
    return [
        transforms.Sequential([read('modulation', {'modulation': x})]),
        transforms.Merge({
            'a': read('modulation', {'modulation': x}),
            'b': read('other', {'value': cx.Scalar()}),
        }),
    ]

  def test_read_dynamic_input_coords_merges_declarations(self):
    x = _x()
    self.assertEqual(
        functional_api.read_dynamic_input_coords(self._readers(x)),
        {'modulation': {'modulation': x}, 'other': {'value': cx.Scalar()}},
    )

  def test_read_dynamic_input_coords_rejects_conflicting_coords(self):
    read = feature_transforms.FunctionalDynamicInputFeatures
    readers = [
        read('modulation', {'modulation': _x()}),
        read('modulation', {'modulation': cx.SizedAxis('x', 4)}),
    ]
    with self.assertRaisesRegex(ValueError, "'modulation' of 'modulation'"):
      functional_api.read_dynamic_input_coords(readers)

  def test_sliced_dynamic_inputs_are_those_at_time(self):
    x = _x()
    reader = feature_transforms.FunctionalDynamicInputFeatures(
        'modulation', {'modulation': x}
    )
    for hours, expected in zip(range(3), _MODULATION):
      with self.subTest(hours=hours):
        time = cx.field(
            _T0 + jdt.Timedelta.from_timedelta64(np.timedelta64(hours, 'h'))
        )
        sliced = functional_api.sliced_dynamic_inputs(
            [reader], _dynamic_inputs(x), time
        )
        self.assertEqual(list(sliced), ['modulation'])
        np.testing.assert_array_equal(
            sliced['modulation']['modulation'].data, np.full(3, expected)
        )

  def test_check_holds_no_state(self):
    x = _x()
    with self.subTest('stateless'):
      functional_api.check_holds_no_state(
          transforms.Sequential(self._readers(x)), 'component'
      )
    with self.subTest('diagnostic'):
      stateful = diagnostics.CumulativeDiagnostic(
          extract=_population, extract_coords={'total': x}
      )
      with self.assertRaisesRegex(ValueError, 'component holds state at'):
        functional_api.check_holds_no_state(stateful, 'component')
    with self.subTest('dynamic_input'):
      stateful = dynamic_io.DynamicInputSlice(
          {'modulation': x}, observation_key='modulation'
      )
      with self.assertRaisesRegex(ValueError, 'component holds state at'):
        functional_api.check_holds_no_state(stateful, 'component')


if __name__ == '__main__':
  absltest.main()
