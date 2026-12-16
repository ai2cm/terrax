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

"""Tests for dynamic input modules."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from terrax.core import coordinates
from terrax.core import dynamic_io


def _dynamic_inputs(axis: cx.Coordinate) -> dict[str, dict[str, cx.Field]]:
  """Returns a dataset whose variables hold 10 at 00:00 and 20 at 12:00."""
  timedelta = coordinates.TimeDelta(np.arange(2, dtype='timedelta64[h]'))
  time = jdt.to_datetime('2000-01-01') + jdt.to_timedelta(12, 'h') * np.arange(
      2
  )
  values = np.array([10.0, 20.0])[:, np.newaxis] * np.ones(axis.shape)
  return {
      'abc': {
          'a': cx.field(values, timedelta, axis),
          'b': cx.field(-values, timedelta, axis),
          'time': cx.field(time, timedelta),
      }
  }


class DynamicInputSliceTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='at_first_time', time='2000-01-01T00', expected=10.0),
      dict(testcase_name='between_times', time='2000-01-01T06', expected=10.0),
      dict(testcase_name='at_second_time', time='2000-01-01T12', expected=20.0),
  )
  def test_sliced_gives_most_recent_values(self, time, expected):
    axis = cx.SizedAxis('x', 3)
    module = dynamic_io.DynamicInputSlice({'a': axis}, observation_key='abc')
    time = cx.field(jdt.to_datetime(time))
    actual = module.sliced(_dynamic_inputs(axis), time)
    chex.assert_trees_all_equal(
        actual, {'a': cx.field(np.full(3, expected), axis)}
    )

  def test_sliced_matches_update_then_call(self):
    axis = cx.SizedAxis('x', 3)
    module = dynamic_io.DynamicInputSlice(
        {'a': axis, 'b': axis}, observation_key='abc'
    )
    dynamic_inputs = _dynamic_inputs(axis)
    time = cx.field(jdt.to_datetime('2000-01-01T13'))
    module_state_before = nnx.state(module)
    actual = module.sliced(dynamic_inputs, time)
    with self.subTest('module_is_unchanged'):
      chex.assert_trees_all_equal(nnx.state(module), module_state_before)
    module.update_dynamic_inputs(dynamic_inputs)
    chex.assert_trees_all_equal(actual, module(time))

  @parameterized.parameters(True, False)
  def test_sliced_without_dataset_raises(self, optional_dynamic_spec):
    axis = cx.SizedAxis('x', 3)
    module = dynamic_io.DynamicInputSlice(
        {'a': axis},
        observation_key='missing',
        optional_dynamic_spec=optional_dynamic_spec,
    )
    time = cx.field(jdt.to_datetime('2000-01-01T00'))
    with self.assertRaisesRegex(ValueError, "'missing' not found"):
      module.sliced(_dynamic_inputs(axis), time)

  def test_sliced_with_wrong_coordinate_raises(self):
    module = dynamic_io.DynamicInputSlice(
        {'a': cx.SizedAxis('x', 4)}, observation_key='abc'
    )
    time = cx.field(jdt.to_datetime('2000-01-01T00'))
    with self.assertRaisesRegex(ValueError, 'Coordinate mismatch'):
      module.sliced(_dynamic_inputs(cx.SizedAxis('x', 3)), time)


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
