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


"""Tests of inputs with a context, and of transforms called with them."""

import functools

from absl.testing import absltest
import chex
import coordax as cx
from flax import nnx
import jax
import numpy as np
from terrax.core import contexts
from terrax.core import diagnostics
from terrax.core import feature_transforms
from terrax.core import learned_transforms
from terrax.core import observation_operators
from terrax.core import pytree_utils
from terrax.core import standard_layers
from terrax.core import towers
from terrax.core import transforms


def _x() -> cx.Coordinate:
  return cx.SizedAxis('x', 3)


def _field(value: float) -> cx.Field:
  return cx.field(np.full(3, value, np.float32), _x())


def _context() -> contexts.Context:
  return contexts.Context(
      dynamic_inputs={'ocean': {'sst': _field(5.0)}},
      randomness={'noise': _field(7.0)},
      diagnostics={'total': _field(11.0)},
  )


def _inputs(**values: float) -> contexts.Inputs:
  return contexts.Inputs({k: _field(v) for k, v in values.items()}, _context())


class _AddsOne(transforms.TransformABC):
  """A transform of a dict of fields, as transforms are written."""

  def __call__(self, inputs):
    return {k: v + 1 for k, v in inputs.items()}


def _noise_reader() -> transforms.Transform:
  return feature_transforms.FunctionalRandomnessFeatures(['noise'])


class InputsTest(absltest.TestCase):

  def test_replace_fields_keeps_context_and_drops_other_fields(self):
    inputs = _inputs(a=1.0, b=2.0)
    replaced = inputs.replace_fields({'c': _field(3.0)})
    self.assertIs(replaced.context, inputs.context)
    chex.assert_trees_all_equal(replaced.fields, {'c': _field(3.0)})
    self.assertEqual(list(inputs.fields), ['a', 'b'])

  def test_maps_as_pytree(self):
    doubled = jax.tree.map(lambda x: 2 * x, _inputs(a=1.0))
    cx.testing.assert_fields_equal(doubled.fields['a'], _field(2.0))
    context = doubled.context
    cx.testing.assert_fields_equal(context.randomness['noise'], _field(14.0))
    cx.testing.assert_fields_equal(
        context.dynamic_inputs['ocean']['sst'], _field(10.0)
    )
    cx.testing.assert_fields_equal(context.diagnostics['total'], _field(22.0))


class CallWithInputsTest(absltest.TestCase):

  def test_transform_of_fields_keeps_context(self):
    inputs = _inputs(a=1.0)
    outputs = _AddsOne().call_with_inputs(inputs)
    self.assertIs(outputs.context, inputs.context)
    chex.assert_trees_all_equal(outputs.fields, {'a': _field(2.0)})

  def test_readers_return_values_of_context(self):
    inputs = _inputs(a=1.0)
    readers = {
        'diagnostics': (
            feature_transforms.FunctionalDiagnosticValueFeatures(['total']),
            {'total': _field(11.0)},
        ),
        'randomness': (_noise_reader(), {'noise': _field(7.0)}),
        'dynamic_inputs': (
            feature_transforms.FunctionalDynamicInputFeatures(
                'ocean', {'sst': _x()}
            ),
            {'sst': _field(5.0)},
        ),
    }
    for name, (reader, expected) in readers.items():
      with self.subTest(name):
        outputs = reader.call_with_inputs(inputs)
        self.assertIs(outputs.context, inputs.context)
        chex.assert_trees_all_equal(outputs.fields, expected)

  def test_readers_raise_on_dict_and_on_missing_value(self):
    readers = {
        'diagnostics': feature_transforms.FunctionalDiagnosticValueFeatures(
            ['missing']
        ),
        'randomness': feature_transforms.FunctionalRandomnessFeatures(
            ['missing']
        ),
        'dynamic_inputs': feature_transforms.FunctionalDynamicInputFeatures(
            'ocean', {'missing': _x()}
        ),
        'dynamic_inputs_dataset': (
            feature_transforms.FunctionalDynamicInputFeatures(
                'land', {'sst': _x()}
            )
        ),
    }
    for name, reader in readers.items():
      with self.subTest(name):
        with self.assertRaisesRegex(TypeError, 'reads the context'):
          reader({'a': _field(1.0)})
        with self.assertRaisesRegex(ValueError, 'not in the context'):
          reader.call_with_inputs(_inputs(a=1.0))

  def test_context_reaches_reader_through_transforms_that_call_transforms(self):
    # No field named `noise` is passed: the reader gets it from the context.
    a, b, noise = _field(1.0), _field(2.0), _field(7.0)
    reader = _noise_reader()
    select_a = transforms.SelectKeys(['a'])
    cases = {
        'sequential': (
            transforms.Sequential([transforms.SelectKeys([]), reader]),
            {'noise': noise},
        ),
        'merge_from_source': (
            transforms.Sequential(
                [select_a, transforms.MergeFromSource(reader)]
            ),
            {'a': a, 'noise': noise},
        ),
        'merge': (
            transforms.Merge({'kept': select_a, 'read': reader}),
            {'a': a, 'noise': noise},
        ),
        'apply_to_keys': (
            transforms.ApplyToKeys(reader, keys=['a'], include_remaining=True),
            {'noise': noise, 'b': b},
        ),
        'switch_on_keys': (
            transforms.SwitchOnKeys(reader, keys='a'),
            {'noise': noise},
        ),
        'entrywise_binary_op': (
            transforms.EntrywiseBinaryOp(
                op='add',
                operand_transform=transforms.Sequential(
                    [reader, transforms.RenameKeys({'noise': 'a'})]
                ),
            ),
            # a + noise = 1 + 7.
            {'a': _field(8.0)},
        ),
    }
    inputs = _inputs(a=1.0, b=2.0)
    for name, (transform, expected) in cases.items():
      with self.subTest(name):
        outputs = transform.call_with_inputs(inputs)
        self.assertIs(outputs.context, inputs.context)
        chex.assert_trees_all_equal(outputs.fields, expected)
        # Called with a dict, the transform has no context to pass on.
        with self.assertRaisesRegex(ValueError, 'not in the context'):
          transform(inputs.fields)

  def test_transform_that_calls_transforms_matches_on_dict(self):
    transform = transforms.Sequential([
        transforms.ApplyToKeys(_AddsOne(), keys=['a'], include_remaining=True),
        transforms.Merge(
            {'x': transforms.SelectKeys(['a']), 'y': transforms.Identity()},
            always_add_prefix=True,
        ),
    ])
    inputs = _inputs(a=1.0, b=2.0)
    expected = {'x_a': _field(2.0), 'y_a': _field(2.0), 'y_b': _field(2.0)}
    chex.assert_trees_all_equal(transform(inputs.fields), expected)
    chex.assert_trees_all_equal(
        transform.call_with_inputs(inputs).fields, expected
    )

  def test_callable_that_is_not_a_transform_is_called_with_fields(self):
    add_one = lambda fields: {k: v + 1 for k, v in fields.items()}
    # A function has the `__call__` of the `typing.Transform` protocol.
    transform = transforms.Sequential([add_one, _noise_reader()])  # pyrefly: ignore[bad-argument-type]
    outputs = transform.call_with_inputs(_inputs(a=1.0))
    chex.assert_trees_all_equal(outputs.fields, {'noise': _field(7.0)})

  def test_context_reaches_transform_of_observation_operator(self):
    operator = observation_operators.TransformObservationOperator(
        _noise_reader()
    )
    wrapped = observation_operators.ObservationOperatorWithRenaming(
        operator, {'sample': 'noise'}
    )
    inputs = _inputs(a=1.0)
    for name, op, key in [
        ('transform', operator, 'noise'),
        ('renaming', wrapped, 'sample'),
    ]:
      with self.subTest(name):
        observed = op.observe_with_inputs(inputs, {key: _x()})
        chex.assert_trees_all_equal(observed, {key: _field(7.0)})
        with self.assertRaisesRegex(ValueError, 'not in the context'):
          op.observe(inputs.fields, {key: _x()})
    with self.subTest('features'):
      features = feature_transforms.ObservationValueFeatures(
          operator, {'noise': _x()}
      )
      outputs = features.call_with_inputs(inputs)
      chex.assert_trees_all_equal(outputs.fields, {'noise': _field(7.0)})

  def test_context_reaches_operator_of_extracting_diagnostic(self):
    extract = diagnostics.ExtractFixedQueryObservations(
        observation_operators.TransformObservationOperator(_noise_reader()),
        {'noise': _x()},
    )
    inputs = _inputs(a=1.0)
    extracted = extract({}, prognostics=inputs.fields, context=inputs.context)
    chex.assert_trees_all_equal(extracted, {'noise': _field(7.0)})
    with self.assertRaisesRegex(ValueError, 'not in the context'):
      extract({}, prognostics=inputs.fields)

  def test_tower_is_built_for_and_reads_context_of_inputs_transform(self):
    c, out = cx.SizedAxis('c', 2), cx.SizedAxis('out', 4)
    field = lambda value: cx.field(np.full((2, 3), value, np.float32), c, _x())
    fields = {'a': field(1.0)}
    context = contexts.Context(randomness={'noise': field(7.0)})
    build = functools.partial(
        learned_transforms.ForwardTowerTransform.build_using_factories,
        input_shapes=pytree_utils.shape_structure(fields),
        target_split_axes={'y': out},
        tower_factory=functools.partial(
            towers.ForwardTower.build_using_factories,
            inputs_in_dims=('d',),
            out_dims=('d',),
            neural_net_factory=functools.partial(
                standard_layers.Mlp.uniform, hidden_size=6, hidden_layers=2
            ),
        ),
        concat_dims=('c',),
        inputs_transform=transforms.Sequential(
            [transforms.MergeFromSource(_noise_reader())]
        ),
        rngs=nnx.Rngs(0),
    )
    with self.assertRaisesRegex(ValueError, 'not in the context'):
      build()
    tower = build(context_shapes=pytree_utils.shape_structure(context))
    outputs = tower.call_with_inputs(contexts.Inputs(fields, context))
    self.assertIs(outputs.context, context)
    self.assertEqual(list(outputs.fields), ['y'])
    self.assertEqual(outputs.fields['y'].dims, ('out', 'x'))
    # The network is of both `a` and the noise: its output follows the noise.
    other = contexts.Context(randomness={'noise': field(-7.0)})
    other_outputs = tower.call_with_inputs(contexts.Inputs(fields, other))
    self.assertFalse(
        np.array_equal(outputs.fields['y'].data, other_outputs.fields['y'].data)
    )

  def test_output_shapes_with_inputs(self):
    shapes = _noise_reader().output_shapes_with_inputs(_inputs(a=1.0))
    self.assertEqual(list(shapes), ['noise'])
    self.assertEqual(shapes['noise'].dims, ('x',))
    self.assertEqual(shapes['noise'].shape, (3,))

  def test_call_with_inputs_runs_under_jit(self):
    transform = transforms.Sequential([
        transforms.SelectKeys(['a']),
        transforms.MergeFromSource(_noise_reader()),
    ])

    @nnx.jit
    def run(transform, inputs):
      return transform.call_with_inputs(inputs).fields

    outputs = run(transform, _inputs(a=1.0))
    chex.assert_trees_all_equal(
        outputs, {'a': _field(1.0), 'noise': _field(7.0)}
    )


if __name__ == '__main__':
  absltest.main()
