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


"""Tests of inputs that carry a context, and of transforms given them."""

from absl.testing import absltest
import chex
import coordax as cx
from flax import nnx
import jax
import numpy as np
from terrax.core import contexts
from terrax.core import feature_transforms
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


class _ReturnsDict(transforms.TransformABC):
  """A transform that loses the context of its inputs."""

  def __call__(self, inputs):
    return {k: v + 1 for k, v in inputs.items()}


class InputsTest(absltest.TestCase):

  def test_reads_as_mapping_of_its_fields(self):
    inputs = _inputs(a=1.0, b=2.0)
    self.assertEqual(list(inputs), ['a', 'b'])
    self.assertLen(inputs, 2)
    self.assertIn('a', inputs)
    self.assertNotIn('noise', inputs)
    cx.testing.assert_fields_equal(inputs['b'], _field(2.0))
    chex.assert_trees_all_equal(
        dict(inputs), {'a': _field(1.0), 'b': _field(2.0)}
    )

  def test_fields_is_a_copy(self):
    inputs = _inputs(a=1.0)
    inputs.fields['b'] = _field(2.0)
    self.assertEqual(list(inputs), ['a'])

  def test_union_keeps_context_on_either_side(self):
    inputs = _inputs(a=1.0, b=2.0)
    extra = {'b': _field(3.0), 'c': _field(4.0)}
    for name, merged, expected_b in [
        ('inputs_first', inputs | extra, 3.0),
        ('dict_first', extra | inputs, 2.0),
    ]:
      with self.subTest(name):
        self.assertIsInstance(merged, contexts.Inputs)
        self.assertIs(merged.context, inputs.context)
        self.assertCountEqual(merged, ['a', 'b', 'c'])
        cx.testing.assert_fields_equal(merged['b'], _field(expected_b))

  def test_like_returns_what_the_transform_was_given(self):
    outputs = {'a': _field(1.0)}
    with self.subTest('dict'):
      self.assertIs(contexts.like({'b': _field(2.0)}, outputs), outputs)
    with self.subTest('inputs'):
      inputs = _inputs(b=2.0)
      result = contexts.like(inputs, outputs)
      self.assertIsInstance(result, contexts.Inputs)
      self.assertIs(result.context, inputs.context)
      self.assertEqual(list(result), ['a'])
    with self.subTest('outputs_with_another_context'):
      other = contexts.Inputs(outputs, contexts.Context())
      self.assertIs(contexts.like(_inputs(b=2.0), other), other)

  def test_context_of_rejects_dict(self):
    with self.assertRaisesRegex(TypeError, 'reads the context'):
      contexts.context_of({'a': _field(1.0)}, object())

  def test_context_maps_as_pytree(self):
    doubled = jax.tree.map(lambda x: 2 * x, _context())
    cx.testing.assert_fields_equal(doubled.randomness['noise'], _field(14.0))
    cx.testing.assert_fields_equal(
        doubled.dynamic_inputs['ocean']['sst'], _field(10.0)
    )


class TransformsGivenInputsTest(absltest.TestCase):

  def test_transform_given_dict_returns_dict(self):
    outputs = transforms.SelectKeys(['a'])({'a': _field(1.0), 'b': _field(2.0)})
    self.assertIsInstance(outputs, dict)
    self.assertEqual(list(outputs), ['a'])

  def test_transform_given_inputs_returns_inputs_with_context(self):
    inputs = _inputs(a=1.0, b=2.0)
    outputs = transforms.SelectKeys(['a'])(inputs)
    self.assertIsInstance(outputs, contexts.Inputs)
    self.assertIs(outputs.context, inputs.context)
    self.assertEqual(list(outputs), ['a'])

  def test_field_transform_given_inputs_returns_inputs_with_context(self):
    # `ExpandDims` transforms each field, through `FieldTransformABC`.
    axis = cx.DummyAxis('feature', 1)
    expand = transforms.ExpandDims(axis=axis, loc=_x())
    with self.subTest('inputs'):
      inputs = _inputs(a=1.0)
      outputs = expand(inputs)
      self.assertIsInstance(outputs, contexts.Inputs)
      self.assertIs(outputs.context, inputs.context)
      self.assertEqual(outputs['a'].dims, ('feature', 'x'))
    with self.subTest('field'):
      self.assertEqual(expand(_field(1.0)).dims, ('feature', 'x'))

  def test_stream_norm_given_inputs_matches_dict_and_keeps_context(self):
    norm = transforms.StreamNorm({'a': cx.Scalar()}, skip_unspecified=True)
    inputs = _inputs(a=1.0, b=2.0)
    outputs = norm(inputs)
    self.assertIsInstance(outputs, contexts.Inputs)
    self.assertIs(outputs.context, inputs.context)
    chex.assert_trees_all_equal(dict(outputs), norm(inputs.fields))

  def test_transform_that_loses_context_raises(self):
    with self.subTest('dict_is_unchecked'):
      outputs = _ReturnsDict()({'a': _field(1.0)})
      cx.testing.assert_fields_equal(outputs['a'], _field(2.0))
    with self.subTest('inputs'):
      with self.assertRaisesRegex(TypeError, '_ReturnsDict was called with'):
        _ReturnsDict()(_inputs(a=1.0))

  def test_readers_return_values_of_context(self):
    inputs = _inputs(a=1.0)
    readers = {
        'diagnostics': (
            feature_transforms.FunctionalDiagnosticValueFeatures(['total']),
            {'total': _field(11.0)},
        ),
        'randomness': (
            feature_transforms.FunctionalRandomnessFeatures(['noise']),
            {'noise': _field(7.0)},
        ),
        'dynamic_inputs': (
            feature_transforms.FunctionalDynamicInputFeatures(
                'ocean', {'sst': _x()}
            ),
            {'sst': _field(5.0)},
        ),
    }
    for name, (reader, expected) in readers.items():
      with self.subTest(name):
        chex.assert_trees_all_equal(dict(reader(inputs)), expected)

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
          reader(_inputs(a=1.0))

  def test_context_reaches_reader_after_transforms_that_drop_fields(self):
    # No field named `noise` is passed; the reader gets it from the context,
    # through a selection of keys, a wrapper applied to some keys and a merge.
    reader = feature_transforms.FunctionalRandomnessFeatures(['noise'])
    transform = transforms.Sequential([
        transforms.SelectKeys(['a']),
        transforms.ApplyToKeys(
            transforms.Sequential([transforms.SelectKeys([]), reader]),
            keys=['a'],
            include_remaining=False,
        ),
    ])
    merged = transforms.Merge(
        {'kept': transforms.SelectKeys(['b']), 'read': transform}
    )
    inputs = _inputs(a=1.0, b=2.0)
    with self.subTest('sequential'):
      chex.assert_trees_all_equal(
          dict(transform(inputs)), {'noise': _field(7.0)}
      )
    with self.subTest('merge'):
      outputs = merged(inputs)
      self.assertIs(outputs.context, inputs.context)
      chex.assert_trees_all_equal(
          dict(outputs), {'b': _field(2.0), 'noise': _field(7.0)}
      )
    with self.subTest('merge_from_source'):
      outputs = transforms.Sequential(
          [transforms.SelectKeys(['a']), transforms.MergeFromSource(reader)]
      )(inputs)
      chex.assert_trees_all_equal(
          dict(outputs), {'a': _field(1.0), 'noise': _field(7.0)}
      )

  def test_output_shapes_of_inputs(self):
    reader = feature_transforms.FunctionalRandomnessFeatures(['noise'])
    shapes = reader.output_shapes(_inputs(a=1.0))
    self.assertIsInstance(shapes, dict)
    self.assertEqual(list(shapes), ['noise'])
    self.assertEqual(shapes['noise'].dims, ('x',))
    self.assertEqual(shapes['noise'].shape, (3,))

  def test_transform_given_inputs_runs_under_jit(self):
    transform = transforms.Sequential([
        transforms.SelectKeys(['a']),
        transforms.MergeFromSource(
            feature_transforms.FunctionalRandomnessFeatures(['noise'])
        ),
    ])

    @nnx.jit
    def run(transform, fields, context):
      return transform(contexts.Inputs(fields, context)).fields

    outputs = run(transform, {'a': _field(1.0)}, _context())
    chex.assert_trees_all_equal(
        outputs, {'a': _field(1.0), 'noise': _field(7.0)}
    )


if __name__ == '__main__':
  absltest.main()
