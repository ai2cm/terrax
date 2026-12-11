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

import os
import shutil
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import optax
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.metrics import scaling
from terrax.toy_model_examples import lorenz96
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import train_utils
from terrax.training import trainer


class DampingParameterization(nnx.Module):

  def __init__(self, rate: float = 0.5):
    self.rate = nnx.Param(jnp.array(rate))

  def __call__(self, prognostics: dict[str, cx.Field], dt: float) -> cx.Field:
    return -self.rate.get_value() * prognostics['x'] * dt


class TestLorenz96(lorenz96.Lorenz96):

  pass


@nnx.dataclass
class MultiSliceLorenz96(lorenz96.Lorenz96):
  """Lorenz96 variant that requires two initial time slices `[-4*dt, 0]`."""

  history_weight: nnx.Param = nnx.data(
      default_factory=lambda: nnx.Param(jnp.array(0.0))
  )
  x_prev: typing.Prognostic = nnx.data(init=False)

  def __post_init__(self):
    super().__post_init__()
    self.x_prev = typing.Prognostic(
        cx.field(jnp.zeros(self.k_axis.shape), self.k_axis)
    )

  @property
  def history_deltas(self) -> np.ndarray:
    dt_slow = self.timestep * 4
    return np.arange(-1, 1) * dt_slow

  @property
  def inputs_spec(self):
    cs = {'x': self.x.get_value().coordinate, 'time': cx.Scalar()}
    return {
        'slow': {
            k: data_specs.CoordSpec.with_given_timedelta(v, self.history_deltas)
            for k, v in cs.items()
        }
    }

  def assimilate(self, inputs: dict[str, dict[str, cx.Field]]) -> None:
    expected_td = coordinates.TimeDelta(self.history_deltas)
    actual_td = inputs['slow']['x'].axes['timedelta']
    if actual_td != expected_td:
      raise ValueError(f'Expected {expected_td=}, got {actual_td=}')
    self.x_prev.set_value(inputs['slow']['x'].isel(timedelta=0))
    self.x.set_value(inputs['slow']['x'].isel(timedelta=-1))
    self.time.set_value(inputs['slow']['time'].isel(timedelta=-1))

  def advance(self) -> None:
    x_curr = self.x.get_value()
    x_prev = self.x_prev.get_value()
    super().advance()
    self.x.set_value(
        self.x.get_value() + self.history_weight.get_value() * (x_curr - x_prev)
    )
    self.x_prev.set_value(x_curr)


class TestLorenz96WithTwoScales(lorenz96.Lorenz96WithTwoScales):

  def __post_init__(self):
    super().__post_init__()
    # Add a dummy param to ensure params is not empty
    self.dummy_param = nnx.Param(jnp.array(0.0))


class InMemorySaver(trainer.OnlineMetricsSaver):
  """Online metrics saver that stores metrics in memory for testing."""

  def __init__(self):
    self.metrics = []

  def save(self, step, metrics):
    self.metrics.append((step, metrics))


def _construct_spec(supported_spec, timedelta):
  """Construct concrete data specs from inputs spec."""

  # Assumes all supported_spec are CoordSpec with "any" timedelta.
  def _set_timedelta(c):
    assert isinstance(c, data_specs.CoordSpec)
    c = c.coord
    return cx.coords.compose(*[
        timedelta if isinstance(ax, coordinates.TimeDelta) else ax
        for ax in c.axes
    ])

  return jax.tree.map(
      _set_timedelta,
      supported_spec,
      is_leaf=lambda x: isinstance(x, data_specs.CoordSpec),
  )


def _make_coupled_model() -> TestLorenz96:
  """Returns a Lorenz96 model with a `damping` parameterization component."""
  damping = DampingParameterization(rate=0.5)
  model = TestLorenz96(
      k_axis=cx.LabeledAxis('k', np.arange(8)),
      dt=0.01,
      forcing=nnx.Param(jnp.array(8.0)),
      parameterizations=(damping,),
  )
  model.damping = damping
  return model


def _make_trainer(
    model: api.Model,
    data_loader: data_loading.DataLoader,
    experiment_dir: str,
    *,
    train_stages: list[tuple[int, dict]],
    eval_inputs_spec: dict,
    queries_spec: dict,
    loss: trainer.EvaluatorLike,
    eval_metrics: trainer.EvaluatorLike,
    time_sample_offset: np.timedelta64,
    learning_rate: float = 1e-3,
    online_metrics_saver: trainer.OnlineMetricsSaver | None = None,
    **trainer_kwargs,
) -> trainer.RolloutTrainer:
  """Returns a trainer that evaluates one batch every 2 training steps.

  Args:
    model: Model to train. It must not have dynamic inputs.
    data_loader: Loader of the training and evaluation data.
    experiment_dir: Directory to which checkpoints are written.
    train_stages: `(duration, inputs_spec)` of each train stage.
    eval_inputs_spec: Inputs spec of the evaluation.
    queries_spec: Queries spec of all train stages and of the evaluation.
    loss: Loss of all train stages and of the evaluation.
    eval_metrics: Metrics evaluator of the evaluation.
    time_sample_offset: Time between the origins of consecutive samples.
    learning_rate: Learning rate of the Adam optimizer.
    online_metrics_saver: Defaults to a new `InMemorySaver`.
    **trainer_kwargs: Other arguments of `RolloutTrainer`.
  """
  stage_kwargs = dict(
      dynamic_inputs_spec={},
      queries_spec=queries_spec,
      time_sample_offset=time_sample_offset,
      batch_size_per_device=1,
      train_time_slice=None,
      eval_time_slice=None,
  )
  train_schedule = trainer.TrainSchedule(
      stages=[
          trainer.TrainStage(
              duration=duration,
              inputs_spec=inputs_spec,
              loss=loss,
              shuffle_buffer_size=0,
              **stage_kwargs,
          )
          for duration, inputs_spec in train_stages
      ]
  )
  eval_schema = trainer.EvalSchema(
      cadence=2,
      inputs_spec=eval_inputs_spec,
      metrics_evaluator=eval_metrics,
      loss_evaluator=loss,
      num_batches=1,
      name='eval',
      **stage_kwargs,
  )
  trainer_kwargs.setdefault('calibration_modules', None)
  trainer_kwargs.setdefault('initial_checkpoint', None)
  return trainer.RolloutTrainer(
      experiment_dir=experiment_dir,
      model=model,
      data_loader=data_loader,
      process_observations=transforms.Identity(),
      train_schedule=train_schedule,
      eval_schedule=trainer.EvalSchedule(stages=[eval_schema]),
      optimization_config=trainer.OptimizationConfig(
          optax.adam(learning_rate), ema_num_steps=10
      ),
      checkpoint_config=trainer.CheckpointConfig(
          save_interval_steps=2,
          keep_every_n_steps=10,
          model_config_str='{}',
      ),
      auto_restart_config=trainer.AutoRestartConfig(),
      remat_config=trainer.RematConfig(),
      ensemble_axis=cx.SizedAxis('ensemble', 2),
      online_metrics_saver=online_metrics_saver or InMemorySaver(),
      **trainer_kwargs,
  )


class TrainerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.mkdtemp()

  def tearDown(self):
    shutil.rmtree(self.test_dir)
    super().tearDown()

  def create_model_and_data(
      self, multiscale: bool = False, add_fixed_point_obs_operator: bool = False
  ):
    k = cx.LabeledAxis('k', np.arange(8))
    t0 = jdt.Datetime.from_isoformat('2000-01-01')
    dummy_dt = coordinates.TimeDelta(np.timedelta64(0, 's') * np.arange(1))
    x_init = jnp.zeros(k.sizes['k'])
    if multiscale:
      j = cx.LabeledAxis('j', np.arange(4))
      kj = cx.coords.compose(k, j)
      model = TestLorenz96WithTwoScales(k, j)
      y_init = jnp.zeros((k.sizes['k'], j.sizes['j']))
      inputs = {
          'slow': {
              'x': cx.field(x_init[None, ...], dummy_dt, k),
              'time': cx.field(t0[None, ...], dummy_dt),
          },
          'fast': {'y': cx.field(y_init[None, ...], dummy_dt, kj)},
      }
    else:
      kj = None  # make pytype happy.
      model = TestLorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
      x_init = jnp.zeros(k.sizes['k'])
      inputs = {
          'slow': {
              'x': cx.field(x_init[None, ...], dummy_dt, k),
              'time': cx.field(t0[None, ...], dummy_dt),
          }
      }

    if add_fixed_point_obs_operator:
      sel_point = transforms.Sel({'k': 4})
      point_obs = observation_operators.TransformObservationOperator(sel_point)
      model.operators['fixed_point'] = point_obs

    inference_model = api.InferenceModel.from_model_api(model)
    state = inference_model.assimilate(inputs)

    trajectories = {}
    dt_slow = model.timestep * 4
    n_steps = 400
    _, trajectory = api.unroll_from_advance(
        inference_model,
        initial_state=state,
        timedelta=dt_slow,
        steps=n_steps,
        queries={'slow': {'x': k, 'time': cx.Scalar()}},
        prepend_init=True,
        trim_last=True,
    )
    trajectories.update(trajectory)
    if add_fixed_point_obs_operator:
      dt_fixed_point = dt_slow * 2
      _, trajectory_fixed_point = api.unroll_from_advance(
          inference_model,
          initial_state=state,
          timedelta=dt_fixed_point,
          steps=n_steps // 2,
          queries={'fixed_point': {'x': cx.Scalar(), 'time': cx.Scalar()}},
          prepend_init=True,
          trim_last=True,
      )
      trajectories.update(trajectory_fixed_point)
    if multiscale:
      assert isinstance(kj, cx.Coordinate)
      dt_fast = model.timestep
      _, trajectory_fast = api.unroll_from_advance(
          inference_model,
          initial_state=state,
          timedelta=dt_fast,
          steps=n_steps * 4,
          queries={'fast': {'y': kj, 'time': cx.Scalar()}},
          prepend_init=True,
          trim_last=True,
      )
      trajectories.update(trajectory_fast)

    # Data loaders expect datasets indexed by `time` rather than `timedelta`.
    all_data = xarray_utils.ensure_time_axis(
        xarray_utils.to_xarray(trajectories),
        reference_time=pd.Timestamp('2000-01-01'),
    )
    return model, all_data

  def _create_data_loader(self, all_data):
    spmd_mesh = trainer.create_spmd_mesh(1, 1, 1, 1)
    training_mesh = trainer.create_training_mesh(spmd_mesh, {'horizontal': {}})
    return data_loading.DataLoader(
        all_data=all_data,
        parallelism_mesh=training_mesh,
        loading_partition_schema='horizontal',
    )

  def _create_evaluators(self, dims_to_reduce, scale_by=()):
    aggregator = aggregation.Aggregator(
        dims_to_reduce=dims_to_reduce,
        weight_by=[],
        scale_by=scale_by,
    )
    mse = deterministic_metrics.MSE()
    eval_metrics = evaluators.Evaluator(
        metrics={'mse': mse}, aggregators={'mse': aggregator}
    )
    crps = probabilistic_losses.CRPS()
    loss = evaluators.Evaluator(
        metrics={'crps': crps}, aggregators={'crps': aggregator}
    )
    return eval_metrics, loss

  def _create_queries_specs(
      self, model, add_fixed_point_obs_operator: bool = False
  ):
    remove_timedelta = lambda c: cx.coords.compose(
        *[ax for ax in c.axes if not isinstance(ax, coordinates.TimeDelta)]
    )
    queries_specs = {}
    for data_key, k_spec in model.inputs_spec.items():
      queries_specs[data_key] = {
          k: remove_timedelta(v.coord) for k, v in k_spec.items() if k != 'time'
      }
    if add_fixed_point_obs_operator:
      queries_specs['fixed_point'] = {'x': cx.Scalar()}
    return queries_specs

  def assertNoErrorBeforeTraining(
      self, metrics_saver, all_data, mse_variables: dict[str, tuple[str, str]]
  ):
    """Asserts that the MSEs of the evaluation at step 0 are zero.

    The models that this is used with reproduce the data exactly before they
    are trained, so their predictions equal the targets of the same lead time.

    Args:
      metrics_saver: Saver that the trainer wrote its online metrics to.
      all_data: Datasets that the trainer loaded, keyed by dataset key.
      mse_variables: Dataset key and variable name of each MSE metric, keyed by
        the key of the metric.
    """
    step, online_metrics = metrics_saver.metrics[0]
    self.assertEqual(step, 0)
    for split in ('train', 'eval', 'eval_ema'):
      values = getattr(online_metrics, split)
      self.assertContainsSubset(mse_variables, values)
      for key, (dataset_key, variable) in mse_variables.items():
        # Predictions and targets come from the same float32 operations. If
        # these are compiled differently, each of the at most 40 model steps
        # can add a relative rounding error of about 1e-7. That stays below
        # 1e-4 of the largest value of the variable.
        max_abs = float(np.abs(all_data[dataset_key][variable]).max())
        self.assertLess(
            values[key], (1e-4 * max_abs) ** 2, msg=f'{split}: {key}'
        )

  def test_trainer_multiple_train_stages(self):
    model, all_data = self.create_model_and_data(multiscale=False)
    masked_t0_scaler = scaling.CoordinateMaskScaler(
        mask_coord=coordinates.TimeDelta([np.timedelta64(0, 's')]),
        masked_value=0.5,
        unmasked_value=1.0,
    )
    leadtime_scaler = scaling.LeadTimeScaler(base_squared_error_in_hours=24.0)
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k'),
        scale_by=[masked_t0_scaler, leadtime_scaler],
    )
    dt_slow = model.timestep * 4

    def inputs_spec(steps: int):
      timedelta = coordinates.TimeDelta(np.arange(steps) * dt_slow)
      return _construct_spec(model.inputs_spec, timedelta)

    metrics_saver = InMemorySaver()
    rollout_trainer = _make_trainer(
        model,
        self._create_data_loader(all_data),
        self.test_dir,
        train_stages=[(3, inputs_spec(2)), (4, inputs_spec(5))],
        eval_inputs_spec=inputs_spec(10),
        queries_spec=self._create_queries_specs(model),
        loss=evaluators.FlattenedEvaluator(loss),
        eval_metrics=evaluators.FlattenedEvaluator(eval_metrics),
        time_sample_offset=dt_slow,
        online_metrics_saver=metrics_saver,
        include_initial_loss=True,
    )
    rollout_trainer.run_training()

    self.assertNoErrorBeforeTraining(
        metrics_saver, all_data, {'eval.mse/slow.x': ('slow', 'x')}
    )
    # The stages train for 3 and 4 steps. Metrics are saved after the last
    # step, and checkpoints at the end of each stage. Step 3 is not a multiple
    # of `save_interval_steps`, so only the end of the first stage saves it.
    last_step, _ = metrics_saver.metrics[-1]
    self.assertEqual(last_step, 7)
    checkpoint_manager = rollout_trainer.checkpoint_manager
    self.assertContainsSubset([3, 7], checkpoint_manager.all_steps())
    self.assertEqual(checkpoint_manager.latest_step(), 7)

  @parameterized.named_parameters(
      dict(testcase_name='default', include_initial_loss=False),
      dict(testcase_name='with_initial_loss', include_initial_loss=True),
  )
  def test_trainer_nested_cadences(self, include_initial_loss: bool):
    model, all_data = self.create_model_and_data(
        multiscale=True, add_fixed_point_obs_operator=True
    )
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k', 'j')
    )
    fixed_point_eval_metrics, fixed_point_loss = self._create_evaluators(
        ('ensemble', 'batch')
    )
    eval_metrics = evaluators.NestedEvaluators(
        evaluators={
            'slow': eval_metrics,
            'fast': eval_metrics,
            'fixed_point': fixed_point_eval_metrics,
        }
    )
    loss = evaluators.NestedEvaluators(
        evaluators={'slow': loss, 'fast': loss, 'fixed_point': fixed_point_loss}
    )
    dt = model.timestep

    def inputs_spec(fixed_point_steps: int):
      # 'fast' data is available every model step, 'slow' data every 4 steps
      # and 'fixed_point' data every 8 steps.
      def timedelta(stride: int):
        steps = fixed_point_steps * 8 // stride
        return coordinates.TimeDelta(np.arange(steps + 1) * stride * dt)

      model_spec = model.inputs_spec
      return {
          'slow': _construct_spec(model_spec['slow'], timedelta(4)),
          'fast': _construct_spec(model_spec['fast'], timedelta(1)),
          'fixed_point': {'x': timedelta(8)},
      }

    metrics_saver = InMemorySaver()
    rollout_trainer = _make_trainer(
        model,
        self._create_data_loader(all_data),
        self.test_dir,
        train_stages=[(3, inputs_spec(1))],
        eval_inputs_spec=inputs_spec(2),
        queries_spec=self._create_queries_specs(
            model, add_fixed_point_obs_operator=True
        ),
        loss=loss,
        eval_metrics=eval_metrics,
        time_sample_offset=8 * dt,
        online_metrics_saver=metrics_saver,
        include_initial_loss=include_initial_loss,
    )
    rollout_trainer.run_training()

    self.assertNoErrorBeforeTraining(
        metrics_saver,
        all_data,
        {
            'eval.slow.mse/x': ('slow', 'x'),
            'eval.fast.mse/y': ('fast', 'y'),
            'eval.fixed_point.mse/x': ('fixed_point', 'x'),
        },
    )
    self.assertEqual(rollout_trainer.checkpoint_manager.latest_step(), 3)

  def _create_single_stage_trainer(self, model, all_data, queries_spec, name):
    """Returns a trainer with a single short train stage and no evaluation."""
    _, loss = self._create_evaluators(dims_to_reduce=('ensemble', 'batch', 'k'))
    dt_slow = model.timestep * 4
    timedelta = coordinates.TimeDelta(np.arange(2) * dt_slow)
    stage_kwargs = dict(
        inputs_spec=_construct_spec(model.inputs_spec, timedelta),
        dynamic_inputs_spec=_construct_spec(
            model.dynamic_inputs_spec, timedelta
        ),
        queries_spec=queries_spec,
        time_sample_offset=dt_slow,
        batch_size_per_device=1,
        train_time_slice=None,
        eval_time_slice=None,
    )
    train_stage = trainer.TrainStage(
        duration=1, loss=evaluators.FlattenedEvaluator(loss), **stage_kwargs
    )
    eval_schema = trainer.EvalSchema(
        cadence=1,
        metrics_evaluator=None,
        num_batches=0,
        name='eval',
        **stage_kwargs,
    )
    return trainer.RolloutTrainer(
        experiment_dir=os.path.join(self.test_dir, name),
        model=model,
        data_loader=self._create_data_loader(all_data),
        process_observations=transforms.Identity(),
        calibration_modules=None,
        train_schedule=trainer.TrainSchedule(stages=[train_stage]),
        eval_schedule=trainer.EvalSchedule(stages=[eval_schema]),
        optimization_config=trainer.OptimizationConfig(
            optax.adam(1e-3), ema_num_steps=10
        ),
        initial_checkpoint=None,
        checkpoint_config=trainer.CheckpointConfig(
            save_interval_steps=2,
            keep_every_n_steps=10,
            model_config_str='{}',
            metadata={},
        ),
        auto_restart_config=trainer.AutoRestartConfig(),
        remat_config=trainer.RematConfig(),
        ensemble_axis=cx.SizedAxis('ensemble', 2),
        online_metrics_saver=InMemorySaver(),
    )

  def test_auxiliary_field_in_query_does_not_change_loss(self):
    model, all_data = self.create_model_and_data(multiscale=False)
    base_queries = self._create_queries_specs(model)
    k = cx.LabeledAxis('k', np.arange(8))
    field_in_query = data_specs.FieldInQuerySpec(cx.Scalar())
    optional_time = data_specs.OptionalSpec(field_in_query)
    optional_x_prior = data_specs.OptionalSpec(data_specs.FieldInQuerySpec(k))
    extra_entries = {
        'field_in_query': {'time': field_in_query},
        'auxiliary_field_in_query': {'time': typing.Auxiliary(field_in_query)},
        # 'time' is loaded, so it is taken from data.
        'optional_present': {'time': optional_time},
        # 'x_prior' is not loaded, so it is requested from the model, which
        # ignores it, since it is Auxiliary after rewrapping.
        'optional_missing': {'x_prior': optional_x_prior},
        'auxiliary_coordinate': {'x_request': typing.Auxiliary(k)},
    }
    queries_specs = {'base': base_queries} | {
        name: {'slow': base_queries['slow'] | entries}
        for name, entries in extra_entries.items()
    }
    losses = {}
    for name, queries_spec in queries_specs.items():
      rollout_trainer = self._create_single_stage_trainer(
          model, all_data, queries_spec, name
      )
      _, _, experiment_state = rollout_trainer.initialize_experiment()
      train_iter, train_step_fn, _ = (
          rollout_trainer.build_train_and_eval_iterators(0)
      )
      inputs, dynamic_data = next(train_iter)
      _, loss = train_step_fn(experiment_state, 0, inputs, dynamic_data)
      losses[name] = float(loss)

    for name in extra_entries:
      with self.subTest(name):
        np.testing.assert_allclose(losses[name], losses['base'], rtol=1e-6)

  def test_train_step_loss_matches_compute_rollout_aggregations(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    # The data is generated with forcing=10, so that the loss is not zero.
    model = TestLorenz96(
        k_axis=cx.LabeledAxis('k', np.arange(8)),
        dt=0.01,
        forcing=nnx.Param(jnp.array(8.0)),
    )
    rollout_trainer = self._create_single_stage_trainer(
        model, all_data, self._create_queries_specs(model), 'trainer'
    )
    _, _, experiment_state = rollout_trainer.initialize_experiment()
    train_iter, train_step_fn, _ = (
        rollout_trainer.build_train_and_eval_iterators(0)
    )
    inputs, dynamic_data = next(train_iter)
    _, trainer_loss = train_step_fn(experiment_state, 0, inputs, dynamic_data)

    [stage] = rollout_trainer.train_schedule.stages
    batch_axis = rollout_trainer.data_loader.make_batch_axis(
        stage.batch_size_per_device
    )
    ensemble_axis = rollout_trainer.ensemble_axis
    scan_specs = trainer.make_rollout_scan_specs(
        stage.inputs_spec, stage.queries_spec, model.timestep
    )
    # The model has no random processes, so the values of the keys are unused.
    rng = cx.field(
        jax.random.split(
            jax.random.key(0), (batch_axis.size, ensemble_axis.size)
        ),
        batch_axis,
        ensemble_axis,
    )
    (agg_states,) = trainer.compute_rollout_aggregations(
        model,
        transforms.Identity(),
        inputs,
        dynamic_data,
        rng,
        [stage.loss],
        scan_specs,
        batch_axis=batch_axis,
        ensemble_axis=ensemble_axis,
    )
    loss = stage.loss.evaluate_total({}, {}, agg_states).data

    self.assertGreater(float(loss), 0.0)
    # Both values come from the same float32 operations, which may be fused
    # differently in the compiled train step.
    np.testing.assert_allclose(trainer_loss, loss, rtol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='wrap', wrap=True),
      dict(testcase_name='no_wrap', wrap=False),
  )
  def test_standardize_queries_spec(self, wrap: bool):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 3) * np.timedelta64(1, 'h'))
    field_in_query = data_specs.FieldInQuerySpec(cx.Scalar())
    auxiliary_field_in_query = typing.Auxiliary(data_specs.FieldInQuerySpec(k))
    optional_field_in_query = data_specs.OptionalSpec(
        data_specs.FieldInQuerySpec(k)
    )
    queries_spec = {
        'slow': {
            'x': k,
            'time': field_in_query,
            'location': auxiliary_field_in_query,
            'x_present': optional_field_in_query,
            'x_missing': typing.Auxiliary(optional_field_in_query),
            'x_request': typing.Auxiliary(k),
        }
    }
    k_td = cx.coords.compose(td, k)
    inputs_spec = {
        'slow': {'x': k_td, 'time': td, 'location': k_td, 'x_present': k_td}
    }
    actual = trainer._standardize_queries_spec(
        queries_spec, inputs_spec, wrap_field_in_query_as_auxiliary=wrap
    )
    maybe_auxiliary = typing.Auxiliary if wrap else lambda x: x
    expected = {
        'slow': {
            'x': k,
            'time': maybe_auxiliary(field_in_query),
            'location': auxiliary_field_in_query,
            'x_present': maybe_auxiliary(data_specs.FieldInQuerySpec(k)),
            'x_missing': typing.Auxiliary(k),
            'x_request': typing.Auxiliary(k),
        }
    }
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='field',
          entry=cx.field(np.zeros(8), cx.LabeledAxis('k', np.arange(8))),
          message='Concrete Field',
      ),
      dict(
          testcase_name='missing_target',
          entry=cx.LabeledAxis('k', np.arange(8)),
          message='not in inputs_spec',
      ),
      dict(
          testcase_name='missing_field_in_query',
          entry=typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar())),
          message='not in inputs_spec',
      ),
      dict(
          testcase_name='missing_optional_output',
          entry=data_specs.OptionalSpec(
              data_specs.FieldInQuerySpec(cx.Scalar())
          ),
          message='scored without data',
          wrap=False,
      ),
  )
  def test_standardize_queries_spec_raises(self, entry, message, wrap=True):
    with self.assertRaisesRegex(ValueError, message):
      trainer._standardize_queries_spec(
          {'slow': {'v': entry}},
          {'slow': {}},
          wrap_field_in_query_as_auxiliary=wrap,
      )

  def test_construct_full_queries_spec(self):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 3) * np.timedelta64(1, 'h'))
    inputs_spec = {'slow': {'x': cx.coords.compose(td, k), 'time': td}}
    auxiliary_time = typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar()))
    queries_spec = {'slow': {'x': k, 'time': auxiliary_time}}
    actual = trainer._construct_full_queries_spec(inputs_spec, queries_spec)
    expected = {
        'slow': {
            'x': cx.coords.compose(td, k),
            'time': typing.Auxiliary(data_specs.FieldInQuerySpec(td)),
        }
    }
    self.assertEqual(actual, expected)

    with self.subTest('inconsistent_auxiliary_entry_raises'):
      j = cx.LabeledAxis('j', np.arange(4))
      bad_spec = {
          'slow': {'x': typing.Auxiliary(data_specs.FieldInQuerySpec(j))}
      }
      with self.assertRaisesRegex(ValueError, 'inconsistent coordinates'):
        trainer._construct_full_queries_spec(inputs_spec, bad_spec)

    with self.subTest('auxiliary_coordinate_uses_timedelta_of_dataset'):
      j = cx.LabeledAxis('j', np.arange(4))
      request = typing.Auxiliary(data_specs.CoordSpec(j))
      request_spec = {'slow': {'x': k, 'request': request}}
      actual = trainer._construct_full_queries_spec(inputs_spec, request_spec)
      self.assertEqual(
          actual['slow']['request'],
          typing.Auxiliary(cx.coords.compose(td, j)),
      )

    with self.subTest('auxiliary_coordinate_without_data_raises'):
      request_only = {'fast': {'request': typing.Auxiliary(k)}}
      with self.assertRaisesRegex(ValueError, 'dataset has none') as cm:
        trainer._construct_full_queries_spec(inputs_spec, request_only)
      self.assertIn('fast/request', ' '.join(cm.exception.__notes__))

  def test_validate_initial_loss_inputs(self):
    k = cx.LabeledAxis('k', np.arange(8))
    hour = np.timedelta64(1, 'h')
    full_td = coordinates.TimeDelta(np.arange(-1, 3) * hour)
    target_only_td = coordinates.TimeDelta(np.arange(1, 3) * hour)
    init_only_td = coordinates.TimeDelta(np.arange(-1, 1) * hour)
    auxiliary_time = typing.Auxiliary(data_specs.FieldInQuerySpec(cx.Scalar()))
    queries_spec = {'slow': {'x': k, 'time': auxiliary_time}}

    with self.subTest('passes_with_t0_entries'):
      inputs_spec = {
          'slow': {
              'x': cx.coords.compose(full_td, k),
              'time': full_td,
              # Variables that are not queried do not need a t=0 entry.
              'history': cx.coords.compose(init_only_td, k),
          }
      }
      trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

    with self.subTest('raises_for_target_only_query_variable'):
      inputs_spec = {
          'slow': {'x': cx.coords.compose(target_only_td, k), 'time': full_td}
      }
      with self.assertRaisesRegex(ValueError, r"timedelta=0 .*\['slow/x'\]"):
        trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

    with self.subTest('raises_for_target_only_field_in_query'):
      inputs_spec = {
          'slow': {'x': cx.coords.compose(full_td, k), 'time': target_only_td}
      }
      with self.assertRaisesRegex(
          ValueError, r"timedelta=0 .*\['slow/time'\]"
      ):
        trainer._validate_initial_loss_inputs(inputs_spec, queries_spec)

  def test_create_initial_evaluators(self):
    k = cx.LabeledAxis('k', np.arange(8))
    td = coordinates.TimeDelta(np.arange(1, 5) * np.timedelta64(1, 'h'))
    k_td = cx.coords.compose(td, k)
    target_spec = ({'data': {'x': k_td}},)

    masked_t0_scaler = scaling.CoordinateMaskScaler(
        mask_coord=coordinates.TimeDelta([np.timedelta64(0, 's')]),
        masked_value=0.0,
        unmasked_value=1.0,
    )
    leadtime_scaler = scaling.LeadTimeScaler(base_squared_error_in_hours=24.0)
    aggregator = aggregation.Aggregator(
        dims_to_reduce=('k',),
        scale_by=[masked_t0_scaler, leadtime_scaler],
    )
    mse = deterministic_metrics.MSE()
    evaluator = evaluators.Evaluator(
        metrics={'mse': mse}, aggregators={'mse': aggregator}
    )

    nested_evaluators = trainer.create_nested_evaluators(
        evaluator, target_spec, np.timedelta64(1, 'h')
    )
    (initial_evaluator,) = trainer.create_initial_evaluators_from_nested(
        nested_evaluators
    )
    agg = initial_evaluator.aggregators['mse']
    cx.testing.assert_fields_equal(
        agg.context['timedelta'], cx.field(np.timedelta64(0, 's'))
    )
    cx.testing.assert_fields_equal(
        agg.context['times'], td.fields['timedelta']
    )

    pred = {'x': cx.field(jnp.ones(8), k)}
    target = {'x': cx.field(jnp.zeros(8), k)}
    # masked_t0_scaler sets scale to 0 at t=0, so agg_state should have 0.
    result = initial_evaluator.evaluate(pred, target)
    mse_val = result['mse'].metric_values(mse)
    cx.testing.assert_fields_allclose(mse_val['x'], cx.field(0.0))

  def _create_coupled_model_trainer(
      self,
      model: TestLorenz96,
      data_loader: data_loading.DataLoader,
      experiment_dir: str,
      *,
      freeze_damping: bool = False,
      duration: int = 2,
      trainable_parameters_filter: nnx.filterlib.Filter | None = None,
      loss: trainer.EvaluatorLike | None = None,
      **trainer_kwargs,
  ) -> trainer.RolloutTrainer:
    """Returns a trainer for a model created by `_make_coupled_model`."""
    eval_metrics, crps_loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k')
    )
    if loss is None:
      loss = evaluators.FlattenedEvaluator(crps_loss)
    dt_slow = model.timestep * 4
    timedelta = coordinates.TimeDelta(np.arange(2) * dt_slow)
    inputs_spec = _construct_spec(model.inputs_spec, timedelta)
    calibrators = None
    if freeze_damping:
      calibrators = [
          model_calibrators.SetVariableTags(
              component_key='damping', tag='non_trainable'
          )
      ]
    if trainable_parameters_filter is None:
      # Pass a negated tag filter without wrapping in nnx.All(nnx.Param, ...)
      # to verify RolloutTrainer still restricts trainable parameters to
      # nnx.Param. Without tagged variables, all params are trainable.
      trainable_parameters_filter = nnx.Not(nnx.WithTag('non_trainable'))
    return _make_trainer(
        model,
        data_loader,
        experiment_dir,
        train_stages=[(duration, inputs_spec)],
        eval_inputs_spec=inputs_spec,
        queries_spec=self._create_queries_specs(model),
        loss=loss,
        eval_metrics=evaluators.FlattenedEvaluator(eval_metrics),
        time_sample_offset=dt_slow,
        learning_rate=1e-1,
        calibration_modules=calibrators,
        trainable_parameters_filter=trainable_parameters_filter,
        **trainer_kwargs,
    )

  def test_trainer_with_trainable_parameters_filter(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    model = _make_coupled_model()
    rollout_trainer = self._create_coupled_model_trainer(
        model, data_loader, self.test_dir, freeze_damping=True
    )
    rollout_trainer.run_training()

    forcing_after_stage1 = float(model.forcing.get_value())
    self.assertNotAlmostEqual(forcing_after_stage1, 8.0)
    self.assertAlmostEqual(float(model.damping.rate.get_value()), 0.5)

    # Verify saved checkpoint stores distinct ema_params and params, and
    # includes full model parameters (both trainable and non-trainable).
    restore_args = rollout_trainer.get_checkpoint_state(restore=True)
    ckpt = rollout_trainer.checkpoint_manager.restore(2, args=restore_args)
    saved_forcing = float(ckpt.params['forcing'].get_value())
    saved_ema_forcing = float(ckpt.ema_params['forcing'].get_value())
    self.assertAlmostEqual(saved_forcing, forcing_after_stage1)
    self.assertNotAlmostEqual(saved_ema_forcing, saved_forcing)
    self.assertAlmostEqual(
        float(ckpt.params['damping']['rate'].get_value()), 0.5
    )
    self.assertAlmostEqual(
        float(ckpt.ema_params['damping']['rate'].get_value()), 0.5
    )

    # Verify resuming from checkpoint preserves tags and only updates trainable
    # parameters.
    resumed_model = _make_coupled_model()
    resumed_trainer = self._create_coupled_model_trainer(
        resumed_model,
        data_loader,
        self.test_dir,
        freeze_damping=True,
        duration=4,
    )
    resumed_trainer.run_training()

    forcing_after_resume = float(resumed_model.forcing.get_value())
    self.assertNotAlmostEqual(forcing_after_resume, forcing_after_stage1)
    self.assertAlmostEqual(float(resumed_model.damping.rate.get_value()), 0.5)

  def test_trainer_raises_if_no_parameters_are_trainable(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    rollout_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        self._create_data_loader(all_data),
        self.test_dir,
        trainable_parameters_filter=nnx.WithTag('missing_tag'),
    )
    with self.assertRaisesRegex(ValueError, 'No trainable parameters matched'):
      rollout_trainer.run_training()

  def test_new_trainer_restores_checkpoint_with_frozen_parameters(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    self._create_coupled_model_trainer(
        _make_coupled_model(), data_loader, self.test_dir, freeze_damping=True
    ).run_training()

    # Tags are set when the trainer is constructed, hence checkpoints with
    # frozen parameters can be restored without initializing the experiment.
    model = _make_coupled_model()
    new_trainer = self._create_coupled_model_trainer(
        model, data_loader, self.test_dir, freeze_damping=True
    )
    self.assertEqual(model.damping.rate.tag, 'non_trainable')
    restore_args = new_trainer.get_checkpoint_state(restore=True)
    ckpt = new_trainer.checkpoint_manager.restore(2, args=restore_args)
    self.assertAlmostEqual(
        float(ckpt.params['damping']['rate'].get_value()), 0.5
    )

  def test_warm_start_with_newly_frozen_parameters(self):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)
    source_dir = self.create_tempdir().full_path
    source_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(), data_loader, source_dir
    )
    source_trainer.run_training()
    source_ema_params = source_trainer.checkpoint_manager.restore(
        2, args=source_trainer.get_checkpoint_state(restore=True)
    ).ema_params
    source_damping = float(source_ema_params['damping']['rate'].get_value())
    source_forcing = float(source_ema_params['forcing'].get_value())
    self.assertNotAlmostEqual(source_damping, 0.5)  # damping was trained.
    checkpoint_dir = os.path.join(source_dir, 'checkpoints')

    with self.subTest('restoring_optimizer_state_raises'):
      warm_start_trainer = self._create_coupled_model_trainer(
          _make_coupled_model(),
          data_loader,
          self.create_tempdir().full_path,
          freeze_damping=True,
          initial_checkpoint=trainer.InitialCheckpoint(
              checkpoint_dir=checkpoint_dir,
              checkpoint_step=2,
              reset_optimizer_state=False,
          ),
      )
      with self.assertRaisesRegex(ValueError, 'reset_optimizer_state=True'):
        warm_start_trainer.run_training()

    with self.subTest('resetting_optimizer_state_keeps_frozen_parameters'):
      model = _make_coupled_model()
      self._create_coupled_model_trainer(
          model,
          data_loader,
          self.create_tempdir().full_path,
          freeze_damping=True,
          initial_checkpoint=trainer.InitialCheckpoint(
              checkpoint_dir=checkpoint_dir,
              checkpoint_step=2,
              reset_optimizer_state=True,
          ),
      ).run_training()
      self.assertAlmostEqual(
          float(model.damping.rate.get_value()), source_damping
      )
      self.assertNotAlmostEqual(
          float(model.forcing.get_value()), source_forcing
      )

  def test_ensure_replicated(self):
    mesh = jax.sharding.Mesh(jax.devices()[:1], ('batch',))
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    with self.subTest('replicates_unsharded_leaves'):
      state = {'w': nnx.Param(jnp.ones((2, 2)))}
      replicated = train_utils.ensure_replicated(state, mesh=mesh)
      self.assertEqual(
          replicated['w'].get_value().sharding, replicated_sharding
      )

    with self.subTest('raises_on_sharded_array'):
      sharded_arr = jax.device_put(
          jnp.ones((2, 2)),
          jax.sharding.NamedSharding(
              mesh, jax.sharding.PartitionSpec('batch', None)
          ),
      )
      with self.assertRaisesRegex(
          ValueError, 'Expected unsharded or replicated sharding'
      ):
        train_utils.ensure_replicated({'w': sharded_arr}, mesh=mesh)

    with self.subTest('raises_on_mismatched_named_sharding'):
      other_mesh = jax.sharding.Mesh(jax.devices()[:1], ('other_axis',))
      other_sharding = jax.sharding.NamedSharding(
          other_mesh, jax.sharding.PartitionSpec()
      )
      mismatched_arr = jax.device_put(jnp.ones((2, 2)), other_sharding)
      with self.assertRaisesRegex(
          ValueError, 'Expected unsharded or replicated sharding'
      ):
        train_utils.ensure_replicated({'w': mismatched_arr}, mesh=mesh)

  @parameterized.parameters(True, False)
  def test_evaluate_on_restore(self, evaluate_on_restore):
    _, all_data = self.create_model_and_data(multiscale=False)
    data_loader = self._create_data_loader(all_data)

    # Initial run saves checkpoint at step 2.
    first_saver = InMemorySaver()
    first_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        data_loader,
        self.test_dir,
        duration=2,
        online_metrics_saver=first_saver,
    )
    first_trainer.run_training()
    first_steps = [s for s, _ in first_saver.metrics]
    self.assertIn(0, first_steps)
    self.assertIn(2, first_steps)

    # Resume from step 2 to step 4 with cadence=2.
    resumed_saver = InMemorySaver()
    resumed_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        data_loader,
        self.test_dir,
        duration=4,
        online_metrics_saver=resumed_saver,
        evaluate_on_restore=evaluate_on_restore,
    )
    resumed_trainer.run_training()
    resumed_steps = [s for s, _ in resumed_saver.metrics]
    if evaluate_on_restore:
      self.assertIn(2, resumed_steps)
    else:
      self.assertNotIn(2, resumed_steps)
    self.assertIn(3, resumed_steps)
    self.assertIn(4, resumed_steps)

  @parameterized.named_parameters(
      dict(testcase_name='nested', nested=True),
      dict(testcase_name='flattened', nested=False),
  )
  def test_debug_terms_are_recorded_for_each_loss_term(self, nested: bool):
    _, all_data = self.create_model_and_data(multiscale=False)
    aggregator = aggregation.Aggregator(
        dims_to_reduce=('ensemble', 'batch', 'k'), weight_by=[]
    )
    # Both terms return debug terms of the same names.
    loss = evaluators.Evaluator(
        metrics={
            'crps': probabilistic_losses.CRPS(),
            'pseudo_huber': probabilistic_losses.CRPS(delta=1.0),
        },
        aggregators=aggregator,
    )
    if nested:
      loss = evaluators.NestedEvaluators(evaluators={'slow': loss})
      dataset_prefix, variable = 'slow_', 'x'
    else:
      loss = evaluators.FlattenedEvaluator(loss)
      dataset_prefix, variable = '', 'slow.x'
    metrics_saver = InMemorySaver()
    rollout_trainer = self._create_coupled_model_trainer(
        _make_coupled_model(),
        self._create_data_loader(all_data),
        self.test_dir,
        online_metrics_saver=metrics_saver,
        loss=loss,
    )
    rollout_trainer.run_training()

    _, online_metrics = metrics_saver.metrics[0]
    # The loss is recorded for the train stage (`loss`) and the `eval` schema.
    expected_keys = []
    for schema in ('loss', 'eval'):
      for term in ('crps', 'pseudo_huber'):
        group = f'{schema}_{dataset_prefix}{term}'
        expected_keys.append(f'{group}/relative_crps_{variable}')
        expected_keys.append(f'{group}/spread_skill_ratio_{variable}')
    self.assertContainsSubset(expected_keys, online_metrics.train)
    self.assertContainsSubset(expected_keys, online_metrics.eval)

  @parameterized.named_parameters(
      dict(testcase_name='default'),
      dict(testcase_name='with_initial_loss', include_initial_loss=True),
      dict(testcase_name='with_callback', use_data_loading_callback=True),
  )
  def test_trainer_multi_slice_init(self, **trainer_kwargs):
    _, all_data = self.create_model_and_data(multiscale=False)
    k = cx.LabeledAxis('k', np.arange(8))
    model = MultiSliceLorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
    eval_metrics, loss = self._create_evaluators(
        dims_to_reduce=('ensemble', 'batch', 'k')
    )
    dt_slow = model.timestep * 4

    def inputs_spec(steps: int):
      # Timedeltas start at -dt_slow so assimilation receives [-dt_slow, 0].
      timedelta = coordinates.TimeDelta(np.arange(-1, steps) * dt_slow)
      return _construct_spec(model.inputs_spec, timedelta)

    metrics_saver = InMemorySaver()
    rollout_trainer = _make_trainer(
        model,
        self._create_data_loader(all_data),
        self.test_dir,
        train_stages=[(2, inputs_spec(3))],
        eval_inputs_spec=inputs_spec(5),
        queries_spec=self._create_queries_specs(model),
        loss=evaluators.FlattenedEvaluator(loss),
        eval_metrics=evaluators.FlattenedEvaluator(eval_metrics),
        time_sample_offset=dt_slow,
        online_metrics_saver=metrics_saver,
        **trainer_kwargs,
    )
    rollout_trainer.run_training()

    self.assertNoErrorBeforeTraining(
        metrics_saver, all_data, {'eval.mse/slow.x': ('slow', 'x')}
    )


def _mse_evaluator(dims_to_reduce, scale_by=()) -> evaluators.Evaluator:
  aggregator = aggregation.Aggregator(
      dims_to_reduce=dims_to_reduce, weight_by=[], scale_by=scale_by
  )
  return evaluators.Evaluator(
      metrics={'mse': deterministic_metrics.MSE()},
      aggregators={'mse': aggregator},
  )


class ComputeRolloutAggregationsTest(absltest.TestCase):
  """Tests `compute_rollout_aggregations` on a model with known dynamics.

  The model adds `[1, -2]` to `x` in every step, so that its state `n` steps
  after initialization from `x0` is `x0 + n * [1, -2]`. The 'slow' dataset is
  available every 2 steps and the 'fixed_point' dataset, which observes
  `x[k=1]`, every 4 steps. All values are small integers, so the expected
  metric values below are computed by hand.

  Predictions of 'slow' x for the two batch elements are:
    step 0: [[0, 1], [2, -1]] (initialized from the data)
    step 2: [[2, -3], [4, -5]]
    step 4: [[4, -7], [6, -9]]
    step 6: [[6, -11], [8, -13]]
    step 8: [[8, -15], [10, -17]]
  and of 'fixed_point' x: [1, -1] at step 0, [-7, -9] at step 4 and
  [-15, -17] at step 8.

  The errors of 'slow' x are:
    step 2: [[-1, 0], [0, -1]], with squares that sum to 2
    step 4: [[0, -2], [-3, 0]], with squares that sum to 13
    step 6: [[0, -1], [1, 0]], with squares that sum to 2
    step 8: [[0, 0], [-2, 0]], with squares that sum to 4
  and of 'fixed_point' x: [-2, 0] at step 0, [-1, -3] at step 4 and [0, 2] at
  step 8.
  """

  def _make_model(self) -> lorenz96.LearnedLorenz96:
    k = cx.LabeledAxis('k', np.arange(2))
    step_delta = cx.field(np.array([1.0, -2.0], np.float32), k)
    model = lorenz96.LearnedLorenz96(
        k_axis=k,
        dt=0.01,
        transform=transforms.WrapFn(lambda inputs: {'x_delta': step_delta}),
    )
    model.operators['fixed_point'] = (
        observation_operators.TransformObservationOperator(
            transforms.Sel({'k': 1})
        )
    )
    return model

  def _lead_time_scaler(self, step: int, scale: float) -> scaling.ScaleFactor:
    """Returns a scaler of the statistics `step` model steps into a rollout."""
    return scaling.CoordinateMaskScaler(
        mask_coord=coordinates.TimeDelta([step * self._make_model().timestep]),
        masked_value=scale,
    )

  def _evaluate(
      self,
      evaluator: trainer.EvaluatorLike,
      with_fixed_point: bool,
      include_initial_loss: bool = False,
  ):
    """Returns metric values of `evaluator` over an 8 step rollout."""
    model = self._make_model()
    k = model.k_axis
    batch_axis = cx.SizedAxis('batch', 2)
    ensemble_axis = cx.SizedAxis('ensemble', 2)

    slow_timedelta = coordinates.TimeDelta(np.arange(5) * 2 * model.timestep)
    slow_x = np.array(
        [
            [[0, 1], [3, -3], [4, -5], [6, -10], [8, -15]],
            [[2, -1], [4, -4], [9, -9], [7, -13], [12, -17]],
        ],
        np.float32,
    )
    slow_time = jdt.to_datetime(
        np.datetime64('2000-01-01') + slow_timedelta.deltas
    )
    inputs = {
        'slow': {
            'x': cx.field(slow_x, batch_axis, slow_timedelta, k),
            'time': cx.field(slow_time, slow_timedelta).broadcast_like(
                cx.coords.compose(batch_axis, slow_timedelta)
            ),
        }
    }
    inputs_spec = {
        'slow': {
            'x': cx.coords.compose(slow_timedelta, k),
            'time': slow_timedelta,
        }
    }
    queries_spec = {'slow': {'x': k}}
    if with_fixed_point:
      fixed_point_timedelta = coordinates.TimeDelta(
          np.arange(3) * 4 * model.timestep
      )
      fixed_point_x = np.array([[3, -6, -15], [-1, -6, -19]], np.float32)
      inputs['fixed_point'] = {
          'x': cx.field(fixed_point_x, batch_axis, fixed_point_timedelta)
      }
      inputs_spec['fixed_point'] = {'x': fixed_point_timedelta}
      queries_spec['fixed_point'] = {'x': cx.Scalar()}
    # The model has no random processes, so the values of the keys are unused.
    rng = cx.field(
        jax.random.split(jax.random.key(0), (2, 2)), batch_axis, ensemble_axis
    )

    scan_specs = trainer.make_rollout_scan_specs(
        inputs_spec, queries_spec, model.timestep
    )
    (agg_states,) = trainer.compute_rollout_aggregations(
        model,
        transforms.Identity(),
        inputs,
        {},
        rng,
        [evaluator],
        scan_specs,
        batch_axis=batch_axis,
        ensemble_axis=ensemble_axis,
        include_initial_loss=include_initial_loss,
    )
    return evaluator.evaluate_metrics({}, {}, agg_states)

  def _compute_mse(
      self,
      with_fixed_point: bool,
      include_initial_loss: bool = False,
      scale_by=(),
  ) -> dict[str, float]:
    """Returns MSE of `x` over an 8 step rollout for each dataset."""
    mse_evaluators = {
        'slow': _mse_evaluator(('ensemble', 'batch', 'k'), scale_by)
    }
    if with_fixed_point:
      mse_evaluators['fixed_point'] = _mse_evaluator(
          ('ensemble', 'batch'), scale_by
      )
    metric_values = self._evaluate(
        evaluators.NestedEvaluators(mse_evaluators),
        with_fixed_point,
        include_initial_loss,
    )
    return {
        dataset_key: float(values['mse']['x'].data)
        for dataset_key, values in metric_values.items()
    }

  def assertMetricsEqual(self, actual: dict[str, float], expected):
    self.assertCountEqual(actual, expected)
    for key, expected_value in expected.items():
      # Inputs, predictions and errors are integers that are exact in float32,
      # so only the final division can round.
      np.testing.assert_allclose(
          actual[key], expected_value, rtol=1e-6, err_msg=key
      )

  def test_single_cadence(self):
    actual = self._compute_mse(with_fixed_point=False)
    self.assertMetricsEqual(actual, {'slow': 21 / 16})

  def test_nested_cadences(self):
    actual = self._compute_mse(with_fixed_point=True)
    self.assertMetricsEqual(actual, {'slow': 21 / 16, 'fixed_point': 14 / 4})

  def test_include_initial_loss(self):
    actual = self._compute_mse(with_fixed_point=True, include_initial_loss=True)
    # Step 0 adds 4 exact predictions to 'slow' and 2 values to 'fixed_point',
    # whose target is not the value the model is initialized to.
    self.assertMetricsEqual(actual, {'slow': 21 / 20, 'fixed_point': 18 / 6})

  def test_scale_by_lead_time(self):
    actual = self._compute_mse(
        with_fixed_point=True, scale_by=[self._lead_time_scaler(4, 0.0)]
    )
    # Step 4 has 13 of the 21 squared errors of 'slow' and 10 of the 14 of
    # 'fixed_point'.
    self.assertMetricsEqual(actual, {'slow': 8 / 16, 'fixed_point': 4 / 4})

  def test_scale_by_initial_lead_time(self):
    actual = self._compute_mse(
        with_fixed_point=True,
        include_initial_loss=True,
        scale_by=[self._lead_time_scaler(0, 0.5)],
    )
    # 'slow' has no errors at step 0. The squared errors of 'fixed_point' at
    # step 0 sum to 4, which the scaler halves.
    self.assertMetricsEqual(actual, {'slow': 21 / 20, 'fixed_point': 16 / 6})

  def test_flattened_evaluator(self):
    evaluator = evaluators.FlattenedEvaluator(
        _mse_evaluator(('ensemble', 'batch', 'k'))
    )
    metric_values = self._evaluate(evaluator, with_fixed_point=False)
    actual = {k: float(v.data) for k, v in metric_values['mse'].items()}
    self.assertMetricsEqual(actual, {'slow.x': 21 / 16})

  def test_crps_of_identical_members(self):
    aggregator = aggregation.Aggregator(
        dims_to_reduce=('ensemble', 'batch', 'k'), weight_by=[]
    )
    evaluator = evaluators.NestedEvaluators({
        'slow': evaluators.Evaluator(
            metrics={'crps': probabilistic_losses.CRPS()},
            aggregators={'crps': aggregator},
        )
    })
    metric_values = self._evaluate(evaluator, with_fixed_point=False)
    actual = float(metric_values['slow']['crps']['x'].data)
    # The ensemble members are equal, so CRPS is the mean absolute error. The
    # absolute errors sum to 2, 5, 2 and 2 at steps 2, 4, 6 and 8.
    self.assertMetricsEqual({'slow': actual}, {'slow': 11 / 16})

  def test_scan_specs_of_other_timestep_raises(self):
    model = self._make_model()
    k = model.k_axis
    timedelta = coordinates.TimeDelta(np.arange(2) * 2 * model.timestep)
    scan_specs = trainer.make_rollout_scan_specs(
        {'slow': {'x': cx.coords.compose(timedelta, k)}},
        {'slow': {'x': k}},
        2 * model.timestep,
    )
    with self.assertRaisesRegex(ValueError, 'does not match'):
      trainer.compute_rollout_aggregations(
          model,
          transforms.Identity(),
          {},
          {},
          cx.field(jax.random.key(0)),
          [_mse_evaluator(('ensemble', 'batch', 'k'))],
          scan_specs,
          batch_axis=cx.SizedAxis('batch', 2),
          ensemble_axis=cx.SizedAxis('ensemble', 2),
      )



if __name__ == '__main__':
  absltest.main()
