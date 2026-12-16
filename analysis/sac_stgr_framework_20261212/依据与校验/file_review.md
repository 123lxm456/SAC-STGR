# 项目文件逐项结构清单

自动结构扫描不等于逐行人工语义审阅。生成日志、二进制权重及依赖文件不作为主方案依据。核心链路的语义核对见 source_alignment.md。

## tests/test_ppo_paired.py
PPO paired scheduling, fairness and failure gates; no SUMO is started.
定义：profile@20, PPOPairedTests@24, test_true_nonfinite_gradient_saves_diagnostics_and_does_not_step@25, test_profile_retains_historical_budgets_and_baseline_hyperparameters@53, test_invalid_seed_budget_horizon_method_or_ppo_setting_rejected@66, test_six_jobs_pair_each_model_and_seed_without_cross_product@88, test_reference_changes_fail_before_workers@100, test_failed_train_prevents_test_and_later_seeds@117, test_successful_schedule_exports_three_seed_mean_and_sample_sd@132, test_prepare_only_freezes_matching_scenes_without_starting_workers@174, test_ppo_worker_preserves_compressed_evidence_tensorboard_and_frozen_test@186, training@142, audit@145, worker@151
依赖：import copy; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import run_m1_s0_paired as paired; from algos.experiment_scope import validate_protocol; from algos.p5_experiment import make_directory; import numpy as np; import torch; import original_worker; from algos.system_baselines import PPOAgent, PPONumericalError; import run_experiments; from contextlib import redirect_stdout; from io import StringIO; import original_worker; from export_test_curves import export; from summarize_experiments import audit_result; from tensorboard.backend.event_processing.event_accumulator import EventAccumulator; from test_p5_worker import FakeEnv

## tests/test_training_console.py
Worker output is visible live and retained even on nonzero exit.
定义：ConsoleTests@14, test_line_is_flushed_before_worker_exits@15, test_console_and_log_capture_stdout_stderr_and_exit_code@34, Console@20, write@21
依赖：from contextlib import redirect_stdout; from io import StringIO; from pathlib import Path; import sys; import tempfile; import unittest; from run_candidate import run_logged

## tests/test_p1.py
Focused checks for the shared P1 input and risk-buffer fixes.
定义：DirectionMap@21, P1Tests@34, get_facing_intersection@22, qurey_edge_direction@25, qurey_inner_edge_direction@29, test_default_b0_cuda_optimizer_and_padding@36, test_all_eight_groups_appear_once_on_both_road_types@58, test_buffer_uses_same_masked_padding_and_no_fake_safe_sample@76, test_mask_excludes_padded_values_from_last_step_score@94, test_sac_completes_five_optimizer_steps@106, test_risk_update_requires_both_classes_and_keeps_optimizer@134, small_buffer@109, counted_step@125
依赖：import sys; import unittest; import importlib; from pathlib import Path; from types import SimpleNamespace; from unittest.mock import patch; import numpy as np; import torch; from Env import Env; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## tests/test_mixed_author.py
Behavioral/real-RLlib checks; no formal traffic training or evaluation.
定义：Vehicles@23, vehicle@28, FakeEnvironment@33, AuthorBehaviorTests@69, RealAuthorLearnerTests@190, SyntheticAdapterLoopTests@246, __iter__@24, __init__@34, convert_virtual_id_to_real_id@52, need_to_control@55, get_distance_to_intersection@58, step@61, test_100m_rv_observation_floor_cells_without_changing_public_30m_queue@70, test_all_eight_rotations_are_permutations_with_ego_first@82, test_flexible_priority_uses_three_cells_others_eight_and_source_tie@89, test_source_soft_stop_and_common_vs_author_execution@102, test_next_wait_reward_requested_action_and_terminal_rules@110, test_bridge_preserves_request_and_separates_shield_from_physical_conflict@117, test_output_cannot_overlap_historical_data@131, test_unknown_uncontrolled_roads_are_not_observation_groups@139, test_prepare_and_verify_copy_route_bytes_and_reject_changes@145, test_loader_requires_real_adapter_and_source_hash@161, test_rehashed_budget_or_disabled_mechanism_cannot_enter_formal_run@173, test_cuda_policy_real_update_when_available@191, test_real_c51_per_double_dueling_update_target_and_resume@209, test_train_epoch_checkpoint_resume_and_fixed_physical_test_loop@247, Policy@252, Learner@256, Bridge@270, get_weights@254, __init__@257, actions@260, record@261, update@264, epsilon@265, state@266, restore@267, __init__@271, physical_step@274, reset@282, step@286
依赖：import copy; import importlib.util; import json; from pathlib import Path; import sys; import tempfile; from types import SimpleNamespace as NS; import unittest; from unittest.mock import patch; import numpy as np; from algos.mixed_author.observation import AuthorSnapshot, KEYWORDS, rotated_order; from algos.mixed_author.controller import command, conflict; from algos.mixed_author.reward import author_reward; from algos.mixed_author.protocol import protected_output; from algos.mixed_author.env_adapter import MixedEnvironment; from algos.mixed_author.protocol import prepare, verify, sha, BASELINE; from algos.system_baselines import require_mixed_adapter; from algos.mixed_author.protocol import prepare; from algos.mixed_author.protocol import prepare, verify, atomic_json, canonical_hash; import torch; from algos.mixed_author.learner import AuthorLearner; import torch; from algos.mixed_author.learner import AuthorLearner; import random; from algos.mixed_author.adapter import MixedAdapter; from algos.mixed_author.protocol import prepare

## tests/test_m1_s0_paired.py
Paired schedule/statistics/failure tests; no simulator or training is run.
定义：profile@18, PairedTests@22, test_exact_budget_seed_matching_and_no_extra_methods@23, test_twelve_jobs_pair_own_model_seed_paths_and_tensorboard@45, test_generic_matrix_rejects_paired_profile@56, test_standalone_test_rejects_failed_training_exit_before_reading_model@61, test_failed_training_stops_before_dependent_test@71, test_all_six_trainings_and_tests_and_three_seed_sample_sd@84, test_prepare_only_builds_frozen_twelve_job_plan_without_workers@119, training@92, audit@94, worker@99
依赖：import copy; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import run_m1_s0_paired as paired; from algos.experiment_scope import validate_protocol; from algos.p5_experiment import make_directory; import run_experiments

## tests/test_p3.py
P3 online wiring checks; environment stubs never launch SUMO.
定义：ControlContext@25, P3Tests@40, __init__@29, convert_virtual_id_to_real_id@33, risk_history_context@36, test_training_entrypoint_runs_both_variants_with_stubbed_sumo@41, test_training_budget_stops_within_an_episode@44, test_training_budget_does_not_reset_an_extra_episode@47, test_horizon_mode_integrates_with_both_training_entrypoints@50, exercise_training_entrypoint@53, test_factory_preserves_b0_and_specified_m1_width@135, test_m1_optimizer_is_persistent_and_counts_actual_updates@141, test_adapter_weights_load_into_the_standalone_p2_model@161, test_batch_scoring_preserves_vehicle_mapping_and_physical_actions@174, test_consecutive_histories_and_context_resets_remain_independent@191, test_runtime_empty_and_invalid_inputs_do_not_issue_predictions@206, test_latency_records_are_bounded_and_totals_are_not_truncated@222, test_sac_action_risk_reward_replay_and_update_chain@233, test_cuda_m1_online_scoring_and_optimizer@258, StubEnv@60, __init__@63, reset@74, step@79, close@93
依赖：import importlib; import io; import json; import os; from pathlib import Path; import runpy; import sys; import tempfile; from types import SimpleNamespace; import unittest; from unittest.mock import patch, Mock; import numpy as np; import torch; from Env import Env; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.p4_data import read_dataset

## tests/test_p5.py
Synthetic functional fixtures only; never P5 effectiveness evidence.
定义：P5Tests@23, setUp@24, batch@29, test_all_variants_forward_padding_action_gradient_and_roundtrip@39, test_remaining_ablation_disables_only_recency_and_unknown_groups_fail@65, test_ablation_optimizer_owns_exactly_current_parameters_and_updates@70, test_offline_training_is_fixed_budget_and_test_labels_do_not_select_weights@80, row@92, test_physical_pairs_deduplicate_contiguous_reports_not_vehicle_observations@102, test_reference_metrics_match_source_monitor_formula_and_units@119, test_missing_physical_step_pair_details_and_departure_denominator_fail_closed@132, test_locked_protocol_rejects_missing_groups_duplicate_seeds_and_test_overlap@144, test_sparse_scene_smoke_budget_can_fill_sac_replay_without_changing_research_protocol@163, test_scenarios_keep_split_routes_and_scale_only_flow_density@173, test_failed_worker_exitcode_and_log_are_preserved@180, test_local_environment_cannot_grant_target_acceptance@187, test_system_references_are_required_and_cannot_escape_artifact_root@194, test_aggregation_uses_training_seed_units_and_preserves_negative_differences@201, test_ablation_cuda_real_update@210
依赖：import importlib.util; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import numpy as np; import torch; from algos.p5_models import create_p5_predictor, VARIANTS; from algos.p5_experiment import balanced_update, fit_offline, paired_summary, seed_all; from algos.p5_metrics import PhysicalMetrics, audit_physical; from accept_p5 import validate_protocol, protocol_hash, scenarios_at, execute, smoke_protocol; from audit_p5 import audit, system_references, within

## tests/test_original_scope.py
Original experiments: module isolation, scope enforcement and frozen execution.
定义：protocol@28, OriginalScopeTests@32, test_a_b_changes_only_fixed_temporal_bias_and_b0_has_no_spatial_attention@33, test_only_original_seven_are_accepted_and_extra_protocols_fail@66, test_matrix_has_no_extra_method_density_or_fcfs_training@79, test_full_execution_missing_mixed_fails_before_creating_jobs@88, test_plan_freezes_protocol_source_and_generated_test_scene@98, test_sac_ablations_train_and_s0_has_no_risk_collection_or_checkpoint@111, test_ppo_real_updates_and_frozen_common_evaluation_without_risk_branch@141, test_historical_training_cannot_be_relabelled_as_original@169, test_fcfs_observes_reset_and_idle_steps_on_common_fixed_horizon@177, test_summary_cannot_accept_an_extra_method_or_a_prepared_only_plan@198, Controller@182, __init__@183, observe@185, actions@187
依赖：from contextlib import redirect_stderr, redirect_stdout; import copy; from io import StringIO; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import numpy as np; import torch; from algos.experiment_scope import validate_protocol, ALL_VARIANTS; from algos.p5_models import create_p5_predictor; from algos.p5_experiment import make_directory; from experiment_plan import build_plan, verify_plan; import run_experiments; import p5_worker; import original_worker; from test_p5_worker import FakeAgent, FakeEnv; from summarize_experiments import summarize

## tests/test_delivery_checksums.py
Delivery manifests must remain consumable by Linux sha256sum on Windows.
定义：ChecksumTests@16, check_manifest@17, test_windows_delivery_checksum_has_literal_lf@23, test_windows_export_checksum_has_literal_lf@36
依赖：import hashlib; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import package_p5; import export_p5

## tests/test_p5_worker.py
Synthetic SUMO substitutes exercise P5 orchestration, not traffic results.
定义：FakeEnv@26, FakeAgent@80, WorkerTests@96, __init__@28, reset@42, step@46, get_queue_len@64, get_avg_wait_time@67, convert_virtual_id_to_real_id@70, risk_history_context@73, close@76, __init__@81, select_action@89, train@92, test_changed_training_hyperparameters_rejected_before_environment_start@97, test_modified_risk_checkpoint_rejected_before_environment_start@109, test_checkpoint_save_failure_cleans_owned_disk_replay@122, test_training_failure_records_failed_status_without_success_result@140, test_main_v3_shared_training_and_episode_physical_audits@156, test_training_and_fixed_horizon_evaluation_reuse_p4_runtime_without_sumo@207, add@85, agent@128
依赖：import json; import hashlib; from pathlib import Path; import sys; import tempfile; import tarfile; from types import SimpleNamespace; import unittest; from unittest.mock import patch; import numpy as np; import torch; import p5_worker; from sac.utils import Actor; from algos.p5_metrics import audit_physical; from algos.p5_experiment import fit_offline, corpus_fingerprint, make_directory; from accept_p5 import protocol_hash; from audit_p5 import audit; from sac.disk_replay import DiskReplayBuffer; from algos.journal_io import open_journal

## tests/test_p4_integrity.py
Audit must reconcile committed physical commands, samples and all counters.
定义：DataIntegrityTests@17, setUp@18, write_json@32, json@35, test_class_counts_must_match_actual_labels@38, test_removed_window_cannot_be_hidden_by_recounting_samples@45, test_extra_committed_command_without_a_sample_is_rejected@55, test_counter_values_cannot_be_negative_or_noninteger@63, test_actual_sent_command_must_be_bounded_even_with_rounding_tolerance@71, test_unmodified_closed_dataset_still_reads_identically@83
依赖：import json; from pathlib import Path; import sys; import tempfile; import unittest; import numpy as np; from algos.horizon_risk import HorizonRiskBuffer; from algos.p4_data import read_dataset

## tests/test_storage_archive.py
Lossless journal migration, failure recovery and native XZ compatibility.
定义：StorageArchiveTests@22, test_review_export_excludes_all_bulk_journal_encodings@23, test_sumo_native_gzip_preserves_all_simulation_rows@40, test_sumo_only_compresses_an_already_enabled_dump@55, test_xz_is_byte_exact_even_with_per_record_flush@66, test_rewards_compress_without_changing_summary_or_precision@80, test_closed_job_migration_preserves_metadata_models_and_all_bytes@92, test_unfinished_job_is_never_selected@119, test_conflict_retains_source_and_matching_duplicate_recovers@127, test_truncated_input_retained_and_no_partial_archive@144, test_original_metadata_mismatch_keeps_source@157, test_pointer_not_compressed_or_deleted@167
依赖：import gzip; import hashlib; import json; import shutil; import subprocess; from pathlib import Path; import sys; import tempfile; import tarfile; import unittest; import xml.etree.ElementTree as ET; from algos.journal_io import JournalWriter, journal_digest_size, open_journal; from optimize_storage import archive_file, optimize, digest; from reward_logging import RewardRecorder; from core.output_storage import compressed_dump_options; from export_p5 import export; from algos.p5_experiment import make_directory

## tests/test_p4.py
P4 boundary, leakage, censoring and calibration regressions (synthetic fixtures).
定义：P4Tests@21, setUp@22, buffer@27, stage@37, rows@43, test_collision_at_inclusive_horizon_labels_last_ten_executed_windows@47, test_collision_after_horizon_cannot_relabel_mature_negative@58, test_idle_steps_advance_future_and_control_departure_is_not_safe@66, test_real_arrival_is_negative_and_collision_has_precedence@74, test_disappearance_reset_and_budget_end_are_censored@83, test_unexecuted_action_is_not_a_training_or_dataset_sample@95, test_unsent_scored_action_is_excluded_after_successful_step@101, test_legacy_callbacks_cannot_label_p4_and_holdout_never_enters_training@112, test_context_change_resets_history_but_preserves_real_future@120, test_skipped_simulation_step_and_unscored_commit_fail@130, make_partitions@143, test_independent_natural_ratio_audit_and_validation_only_calibration@160, test_zero_positive_dataset_does_not_claim_calibration_or_full_acceptance@173, test_cross_seed_route_scene_and_vehicle_leakage_are_rejected@179, test_duplicate_collection_cannot_inflate_event_evidence@197, test_finalized_horizon_pools_update_both_predictors@202, test_target_environment_mismatch_stops_p4_collection@222, test_frozen_collector_entrypoint_commits_real_actions_and_never_optimizes@246, test_tampered_label_and_incomplete_dataset_are_rejected@308, test_metrics_have_known_values_and_order_independent_ties@320, test_generated_scenarios_have_disjoint_complete_routes_and_seeds@332, StubEnv@254, __init__@257, convert_virtual_id_to_real_id@263, risk_history_context@266, reset@269, step@272, close@280
依赖：import json; import importlib.util; from pathlib import Path; import sys; import tempfile; import unittest; from types import SimpleNamespace; from unittest.mock import patch; import numpy as np; from algos.horizon_risk import HorizonRiskBuffer, route_hash; from algos.p4_data import read_dataset, audit_datasets, create_scenarios, score_metrics, fit_calibration, apply_calibration, write_reliability; import xml.etree.ElementTree as ET; import torch; from algos.online_risk import create_risk_predictor; from unittest.mock import Mock; import torch; from algos.online_risk import create_risk_predictor; from sac.utils import Actor

## tests/test_candidate_protocol.py
Missing configuration must stop before imports or run-directory creation.
定义：ProtocolTests@16, test_missing_protocol_fails_before_creating_output@17, test_current_protocol_loads_and_bad_json_or_budget_is_rejected@33
依赖：from contextlib import redirect_stderr; from io import StringIO; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import run_candidate

## tests/test_efficient_storage.py
Storage changes preserve replay sampling, labels, metrics and original bytes.
定义：EfficientStorageTests@25, test_binary_hash_streams_and_logical_jsonl_hash_survives_compression@26, test_cuda_replay_indices_and_values_match_original@42, test_replay_wraparound_exact_samples_rng_and_owned_cleanup@60, test_five_sac_updates_match_device_replay_exactly@80, test_compressed_and_raw_risk_datasets_have_identical_labels_bytes_fingerprints@105, test_finished_run_compression_preserves_bytes_models_and_training_monitor@136, test_unfinished_run_and_conflicting_gzip_are_rejected_without_deleting_raw@153, test_native_compressed_reader_checks_footer_on_early_close@166
依赖：import gzip; import hashlib; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import numpy as np; import torch; from sac.SAC import ReplayBuffer, SAC_countinuous; from sac.disk_replay import DiskReplayBuffer; from algos.horizon_risk import HorizonRiskBuffer; from algos.p4_data import read_dataset, sha_file; from algos.p5_experiment import corpus_fingerprint; from algos.journal_io import JournalWriter, journal_digest_size, journal_path; from compress_journals import compress_run; from p5_storage import open_journal

## tests/test_p5_storage.py
Lossless migration must preserve bytes, provenance, and deletion gates.
定义：mkdir@21, StorageTests@29, setUp@30, save@49, test_compressed_read_after_original_deleted_and_old_path_relocated@52, test_compressed_read_is_exercised_even_when_raw_original_still_exists@61, test_tampered_gzip_and_wrong_original_hash_are_rejected@67, test_partial_consumer_still_checks_entire_stream@75, test_traversal_and_object_name_mismatch_fail@81, test_raw_reader_without_index_preserves_default_behavior@91, test_dataset_adapter_uses_verified_bytes_and_removes_temporary_copy@97, test_export_skips_compressed_objects_and_keeps_storage_manifest@115, test_finalize_without_successful_target_proof_cannot_delete@126, test_snapshot_detects_source_replacement_before_deletion@131, test_prepare_verify_finalize_fixture_preserves_all_bytes_and_one_run@140, reader@105
依赖：import gzip; import hashlib; import json; from pathlib import Path; import sys; import tempfile; import os; import shutil; from types import SimpleNamespace; import unittest; from unittest.mock import patch; import p5_storage as storage; import consolidate_p5 as migrate; import export_p5; import tarfile

## tests/test_p5_progress.py
Partial-review hashes tolerate only the identified Git newline conversion.
定义：ProgressTests@13, test_newline_copy_matches_original_but_changed_event_is_rejected@14, test_recomputed_float_tolerance_does_not_hide_counter_or_schema_changes@27
依赖：import hashlib; from pathlib import Path; import sys; import tempfile; import unittest; from review_p5_progress import physical_digest, equivalent

## tests/test_extend_p4.py
Train-only extension planning must preserve holdouts and reject reused seeds.
定义：ExtensionTests@14, setUp@15, write@39, training@42, test_only_unused_training_seeds_are_planned_with_frozen_holdout_paths@50, previous@61, test_further_extension_preserves_prior_training_and_uses_fresh_seeds@80, test_repeated_seed_is_rejected@86, test_changed_checkpoint_cannot_be_mixed_into_training@90, test_non_target_or_skipped_base_tests_cannot_grant_extension@94, test_invalid_budget_is_rejected@104
依赖：import importlib.util; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch

## tests/test_p5_reuse.py
Task continuation preserves actual execution provenance and immutable data.
定义：ReuseTests@23, setUp@24, manager@57, test_only_complete_commands_and_matching_training_dependencies_are_selected@61, test_complete_task_is_copied_with_original_argv_log_exitcode_and_hashes@68, test_changed_protocol_or_common_corpus_refuses_reuse@78, test_missing_raw_journals_cannot_turn_a_review_snapshot_into_training_evidence@85, test_online_reuse_keeps_raw_journal_links_and_origin_metadata@92, test_relocated_origin_and_compressed_journals_keep_provenance_checks@111, test_orphan_worker_detection_matches_exact_project_script@151, test_modified_inherited_weights_or_original_failure_are_rejected@159, test_runtime_change_and_missing_provenance_are_rejected@170
依赖：import copy; import gzip; import hashlib; import json; from pathlib import Path; import sys; import shutil; import tarfile; import tempfile; import unittest; from unittest.mock import patch; import p5_reuse; from algos.p5_experiment import make_directory; from accept_p5 import active_worker_pids; from p5_storage import INDEX

## tests/test_p5_scope.py
Retired compatibility must never disguise protocol or source changes.
定义：ScopeTests@7, test_no_protocol_projection@8, test_source_changes_remain_visible@11
依赖：import sys; from pathlib import Path; import unittest; from p5_scope import projected, canonical_runtime

## tests/test_review.py
Post-P3 fault handling regressions; no CUDA or live SUMO required.
定义：ReviewTests@23, test_environment_declares_the_continuous_acceleration_it_actually_uses@24, test_arrival_removal_preserves_a_terminal_replay_transition@37, test_b0_cuda_errors_are_not_replaced_with_fabricated_scores@64, test_both_trainers_propagate_errors_instead_of_returning_zero_loss@73, test_sumo_startup_failure_is_bounded_and_explicit@89, test_evaluation_closes_environment_when_checkpoint_initialization_fails@101
依赖：import importlib; from pathlib import Path; import runpy; import sys; from types import SimpleNamespace; import unittest; from unittest.mock import Mock, patch; import numpy as np; import torch; from algos.transformer_risk_model import TransformerRiskPredictor; from algos.online_risk import OnlineSpatioTemporalRiskPredictor; from core.sumo_interface import SUMO; from Env import Env; from core.costomized_data_structures import Container, Vehicle

## tests/test_acceptance.py
The acceptance collector must fail closed and preserve existing evidence.
定义：AcceptanceTests@22, module@23, exercise@29, test_environment_mismatch_cannot_grant_acceptance@48, test_local_success_cannot_grant_target_acceptance@55, test_failed_p0_stops_before_p1_or_p3@62, test_existing_evidence_is_not_overwritten@69
依赖：import contextlib; import importlib.util; import io; import json; from pathlib import Path; import sys; import tempfile; from types import SimpleNamespace; import unittest; from unittest.mock import patch; import numpy; import torch

## tests/test_reward_logging.py
Measured reward decompositions survive step, episode and TensorBoard logs.
定义：RewardLoggingTests@14, test_components_and_episode_reset_use_exact_measured_denominators@15, test_unavailable_components_are_omitted_without_zero_fill@41, test_stale_nonfinite_and_inconsistent_components_fail_before_recording@53
依赖：import json; from pathlib import Path; import sys; import tempfile; from types import SimpleNamespace; import unittest; from reward_logging import RewardRecorder, reward_components

## tests/test_fresh_experiments.py
Synthetic functional checks, never traffic performance evidence.
定义：FreshTests@23, test_python37_strict_temporary_directory_cleanup_regression@24, _logging_repair_plan@43, test_logging_repair_preserves_protocol_models_and_original_plan@54, test_logging_repair_rejects_unknown_revision_and_other_source_changes@74, test_completed_training_and_test_are_audited_and_reused@89, _test_trajectory@107, test_tensorboard_complete_curves_reused_without_duplicates@121, test_tensorboard_interruption_leaves_no_final_directory_and_retries@134, test_tensorboard_rejects_incomplete_directory_and_wrong_horizon@147, test_budget_matrix_and_fcfs_no_training@158, test_missing_training_stops_tests_before_simulation@174, test_prior_correction_and_no_braking_bonus@183, test_delayed_diagnostics_and_real_balanced_sampling@190, test_real_sac_update_budget_and_replay_cleanup@202, test_fresh_worker_with_synthetic_environment@216, test_actual_risk_gradient_and_rng_isolation@233, StrictTemporaryDirectory@26, __init__@27, __enter__@29, __exit__@30
依赖：import copy; import hashlib; import json; from pathlib import Path; import sys; import tempfile; import shutil; import unittest; from unittest.mock import patch; import numpy as np; import torch; from algos.experiment_scope import validate_protocol; from algos.joint_risk import JointRiskBuffer, prior_probability; from core.physical_reward import physical_reward; from sac.SAC import SAC_countinuous; from run_fresh_experiments import jobs_for; from run_fresh_experiments import write_test_tensorboard; from algos.p5_experiment import make_directory; from experiment_plan import build_plan; from run_fresh_experiments import PY37_LOGGING_RUNNER_SHA256; from run_fresh_experiments import repair_logging_manifest; from experiment_plan import verify_plan; from run_fresh_experiments import repair_logging_manifest; import run_fresh_experiments as runner; from algos.p5_metrics import PhysicalMetrics; from algos.journal_io import journal_digest_size; from run_fresh_experiments import write_test_tensorboard; from tensorboard.backend.event_processing.event_accumulator import EventAccumulator; from run_fresh_experiments import write_test_tensorboard; from run_fresh_experiments import write_test_tensorboard; import run_fresh_experiments as runner; from sac.disk_replay import DiskReplayBuffer; from test_p5_worker import FakeEnv, FakeAgent; from algos.p5_experiment import make_directory; import p5_worker; from algos.original_models import OriginalRiskPredictor; from algos.risk_optimization import isolated_balanced_update

## tests/test_repairs.py
Regression checks for the P0/P1 audit findings, without starting SUMO.
定义：RepairTests@28, test_p0_archive_materializes_only_the_run_copy@29, test_p0_archive_rejects_unexpected_paths_before_writing@53, test_reward_uses_only_eight_waiting_fields@66, test_context_comes_from_the_observation_not_later_vehicle_state@74, test_history_resets_for_junction_segment_order_and_time_gap@79, test_history_copies_inputs_and_preserves_delayed_outcome@95, test_collision_elsewhere_does_not_label_an_old_junction@108, test_invalid_padding_and_imbalanced_batch_are_rejected@115, make_env@122, test_wait_is_bounded_and_detects_exhausted_traffic@129, test_observation_on_last_allowed_step_is_returned@139, test_run_reservation_respects_models_legacy_logs_and_markers@147, make_monitor@159, test_no_traffic_metrics_are_explicitly_undefined@163, test_monitor_window_uses_recorded_steps_and_separate_junctions@170, test_monitor_extends_capacity_without_losing_old_data@181, test_p0_recopy_uses_protected_reference_and_refuses_overwrite@189
依赖：import contextlib; import hashlib; import importlib.util; import io; import json; import math; from pathlib import Path; import subprocess; import sys; import tempfile; import tarfile; from types import SimpleNamespace; import unittest; from unittest.mock import Mock; import numpy as np; from Env import Env; from algos.transformer_risk_model import RiskExperienceBuffer; from core.monitor import DataMonitor; from core.runtime import wait_for_observation, reserve_run

## tests/test_fcfs_repair.py
Recovery integrity checks with synthetic files; no traffic-performance evidence.
定义：FCFSRepairTests@17, setup_run@18, test_completed_v1_repair_and_second_failed_attempt_migrate_to_v2@36, test_only_fcfs_attempts_and_old_summary_are_archived_models_preserved@58, test_interrupted_archival_can_finish_without_losing_old_evidence@95, test_unrelated_source_change_rejected_before_any_archival@111, test_different_tensorboard_root_rejected_before_mutation@122, interrupted@99
依赖：import copy; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; from experiment_plan import build_plan, verify_plan; from repair_fcfs_run import repair, BASELINE, OLD_BASELINE, SELF; from run_fresh_experiments import jobs_for; from repair_fcfs_run import V1_BASELINE, V1_REPAIR, FIXED_BASELINE

## tests/test_storage_verification.py
LFS placeholders must never be mistaken for verified experiment data.
定义：StorageVerificationTests@19, test_native_reader_explains_pointer_instead_of_gzip_error@20, test_preflight_lists_gzip_xz_weights_and_skips_real_data@30, test_verification_stops_before_digest_or_model_load@42, test_migration_reports_xz_pointer_as_unavailable_without_modification@52
依赖：import gzip; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; from algos.journal_io import is_lfs_pointer, open_journal, unmaterialized_journals; from optimize_storage import optimize; from verify_storage import verify

## tests/test_risk_optimization.py
Functional synthetic checks; never evidence of traffic performance.
定义：profile@28, RiskOptimizationTests@32, test_retains_real_positive_labels_after_recent_prior_becomes_zero@33, test_insufficient_real_support_does_not_create_labels_or_fake_loss@49, test_neutral_balanced_classifier_zero_gradient_and_rng_isolation@57, test_revision_hash_isolation_and_common_hyperparameters_unchanged@86, test_real_spatiotemporal_update_finite_reproducible_and_isolated@104, test_optimized_worker_logs_actual_epoch_skip_status_and_frozen_test@121, Constant@58, __init__@59, forward@63
依赖：import copy; import json; import random; from contextlib import redirect_stdout; from io import StringIO; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import numpy as np; import torch; from algos.risk_optimization import RetainedRiskBuffer, centered_risk_signal, isolated_balanced_update; from algos.experiment_scope import validate_protocol; from algos.p5_experiment import make_directory; from experiment_plan import protocol_hash; from test_p5_worker import FakeAgent, FakeEnv; import p5_worker; from algos.p5_models import create_p5_predictor

## tests/test_system_baselines.py
Behavioral checks for the required system references; no traffic-performance claims.
定义：SystemBaselineTests@27, test_server_like_saturated_probability_overflow_is_not_repaired_by_float64_alone@28, test_saturated_tanh_uses_real_latent_and_unchanged_policy_ratio_is_one@50, test_kl_guard_stops_before_extreme_ratio_or_optimizer_step@80, test_kl_early_stop_is_reported_and_does_not_change_environment_budget@100, test_ppo_finite_large_gradients_overflow_old_norm_but_clip_correctly@116, test_ppo_stable_norm_matches_reference_and_rejects_true_nan@132, test_ppo_clipped_tail_reproduces_old_nan_and_has_finite_fixed_gradient@142, test_ppo_log_surrogate_matches_original_values_and_gradients@157, test_ppo_gae_keeps_vehicle_trajectories_separate_and_respects_terminal@169, test_ppo_rollout_bootstraps_without_a_terminal@179, test_ppo_updates_real_parameters_and_frozen_checkpoint_roundtrip@186, test_ppo_rejects_discrete_substitute_and_invalid_observation@212, _env@218, test_fcfs_uses_control_zone_arrival_even_before_action_eligibility@234, test_fcfs_respects_occupied_internal_lane_and_fails_on_unknown_movement@253, test_fcfs_forgets_disappeared_vehicle_before_same_id_returns@266, test_fcfs_parses_the_actual_common_network@284, test_fcfs_route_lane_change_uses_sumo_link_on_actual_network@291, test_fcfs_old_sumo_best_lane_offset_and_continuation@317, test_fcfs_new_client_old_server_unsupported_0x33_is_cached@338, test_fcfs_multiple_destination_lanes_follow_sumo_choice_and_keep_conflicts@363, test_fcfs_request_indices_and_foes_match_independent_sumolib_on_actual_network@379, test_fcfs_ignores_permuted_traffic_light_signal_indices@409, test_missing_or_misidentified_mixed_adapter_cannot_run@419
依赖：import json; from pathlib import Path; import sys; import tempfile; from types import SimpleNamespace; import unittest; from unittest.mock import Mock; import numpy as np; import torch; from algos.system_baselines import PPOAgent, FCFSController, require_mixed_adapter, MIXED_DOI; from algos.system_baselines import _PPOKLStop; from unittest.mock import patch; from algos.system_baselines import PPONumericalError; from traci.exceptions import TraCIException, FatalTraCIError; import sumolib

## tests/test_main_v3.py
Correctness checks for M1; synthetic data cannot establish traffic gains.
定义：MainV3Tests@19, test_mask_invariance_action_gradient_independent_layers_and_roundtrip@20, test_weighted_bce_has_natural_prior_optimum@41, test_positive_floor_preserves_rare_event_gradient@57, test_natural_window_eviction_censor_and_balanced_sampling@73, test_reward_and_gate@89, test_protocol_budget@104, test_main_name_selects_protocol_implementation_without_changing_baseline@110, test_actual_env_assigns_physical_collision_and_missing_terminal@121, Constant@43, Constant@58, __init__@44, forward@48, __init__@59, forward@63, advance@142
依赖：import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import Mock; from types import SimpleNamespace; import numpy as np; import torch; from algos.main_risk import MainRiskPredictor, NaturalWindowBuffer, prior_weighted_update, risk_weight, risk_reward_signal; from core.physical_reward import physical_reward; from algos.p5_models import create_p5_predictor; from Env import Env; from core.costomized_data_structures import Container, Vehicle

## tests/test_metric_epoch_alignment.py
Epoch alignment uses measured boundaries and never fabricates risk losses.
定义：RecordingWriter@17, MetricEpochAlignmentTests@26, __init__@18, add_scalar@20, flush@22, test_actual_nonuniform_boundaries_and_absent_epoch@27, test_wrong_epoch_and_uncovered_update_are_rejected@43, test_s0_remains_missing_and_risk_scalar_requires_positive_count@52, test_render_keeps_epoch_gaps_in_the_plotted_line@66, test_method_colors_do_not_shift_when_s0_is_absent_from_loss_panel@84, test_same_poll_summary_race_reads_final_telemetry_before_epoch_completion@108, test_risk_diagnostics_are_training_tags_and_s0_missing_values_stay_absent@132, test_mirror_backfills_historical_epoch_means_from_real_reward_endpoints@155, inspect@72, inspect@90, finish_epoch_after_initial_telemetry_read@118
依赖：import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import numpy as np; from plot_run_metrics import risk_loss_epochs, render; from tensorboard_live import log_episode, log_training, LogMirror; import tensorboard_live; import matplotlib; from matplotlib import pyplot as plt; import matplotlib; from matplotlib import pyplot as plt

## tests/test_training_progress.py
Status distinguishes real progress, completed runs and failed runs.
定义：ProgressTests@15, test_ppo_update_counter_is_visible_in_console_and_status@16, test_initial_status_step_and_time_intervals_and_completion@25, test_exception_is_recorded_without_hiding_original_failure@51, test_incomplete_or_regressing_steps_are_not_success@62
依赖：from contextlib import redirect_stdout; from io import StringIO; import json; from pathlib import Path; import sys; import tempfile; import unittest; from training_progress import TrainingProgress

## tests/test_source_alignment.py
Source reward, revision isolation and complete measured plotting contracts.
定义：SourceAlignmentTests@28, test_removed_cached_vehicle_is_not_counted_as_physical_queue_occupant@29, test_reward_matches_author_code_including_action_signed_conflict_term@41, test_removed_vehicle_keeps_terminal_transition_and_measured_zero_source_reward@53, test_reference_cr_uses_reported_vehicle_counts_and_entries_not_departures@82, test_revision_cannot_reuse_physical_reward_or_historical_checkpoint@94, test_real_pipeline_has_efficiency_and_audited_curve_endpoint_without_s0_risk_loss@110, test_explicit_subset_freezes_only_requested_jobs_without_claiming_full_matrix@140
依赖：from contextlib import redirect_stdout; from io import StringIO; import copy; import json; from pathlib import Path; import sys; import tempfile; from types import SimpleNamespace; import unittest; from unittest.mock import patch; import numpy as np; from Env import Env; from algos.experiment_scope import validate_protocol; from algos.p5_metrics import PhysicalMetrics; from algos.p5_experiment import make_directory; from test_p5_worker import FakeEnv, FakeAgent; import p5_worker; from plot_run_metrics import training, plot; from export_test_curves import export; from core.costomized_data_structures import Container, Vehicle; from unittest.mock import Mock; from core.costomized_data_structures import Container, Vehicle; import run_experiments; from summarize_experiments import summarize

## tests/test_m1_s0_single.py
Single-seed command construction and fail-fast dependency checks; no SUMO.
定义：SingleRunTests@18, test_command_index_can_be_updated_atomically_more_than_once@19, exercise_complete_jobs@27, test_all_four_successful_jobs_update_commands_and_finish_summary@79, test_resume_reuses_completed_m1_and_only_runs_s0@82, test_continuation_records_runner_change_but_rejects_other_source_changes@85, test_profile_has_exact_requested_budget_and_one_common_seed@102, test_jobs_train_then_load_their_own_model_and_log_tensorboard@121, test_prepare_only_freezes_valid_plan_without_starting_workers@130, test_failed_training_never_starts_its_test@154, worker@48, audited@58
依赖：import copy; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch; import run_m1_s0; from algos.p5_experiment import make_directory; from algos.experiment_scope import validate_protocol; import hashlib; import shutil

## tests/test_tensorboard_live.py
Check live conversion against real TensorBoard event files.
定义：TensorBoardTests@14, test_incremental_logs_partial_writes_nulls_and_episode_axes@15
依赖：import json; from pathlib import Path; import sys; import tempfile; import unittest; import struct; from tensorboard_live import LogMirror, ScalarWriter; from tensorboard.compat.proto.event_pb2 import Event

## tests/test_p2.py
P2 contract checks independent of SUMO and the later online integration.
定义：P2Tests@17, test_default_width_masked_backward_has_finite_gradients@18, make_model@32, test_specified_default_architecture@38, test_field_slices_preserve_all_eight_distinct_groups@50, test_all_stages_keep_nine_tokens_and_score_one_vehicle@68, test_padded_steps_cannot_change_valid_last_step_score@86, test_padding_mask_uses_bool_required_by_locked_torch@101, test_current_action_and_each_encoder_have_gradient@111, test_state_dict_round_trip_and_bias_ablation@135, test_invalid_masks_and_shapes_fail_before_attention@155, test_cuda_forward_and_backward@169
依赖：import sys; import tempfile; import unittest; from pathlib import Path; from unittest.mock import patch; import numpy as np; import torch; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor

## tests/test_verify_p01234.py
The entry verifier must not grant acceptance from local/skipped/stale proof.
定义：VerifierTests@14, setUp@15, write@30, test_only_completed_target_history_is_accepted@33, test_summary_cannot_override_a_failed_real_exitcode@40, test_skipped_cuda_cannot_grant_gpu_acceptance@45, test_saved_paths_cannot_escape_the_project@51, test_semantic_cleanup_check_still_detects_algorithm_changes@59, test_optional_p5_callback_is_exact_and_other_environment_changes_still_fail@66
依赖：import importlib.util; import json; from pathlib import Path; import sys; import tempfile; import unittest; from unittest.mock import patch

## scripts/run_ppo_paired.py
Three PPO trainings (300 x 1000 decisions) and same-seed frozen 1500-step tests.

Uses the audited paired scheduler; never schedules M1 or w/o risk predictor.
定义：
依赖：import sys; from run_m1_s0_paired import main

## scripts/export_p5.py
Export review evidence; large online/common-corpus JSONL remains on server.
定义：export@11
依赖：import argparse; from datetime import datetime, timezone; import hashlib; from pathlib import Path; import tarfile; from p5_storage import relocated

## scripts/run_m1_s0_paired.py
Six paired M1 and w/o risk predictor trainings (300 epochs) and six frozen 1500-step tests.
定义：align_reference_routes@23, verify_comparison_reference@60, load_profile@88, jobs_for@95, audit_training@114, summarize@130, execute@178, main@231, content@35
依赖：import argparse; import csv; from datetime import datetime, timezone; import json; import math; from pathlib import Path; import platform; import statistics; import sys; import xml.etree.ElementTree as ET; from algos.experiment_scope import validate_protocol; from experiment_plan import build_plan, verify_plan; from run_candidate import run_logged; from run_m1_s0 import write_commands; from algos.p4_data import sha_file; from algos.p4_data import sha_file; from summarize_experiments import audit_result; from summarize_experiments import audit_result; from algos.p5_experiment import write_json; from summarize_experiments import audit_result; import torch; from algos.p5_experiment import make_directory, write_json; from export_test_curves import export

## scripts/stage_p5_storage.py
Stage verified lossless P5 journals. Never remove or modify source runs.
定义：fingerprint@15, verified_gzip@20, require@53, check_gzip@58, main@68
依赖：import argparse; from datetime import datetime, timezone; import gzip; import hashlib; import json; import os; from pathlib import Path; import tempfile

## scripts/run_experiments.py
Prepare exactly the original seven experiments; --execute runs the complete matrix.
定义：jobs_for@16, execute_jobs@42, main@62
依赖：import argparse; from datetime import datetime, timezone; import json; from pathlib import Path; import platform; import sys; from algos.experiment_scope import LEARNING_VARIANTS, ALL_VARIANTS; from experiment_plan import build_plan, mixed_readiness, verify_plan; from run_candidate import load_protocol, run_logged; from summarize_experiments import summarize; from algos.p5_experiment import write_json; from algos.p5_experiment import make_directory, write_json; import torch

## scripts/audit_p4.py
Audit completed P4 datasets; fit calibration only on their validation split.
定义：
依赖：import argparse; import json; from pathlib import Path; import sys; from algos.p4_data import audit_datasets, write_reliability

## scripts/accept_p4.py
P4 acceptance: real labels, isolation, natural-rate audit and calibration.

Exit 0 = target P4 gate passed (or auxiliary --local checks passed).
Exit 2 = engineering passed, natural-event evidence insufficient.
Exit 1 = failed checks or execution. Never starts P5; never connects SSH.
定义：main@20, command@47
依赖：import argparse; from datetime import datetime, timezone; import json; from pathlib import Path; import subprocess; import shutil; import sys; import xml.etree.ElementTree as ET; from accept_p012 import ROOT, collect_environment, source_manifest, write_json; from algos.p4_data import create_scenarios, audit_datasets, read_dataset, write_reliability; from algos.horizon_risk import PROTOCOL

## scripts/reward_logging.py
Rewards actually returned by Env.step; no reconstruction from traffic metrics.
定义：reward_components@6, RewardRecorder@18, __init__@19, record@31, summary@70, episode_summary@80, close@98
依赖：import json; import math; from algos.journal_io import JournalWriter

## scripts/run_unit_checks.py
Run all stage tests and retain machine-readable counts, skips and failures.
定义：main@10
依赖：import argparse; import json; from pathlib import Path; import sys; import unittest

## scripts/accept_p5.py
Immutable P5 runner. No SSH. --local and --smoke never grant acceptance.

Exit 0: local auxiliary checks or full target acceptance. Exit 2: smoke or
missing research evidence. Exit 1: failed execution/integrity check.
定义：read@22, protocol_hash@26, active_worker_pids@30, smoke_protocol@43, validate_protocol@55, scenarios_at@78, common_corpus@103, execute@138, main@163, stop@142, task@233
依赖：import argparse; import copy; from datetime import datetime, timezone; import hashlib; import json; import os; from pathlib import Path; import signal; import subprocess; import sys; import tarfile; import xml.etree.ElementTree as ET; from accept_p012 import ROOT, collect_environment, source_manifest, write_json; from algos.p5_models import RISK_VARIANTS, VARIANTS; from algos.p4_data import create_scenarios, sha_file; from algos.p4_data import audit_datasets, sha_file; from algos.p5_experiment import corpus_fingerprint; import fcntl; from audit_p5 import audit; from p5_reuse import ReuseManager

## scripts/training_progress.py
Human-readable progress and atomic status snapshots, independent of learning.
定义：TrainingProgress@9, __init__@10, __enter__@23, __exit__@27, _save@36, stage@49, update@54, complete@69
依赖：from datetime import datetime, timezone; import json; from pathlib import Path; import sys; import time

## scripts/consolidate_p5.py
Prepare, verify, then finalize a lossless single-directory P5 migration.

Linux server only. Preparation leaves every original file intact. Finalization
requires a fresh target regression, an equal full audit, and checked inventories.
定义：require@25, sha@30, read@38, ensure_directory@42, write@50, write_once_equal@55, snapshot@62, unchanged@70, regular_files@78, work_directory@85, copy_verified@89, code_signature@103, storage_usage@109, no_workers@119, prepare@133, check_migration@227, rebind@254, verify@285, finalize@306
依赖：import argparse; from datetime import datetime, timezone; import hashlib; import json; import os; from pathlib import Path; import subprocess; import sys; from p5_storage import PRIMARY, INDEX, safe_path, journal_digest_size; from stage_p5_storage import check_gzip; from audit_p5 import audit; from audit_p5 import audit; from audit_p5 import audit; import fcntl

## scripts/accept_p012.py
Collect P0/P1/P2 acceptance evidence; never connects by SSH or starts P3.
定义：write_json@18, source_manifest@22, collect_environment@34, main@72, command@86
依赖：import argparse; from datetime import datetime, timezone; import hashlib; import json; import os; from pathlib import Path; import platform; import re; import shutil; import subprocess; import sys; import numpy; import torch; from importlib.metadata import version; from importlib_metadata import version; import numpy; import torch

## scripts/clean_retired_eval_work.py
Remove only retired C1/C2/C3 evaluation work logs; keep run evidence.
定义：main@14
依赖：import argparse; from datetime import datetime, timezone; import hashlib; import json; from pathlib import Path; import re

## scripts/run_fresh_experiments.py
M1/PPO 200-epoch trainings and M1/FCFS/PPO paired 1000-step frozen tests.
定义：jobs_for@25, write_test_tensorboard@30, repair_logging_manifest@71, summarize@121, execute@163, main@201
依赖：import argparse; import csv; import hashlib; import json; import math; from pathlib import Path; import statistics; import sys; import tempfile; import shutil; from algos.experiment_scope import validate_protocol; from algos.p5_experiment import make_directory, write_json; from experiment_plan import build_plan, verify_plan; from run_m1_s0_paired import jobs_for as policy_jobs, audit_training; from run_candidate import run_logged; from summarize_experiments import audit_result, METRICS; from tensorboard_live import ScalarWriter, log_episode; from algos.journal_io import open_journal; from algos.p5_metrics import PhysicalMetrics; import torch

## scripts/audit_p0123.py
Read-only structural/dependency audit; does not grant target acceptance.

Historical sources are compared after LF normalization because transferred
text files may use CRLF. Binary artifacts are always checked byte-for-byte.
No pickle is executed and no archive is extracted onto the filesystem.
定义：sha@25, audit@29
依赖：import argparse; import ast; import gzip; import hashlib; import json; import os; from pathlib import Path; import pickletools; import re; import tarfile; import xml.etree.ElementTree as ET; import zipfile; from p5_storage import relocated

## scripts/historical_analysis/m1_s0_analysis_20261204/verify.py
Independent deliverable checks; never modifies input experiments.
定义：check_source@11
依赖：from pathlib import Path; import json, hashlib, re, sys; from concurrent.futures import ThreadPoolExecutor; import numpy as np; import pandas as pd; from PIL import Image; import xml.etree.ElementTree as ET

## scripts/historical_analysis/m1_s0_analysis_20261204/analyze.py
Offline read-only experiment analysis. Only writes within this output folder.
定义：digest@20, track@25, read@26, same@29, audit@33, csv@46, panel@47, savefig@61, main@64
依赖：from pathlib import Path; import sys, json, hashlib, gzip, bisect; import numpy as np; import pandas as pd; import matplotlib; import matplotlib.pyplot as plt; from matplotlib.ticker import MaxNLocator; from algos.p5_metrics import PhysicalMetrics

## scripts/historical_analysis/m1_s0_analysis_20261204/inspect_training.py
（无模块说明）
定义：
依赖：from pathlib import Path; import json, numpy as np, pandas as pd

## scripts/historical_analysis/m1_s0_analysis_20261204/test_stages.py
（无模块说明）
定义：
依赖：from pathlib import Path; import pandas as pd; import matplotlib; import matplotlib.pyplot as plt

## scripts/historical_analysis/m1_s0_analysis_20261204/cr_detail.py
（无模块说明）
定义：
依赖：from pathlib import Path; import pandas as pd; import matplotlib; import matplotlib.pyplot as plt

## scripts/verify_storage.py
Recompute archived bytes, checkpoints, physical metrics and frozen curves.
定义：verify@17
依赖：import argparse; import json; from pathlib import Path; import sys; import tempfile; import torch; from algos.journal_io import journal_digest_size, journal_path, unmaterialized_journals; from algos.p4_data import sha_file; from algos.p5_metrics import audit_physical; from export_test_curves import export

## scripts/p5_storage.py
Read immutable P5 evidence after lossless storage consolidation.

Only the migration index redirects historical paths. Original JSON evidence
is never rewritten. Compressed streams are checked against original hashes.
定义：index@22, relative@33, safe_path@41, relocated@50, journal_record@63, journal_exists@84, open_journal@94, CheckedReader@118, journal_digest_size@140, iter_journal_rows@149, read_online_dataset@156, __init__@119, read@123, __iter__@129, verify@135
依赖：from contextlib import contextmanager; import gzip; import hashlib; import json; import os; import shutil; import tempfile; import sys; from pathlib import Path; from algos.journal_io import journal_path; from algos.p4_data import read_dataset; from algos.journal_io import open_journal as open_native_journal

## scripts/review_p5_progress.py
Read-only review of partial P5 snapshots, never full research acceptance.

Reuses P4 prediction/calibration and P5 physical metrics. Raw online/P4 JSONL
may remain on server; missing execution proof is pending, not completion.
定义：require@24, equivalent@29, physical_digest@43, review@57, execution@90
依赖：import argparse; import hashlib; import json; from pathlib import Path; import sys; import tarfile; import zipfile; import numpy as np; from algos.p4_data import sha_file, score_metrics, fit_calibration, apply_calibration; from algos.p5_metrics import audit_physical; from accept_p5 import protocol_hash, read, smoke_protocol; from p5_storage import relocated, journal_exists; from algos.journal_io import open_journal; from p5_scope import projected, canonical_runtime

## scripts/audit_storage.py
Read-only disk inventory including LFS pointers and replay/checkpoint bytes.
定义：audit@9
依赖：import argparse; from collections import Counter; import json; import os; from pathlib import Path

## scripts/p5_reuse.py
Task-level P5 continuation: copy verified completed jobs, never resume SGD.

Original evidence is read-only. Missing command proof (including old w/o risk predictor) means
that task is rerun from scratch in the new run. Raw training streams are linked
on Linux, not copied or deleted. Default CLI only inspects the proposed reuse.
定义：require@24, digest@29, runtime_signature@39, link_journal@46, completed_jobs@51, inspect@68, verify_reuse@95, ReuseManager@139, __init__@140, _save@155, reuse@158
依赖：import argparse; import hashlib; import json; import os; from pathlib import Path; import shutil; import sys; import tarfile; from accept_p5 import read, protocol_hash; from algos.p5_experiment import make_directory; from p5_scope import projected, canonical_runtime, included_job; from p5_storage import relocated, journal_digest_size, journal_record, journal_exists, open_journal; from review_p5_progress import review

## scripts/optimize_storage.py
Audit or losslessly archive completed jobs; never prune models or evidence.

Only samples/events and rewards are eligible. Original result/storage manifests
stay unchanged; an append-only receipt records physical representation changes.
定义：sync_directory@22, open_exact@31, digest@36, archive_file@45, optimize@111, main@182
依赖：import argparse; import gzip; import hashlib; import json; import lzma; import os; from pathlib import Path; import sys; import tempfile; from algos.journal_io import is_lfs_pointer

## scripts/compress_journals.py
Verify and losslessly compress bulk journals from a closed experiment.

Default is inspection only. --apply replaces each raw journal only after a
full gzip round trip and byte-level SHA-256 verification; models are untouched.
定义：digest@18, compress_run@28, main@107
依赖：import argparse; import gzip; import hashlib; import json; import os; from pathlib import Path; import sys; import tempfile

## scripts/benchmark_risk.py
Synchronized forward latency on synthetic inputs, never an accuracy result.
定义：main@17
依赖：import argparse; import json; from pathlib import Path; import sys; import time; import numpy as np; import torch; from algos.online_risk import create_risk_predictor, synchronize

## scripts/extend_p4_train.py
Extend only P4 train data with unused seeds; freeze existing evaluation data.

No model training, no P5, no SSH. Reuses collect_p4/audit_datasets. Exit codes:
0=data ready, 2=natural training support still insufficient, 1=execution error.
定义：read@18, plan_extension@22, fingerprint@77, main@89
依赖：import argparse; from datetime import datetime, timezone; import hashlib; import json; from pathlib import Path; import subprocess; import sys; from accept_p012 import ROOT, collect_environment, source_manifest, write_json; from algos.horizon_risk import PROTOCOL; from algos.p4_data import audit_datasets, sha_file, write_reliability

## scripts/package_p5.py
Package active source/docs only. Excludes original references and run data.
定义：build@12
依赖：import argparse; import hashlib; import io; import json; from pathlib import Path; import tarfile; from accept_p012 import ROOT, source_manifest

## scripts/repair_fcfs_run.py
Audit the known FCFS movement fix and retire only old FCFS test attempts.

Run this once before resuming run_fresh_experiments.py --phase all. Never
modifies a model, protocol, traffic input, M1/PPO result, or metric definition.
定义：digest@28, encoded@32, inventory@36, exact_file@48, repair@57, main@163
依赖：import argparse; import hashlib; import json; from pathlib import Path; import sys; from experiment_plan import verify_plan; from run_fresh_experiments import jobs_for

## scripts/run_candidate.py
Run one of the seven original experiments on reproducible common scenarios.
定义：run_logged@13, load_protocol@26, main@53
依赖：import argparse; from datetime import datetime, timezone; import json; from pathlib import Path; import subprocess; import sys; from algos.experiment_scope import validate_protocol, ALL_VARIANTS; from algos.experiment_scope import ALL_VARIANTS; from algos.p5_experiment import make_directory; from experiment_plan import build_plan, mixed_readiness; import torch; import platform

## scripts/p5_worker.py
Isolated P5 worker. Invoked by accept_p5.py; no SSH or historical writes.
定义：env_config@33, train@43, _train@49, evaluate@292, main@389
依赖：import argparse; from contextlib import ExitStack; import json; from pathlib import Path; import sys; import time; import numpy as np; import torch; from algos.p5_experiment import seed_all, write_json, fit_offline, load_corpus, balanced_update, corpus_fingerprint, make_directory; from algos.p5_models import create_p5_predictor; from algos.online_risk import OnlineRiskRuntime; from algos.horizon_risk import HorizonRiskBuffer; from algos.p4_data import sha_file; from algos.p5_metrics import PhysicalObserver, audit_physical; from core.runtime import wait_for_observation; from sac.SAC import SAC_countinuous; from sac.utils import Actor; from Env import Env; from algos.main_risk import NaturalWindowBuffer, prior_weighted_update, risk_weight, risk_reward_signal; from training_progress import TrainingProgress; from algos.journal_io import journal_digest_size, journal_path; from reward_logging import RewardRecorder, reward_components; from algos.risk_optimization import REVISION as RISK_REVISION, MODE as RISK_MODE, RetainedRiskBuffer, centered_risk_signal, isolated_balanced_update; from algos.joint_risk import JointRiskBuffer; from experiment_plan import protocol_hash; from experiment_plan import protocol_hash; from experiment_plan import protocol_hash; from experiment_plan import verify_plan; from algos.experiment_scope import validate_protocol, ALL_VARIANTS; from tensorboard_live import ScalarWriter, log_training, log_episode; from original_worker import run_system; from export_test_curves import export; from tensorboard_live import log_reward; from export_test_curves import export; from algos.joint_risk import prior_probability

## scripts/p5_scope.py
Strict evidence identity. Old scope/hash substitution was retired with P5 data.
定义：digest@4, projected@7, canonical_runtime@10, included_job@13
依赖：import hashlib

## scripts/run_mixed_comparison.py
Append Wang author-code experiments without changing the completed baseline.

prepare/verify/preflight never start SUMO or training. train/test are explicit.
定义：exclusive_run@25, preflight@35, adapter_for@55, audit_mixed@60, summarize@88, main@136
依赖：import argparse; from contextlib import contextmanager; import json; from pathlib import Path; import shutil; import statistics; import subprocess; import sys; from algos.mixed_author.protocol import BASELINE, SEEDS, atomic_json, canonical_hash, prepare, read, sha, verify; from importlib import metadata as package_metadata; import fcntl; from algos.mixed_author.learner import effective_config; import torch; import gym, traci, sumolib; from algos.system_baselines import require_mixed_adapter; from algos.journal_io import journal_digest_size, journal_path; from algos.p5_metrics import audit_physical; from algos.p5_metrics import audit_physical; from algos.journal_io import journal_digest_size, journal_path; import csv; import importlib_metadata as package_metadata; import time

## scripts/accept_p3.py
Validate P3 engineering integration after accepted P0/P1/P2; no SSH or P4.
定义：main@16, command@39
依赖：import argparse; from datetime import datetime, timezone; import json; from pathlib import Path; import shutil; import subprocess; import sys; import xml.etree.ElementTree as ET; import hashlib; from accept_p012 import ROOT, collect_environment, source_manifest, write_json

## scripts/run_m1_s0.py
Run M1 and w/o risk predictor: 100 x 1,000 training decisions, then 1,000 frozen test steps.

This single-seed entry is separate from the multi-seed research matrix.
Each successful training job is immediately followed by its own frozen test.
定义：load_profile@22, jobs_for@31, write_commands@47, continuation_plan@64, execute@95, main@153
依赖：import argparse; from datetime import datetime, timezone; import json; import os; from pathlib import Path; import platform; import sys; import tempfile; from algos.experiment_scope import validate_protocol; from experiment_plan import build_plan, verify_plan; from run_candidate import run_logged; import copy; from algos.p4_data import sha_file; from algos.p5_experiment import write_json; from algos.p5_experiment import write_json; from summarize_experiments import audit_result; from export_test_curves import export; from algos.p5_experiment import make_directory, write_json; import torch

## scripts/p0_snapshot.py
Create a byte-identical source work copy from protected reference files.
定义：digest@19, reference_inputs@23, main@61
依赖：from collections import Counter; from hashlib import sha256; import json; from pathlib import Path; import xml.etree.ElementTree as ET; import argparse; import tarfile

## scripts/benchmark_storage.py
Bounded real-data benchmark; original sample data is never modified.
定义：benchmark@14
依赖：import argparse; import json; from pathlib import Path; import sys; import tempfile; import time; from algos.journal_io import JournalWriter, open_journal, journal_digest_size

## scripts/check_mixed_author.py
Short functional SUMO check, never formal training or a performance test.

Uses an untrained real author policy, no gradient updates, only 128 physical
steps by default, and writes exclusively to a new tmp directory.
定义：main@17
依赖：import argparse; import json; from pathlib import Path; import pickle; import sys; import tempfile; from run_mixed_comparison import preflight; from algos.mixed_author.protocol import prepare, atomic_json; from algos.mixed_author.adapter import seed_all, working_directory; from algos.mixed_author.learner import AuthorLearner; from algos.mixed_author.env_adapter import create_environment; from algos.p5_metrics import PhysicalObserver, audit_physical; import torch

## scripts/original_worker.py
System references for original-v1, sharing the physical evaluation contract.
定义：system_config@20, ppo_agent@27, update_ppo@32, train_ppo@49, ControllerObserver@169, evaluate_system@179, revision_metadata@255, run_system@263, __init__@170, step@173
依赖：from contextlib import ExitStack; import json; from pathlib import Path; import time; import numpy as np; from algos.p5_experiment import seed_all, write_json, make_directory; from algos.p5_metrics import PhysicalObserver, audit_physical; from algos.p4_data import sha_file; from algos.journal_io import journal_digest_size, journal_path; from algos.system_baselines import PPOAgent, PPONumericalError, FCFSController, require_mixed_adapter; from core.runtime import wait_for_observation; from Env import Env; from reward_logging import RewardRecorder, reward_components; from training_progress import TrainingProgress; from p5_worker import env_config; from experiment_plan import protocol_hash; from summarize_experiments import audit_result; from tensorboard_live import ScalarWriter; from experiment_plan import protocol_hash; from experiment_plan import protocol_hash; import torch; from tensorboard_live import log_episode, log_reward; import torch

## scripts/format_chapter_docx.py
Set A4 and 20 mm margins on a Pandoc-generated chapter DOCX.

Usage: python scripts/format_chapter_docx.py path/to/chapter.docx
Uses only the Python standard library; does not change text or equations.
定义：main@18
依赖：from pathlib import Path; from io import BytesIO; import sys; import tempfile; import xml.etree.ElementTree as ET; from zipfile import ZipFile

## scripts/summarize_experiments.py
Audit and summarize only the complete original seven-method matrix.
定义：read@21, describe@25, audit_result@32, summarize@78, main@143
依赖：import argparse; import json; import math; from pathlib import Path; import sys; import numpy as np; from algos.experiment_scope import ALL_VARIANTS, LEARNING_VARIANTS, RISK_VARIANTS; from algos.p4_data import sha_file; from algos.p5_metrics import audit_physical; from algos.journal_io import journal_digest_size, journal_path; from experiment_plan import verify_plan; from run_experiments import jobs_for; from algos.p5_experiment import write_json; from experiment_plan import protocol_hash

## scripts/export_test_curves.py
Export audited frozen-test cumulative curves; no smoothing or fitting.
定义：export@14
依赖：import argparse; import csv; import json; from pathlib import Path; import sys; from algos.p5_metrics import PhysicalMetrics, audit_physical; from algos.journal_io import open_journal, journal_digest_size

## scripts/verify_plan.py
Static checks for the original seven-experiment design.

This script checks references/ when the local snapshot is present and checks
that output/ is absent. It writes only the report under plan/.
It does not execute SUMO, train a model, or establish performance claims.
定义：check@21, read@25, digest@29, section_34@33
依赖：from pathlib import Path; import hashlib; import json; import re; import argparse; import sys; from algos.experiment_scope import validate_protocol, ALL_VARIANTS

## scripts/experiment_plan.py
Freeze the current protocol, source and shared scenarios for seven experiments.
定义：protocol_hash@9, build_plan@13, verify_plan@29, mixed_readiness@46
依赖：import hashlib; import json; from pathlib import Path; from accept_p5 import scenarios_at; from algos.p4_data import sha_file; from algos.experiment_scope import validate_protocol; from algos.p4_data import sha_file; from algos.experiment_scope import validate_protocol; from algos.system_baselines import require_mixed_adapter

## scripts/collect_p4.py
Collect real P4 outcomes using frozen P3 actor/risk weights; never train P5.
定义：collect@23
依赖：import argparse; import json; from pathlib import Path; import random; import shutil; import sys; import numpy as np; import torch; from Env import Env; from algos.horizon_risk import HorizonRiskBuffer; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime; from algos.p4_data import sha_file; from core.runtime import wait_for_observation; from sac.utils import Actor

## scripts/audit_p5.py
Fail-closed P5 evidence audit and training-seed paired aggregation.
定义：require@19, within@24, system_references@30, audit@69
依赖：import argparse; import hashlib; import json; from pathlib import Path; import sys; import tarfile; import numpy as np; from algos.p5_experiment import paired_summary, corpus_fingerprint; from algos.p4_data import sha_file, score_metrics, fit_calibration, apply_calibration; from algos.p5_metrics import audit_physical; from accept_p5 import protocol_hash, validate_protocol, read, common_corpus; from p5_storage import relocated; from p5_scope import projected, included_job, canonical_runtime; from p5_reuse import verify_reuse; from algos.p5_experiment import write_json; from algos.journal_io import open_journal; from algos.journal_io import journal_digest_size

## scripts/plot_run_metrics.py
Plot source-aligned training and audited frozen-test logs separately.

No smoothing affects exported values; missing risk losses remain missing.
定义：read@22, write_csv@26, training@34, risk_loss_epochs@53, series_color@90, render@102, plot@133, main@188
依赖：import argparse; from bisect import bisect_left; import csv; import hashlib; import json; from pathlib import Path; import sys; import numpy as np; from algos.p4_data import sha_file; from algos.p5_metrics import audit_physical; from export_test_curves import export; import matplotlib; from matplotlib import pyplot as plt

## scripts/verify_p01234.py
Read-only P0-P4 re-audit and P5 entry check; never implements P5.

Default: current auxiliary tests, static protection, historical execution proof.
--target: require locked Linux/RTX4090, no skipped tests, then re-read all server
P4 raw streams with the strengthened integrity audit. No new training or SUMO
trajectory is run. Old logs, data, checkpoints and acceptance records are read
only; each invocation writes to a new review directory.
定义：read@38, require@42, digest@47, checked_history@58, local_saved_path@76, semantic_body@84, structural_proof@105, historical_proof@212, main@341, command@355
依赖：import argparse; import ast; from datetime import datetime, timezone; import hashlib; import json; import os; from pathlib import Path; import pickletools; import gzip; import tarfile; import zipfile; import subprocess; import sys; import xml.etree.ElementTree as ET; from accept_p012 import ROOT, collect_environment, source_manifest, write_json; from algos.horizon_risk import PROTOCOL; from algos.p4_data import audit_datasets; from p5_storage import relocated as relocate_path

## scripts/tensorboard_live.py
Mirror existing training JSON logs into TensorBoard without restarting SAC.
定义：ScalarWriter@11, log_training@30, log_episode@52, log_reward@62, LogMirror@76, main@149, __init__@13, add_scalar@17, flush@23, close@26, __init__@77, _read_training@87, poll@103
依赖：import argparse; from datetime import datetime, timezone; import json; import math; from numbers import Real; from pathlib import Path; import time; from tensorboard.summary.writer.event_file_writer import EventFileWriter; from tensorboard.compat.proto.event_pb2 import Event; from tensorboard.compat.proto.summary_pb2 import Summary

## src/sac_rwb/Env.py
（无模块说明）
定义：Env@27, __init__@28, n_obs@105, n_action@110, env_step@115, _print_debug@118, init_env@123, get_avg_wait_time@204, get_queue_len@216, rotated_keywords_order@226, change_conflict_mechanism_type@262, change_veh_route@269, change_rl_prob@273, change_default_spawn_rl_prob@289, change_spawn_rl_prob@292, conflict_predetection@295, virtual_id_assign@325, convert_virtual_id_to_real_id@338, risk_history_context@341, previous_waiting_times@346, terminate_veh@350, need_to_control@354, get_distance_to_intersection@360, norm_value@363, reward_compute@369, _traffic_light_program_update@396, compute_max_len_of_control_queue@400, _compute_total_num_control_queue@407, _update_obs@413, _check_and_manage_deadlock@510, step_once@583, step@970, reset@978, close@1010, check_obs_constraint@1015
依赖：from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor; from core.physical_reward import physical_reward

## src/sac_rwb/algos/p5_experiment.py
Shared P5 risk fitting, common-corpus evaluation and paired summaries.
定义：seed_all@16, write_json@26, make_directory@31, corpus_fingerprint@42, load_corpus@54, balanced_update@74, predict@91, benchmark@101, fit_offline@129, paired_summary@165
依赖：import hashlib; import json; import random; import time; from pathlib import Path; import numpy as np; import torch; from algos.p4_data import read_dataset, sha_file, score_metrics, fit_calibration, apply_calibration; from algos.online_risk import synchronize; from algos.p5_models import create_p5_predictor; from algos.journal_io import journal_digest_size

## src/sac_rwb/algos/experiment_scope.py
The seven experiments explicitly requested in chapter 3.4.
定义：validate_fresh_protocol@11, validate_protocol@41
依赖：

## src/sac_rwb/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## src/sac_rwb/core/output_storage.py
Compress an enabled legacy SUMO dump without changing simulation options.
定义：compressed_dump_options@6
依赖：from pathlib import Path; import xml.etree.ElementTree as ET

## src/sac_rwb/core/physical_reward.py
Shared v3 base reward, independent of the choice of risk architecture.
定义：physical_reward@3
依赖：

## src/sac_rwb/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## src/sac_rwb/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## src/sac_rwb/core/__init__.py
（无模块说明）
定义：
依赖：

## src/sac_rwb/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@88, reset_sumo@112, step@119, get_sim_info@122, bk_tl@126, disable_all_trafficlight@132, restore_trafficlight@146, set_veh_route@154, set_tau@158, set_max_speed_all@161, get_vehicle_edge@164, get_veh_waiting_time@167, get_average_wait_time@170, get_last_step_vehicle_ids@173, accl_control@176, set_color@179, set_veh_mode@182, remove_veh@185, close@192
依赖：import inspect; import sumolib; import traci; import traci.constants as T; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy; from core.output_storage import compressed_dump_options

## src/sac_rwb/core/utils.py
（无模块说明）
定义：rank_of_first@28, dict_tolist@36, map_parser@47, detect_all_junctions@186
依赖：import xml.etree.ElementTree as ElementTree; from lxml import etree

## src/sac_rwb/core/monitor.py
（无模块说明）
定义：DataMonitor@5, __init__@6, clear_data@11, conduct_traj_recorder@15, conduct_data_recorder@24, step@52, _ensure_capacity@85, evaluate@98, eval_traffic_flow@113, save_to_pickle@122, get_data@130
依赖：import numpy as np; import pickle

## src/sac_rwb/algos/horizon_risk.py
P4 real-outcome supervision, reusing the P1 padded histories and sampler.
定义：route_hash@28, HorizonRiskBuffer@34, __init__@41, set_vehicle_route@67, start_episode@70, add@75, record_scores@96, confirm_action@102, update_data@111, _write@115, observe@130, clear_pending@177, close@187
依赖：from collections import defaultdict; import hashlib; import json; from pathlib import Path; import numpy as np; from algos.transformer_risk_model import RiskExperienceBuffer; from algos.journal_io import JournalWriter

## src/sac_rwb/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## src/sac_rwb/algos/main_risk.py
Historical main-v3 model, plus common risk-buffer/loss training utilities.

The current original-v1 model is defined in original_models.py.
定义：NaturalWindowBuffer@15, MainRiskPredictor@47, risk_weight@79, risk_reward_signal@84, prior_weighted_update@97, __init__@17, _write@21, prevalence@28, sample@31, __init__@49, encode_fields@69
依赖：import torch; from torch import nn; import numpy as np; from collections import deque; import random; from algos.online_risk import OnlineSpatioTemporalRiskPredictor; from algos.horizon_risk import HorizonRiskBuffer

## src/sac_rwb/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## src/sac_rwb/algos/risk_optimization.py
Versioned risk training repair; does not alter traffic evaluation or SAC.

Balanced scores are discriminative scores under a 50:50 sampling distribution,
not calibrated natural collision probabilities. Historical real labels remain
eligible after leaving the recent natural-prevalence window.
定义：RetainedRiskBuffer@20, centered_risk_signal@49, isolated_balanced_update@56, __init__@21, sampling_status@25, sample@33
依赖：import math; import random; import numpy as np; import torch; from torch.nn import functional as F; from algos.main_risk import NaturalWindowBuffer

## src/sac_rwb/algos/original_models.py
New spatiotemporal model and source-aligned paper ablations.
定义：OriginalRiskPredictor@8, __init__@9, encode_fields@40, encode_spatial@49, readout@54
依赖：import torch; from torch import nn; from algos.online_risk import OnlineSpatioTemporalRiskPredictor

## src/sac_rwb/train_sac.py
Historical P0-P4 training entry; current experiments use scripts/run_candidate.py.
定义：main@65
依赖：from sac.utils import str2bool; from datetime import datetime; from sac.SAC import SAC_countinuous; import os; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from pathlib import Path; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime; from algos.horizon_risk import HorizonRiskBuffer; import hashlib

## src/sac_rwb/test_sac.py
Historical P0-P4 evaluation; current experiments use scripts/p5_worker.py evaluate.
定义：main@46
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## src/sac_rwb/algos/mixed_author/protocol.py
Portable, append-only comparison plans. No heavy imports or simulator startup.
定义：sha@14, read@22, atomic_json@26, canonical_hash@35, sources@39, protected_output@44, baseline_inventory@51, prepare@88, verify@144
依赖：import hashlib; import json; from pathlib import Path; import shutil; import xml.etree.ElementTree as ET

## src/sac_rwb/algos/mixed_author/controller.py
Source flexible mechanism, not the separate control_agent.py scheduler.
定义：conflict@10, soft_deceleration@24, command@30
依赖：import math

## src/sac_rwb/algos/mixed_author/__init__.py
Wang et al. author-code adaptation; no simulator is started on import.
定义：
依赖：

## src/sac_rwb/algos/mixed_author/reward.py
Author reward, independent of physical-progress-v4 evaluation reward.
定义：author_reward@4
依赖：

## src/sac_rwb/algos/mixed_author/env_adapter.py
Wrap the shared physical Env without changing its queues or collision fields.
定义：MixedEnvironment@7, create_environment@76, __init__@8, observations@15, reset@33, step@37
依赖：from algos.mixed_author.observation import AuthorSnapshot; from algos.mixed_author.controller import conflict, command; from algos.mixed_author.reward import author_reward; from Env import Env

## src/sac_rwb/algos/mixed_author/observation.py
Author Env.py: 100m RV queues, floor-indexed occupancy and ego rotation.

Public 30m metrics and shared Env observations are deliberately not modified.
定义：rotated_order@12, AuthorSnapshot@18, __init__@19, capture@24, encode@52, largest_wait_direction@63
依赖：import numpy as np

## src/sac_rwb/algos/mixed_author/adapter.py
Train/frozen evaluation entry points for the reviewed author-code adapter.
定义：working_directory@16, seed_all@26, rng_state@37, restore_rng@43, save_checkpoint@52, load_checkpoint@61, epoch_directory@67, metadata@78, MixedAdapter@87, create_adapter@294, __init__@88, train@93, evaluate@215
依赖：from contextlib import contextmanager; import json; import os; from pathlib import Path; import pickle; import random; import time; import numpy as np; from algos.mixed_author.protocol import atomic_json, canonical_hash, sha; import torch; import torch; import torch; from algos.mixed_author.learner import AuthorLearner; from algos.mixed_author.env_adapter import create_environment; from algos.p5_metrics import PhysicalObserver, audit_physical; from algos.journal_io import JournalWriter; from tensorboard_live import ScalarWriter; from training_progress import TrainingProgress; from algos.mixed_author.learner import AuthorLearner; from algos.mixed_author.env_adapter import create_environment; from algos.p5_metrics import PhysicalObserver, audit_physical; from algos.journal_io import JournalWriter, journal_digest_size, journal_path; from tensorboard_live import ScalarWriter, log_episode; from algos.p5_metrics import PhysicalMetrics; from algos.journal_io import open_journal

## src/sac_rwb/algos/mixed_author/learner.py
Use the author's RLlib 2.5 DQN policy/loss/replay, not a replacement DQN.

Sampling is owned by our runner: one shared nonempty vehicle batch per decision.
One replay minibatch per collected decision after warmup is explicitly frozen;
there are no parallel SUMO workers or uncounted Algorithm.train() overshoots.
定义：effective_config@11, AuthorLearner@35, __init__@36, actions@54, record@61, update@78, state@99, restore@106, epsilon@118
依赖：import copy; import numpy as np; import ray; from ray.rllib.algorithms.dqn import DQNConfig; import gymnasium as gym; import torch; from ray.rllib.algorithms.dqn import DQNTorchPolicy; from ray.rllib.utils.replay_buffers.multi_agent_prioritized_replay_buffer import MultiAgentPrioritizedReplayBuffer; from ray.rllib.policy.sample_batch import SampleBatch, MultiAgentBatch; from ray.rllib.utils.numpy import convert_to_numpy

## src/sac_rwb/algos/p5_metrics.py
Physical exposure and pair-event metrics, separate from legacy conflict_rate.
定义：PhysicalMetrics@9, PhysicalObserver@92, audit_physical@119, __init__@10, add@21, summary@62, __init__@93, step@97, close@115
依赖：import json; import math; from pathlib import Path; from algos.journal_io import JournalWriter, open_journal

## src/sac_rwb/algos/journal_io.py
Lossless streaming journals with transparent legacy JSONL compatibility.
定义：is_lfs_pointer@10, unmaterialized_journals@19, journal_path@25, open_journal@37, journal_digest_size@51, JournalWriter@60, __init__@61, write@80, flush@86, close@89, metadata@95
依赖：from contextlib import contextmanager; import gzip; import hashlib; import lzma; import os; from pathlib import Path

## src/sac_rwb/algos/p5_models.py
Versioned risk factory. original-v1 selects only the four original SAC groups.

The default and explicit older versions serve historical checkpoint readers.
定义：AblationPredictor@15, NoRiskPredictor@25, create_p5_predictor@35, __init__@16, __init__@27, forward@31
依赖：import torch; from torch import nn; from algos.online_risk import create_risk_predictor, OnlineSpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer; from algos.original_models import OriginalRiskPredictor; from algos.main_risk import MainRiskPredictor

## src/sac_rwb/algos/joint_risk.py
Prior-aware shaping and delayed prequential diagnostics; no test fitting.
定义：prior_probability@8, JointRiskBuffer@15, __init__@16, prevalence@23, smoothed_prior@27, record_scores@30, _accumulate@37, _write@44, sample@57, diagnostics@77
依赖：from collections import deque; import math; import numpy as np; from algos.risk_optimization import RetainedRiskBuffer

## src/sac_rwb/algos/system_baselines.py
Only the three system references required by the original experiment design.

PPO is a shared continuous policy. FCFS uses the SUMO network's actual request
foes. Wang et al.'s Rainbow DQN is deliberately an explicit author adapter:
there is no substitute rule or discrete PPO silently called the published method.
定义：PPONumericalError@22, _PPOKLStop@26, PPOAgent@31, NetworkConflicts@314, FCFSController@472, require_mixed_adapter@526, __init__@27, __init__@39, parameter_count@81, _states@84, _distribution@90, _log_prob@95, _latent_log_prob@102, sample_actions@107, select_action@117, record@120, _advantages@150, _policy_loss@163, _clip_gradients@179, _optimize_minibatch@199, failure_evidence@230, update@253, save@300, load@304, __init__@317, vehicle_movement@387, conflicts@449, occupied_movements@458, __init__@475, reset@479, observe@482, actions@501
依赖：import hashlib; import importlib.util; import math; from pathlib import Path; import xml.etree.ElementTree as ET; import numpy as np; import torch; from torch import nn; from torch.nn import functional as F; from traci.exceptions import TraCIException

## src/sac_rwb/algos/p4_data.py
P4 scenario separation, immutable datasets and independent score audits.
定义：sha_file@18, create_scenarios@29, _read_jsonl@94, read_dataset@108, score_metrics@204, apply_calibration@242, fit_calibration@248, write_reliability@277, audit_datasets@308, edges_for@45, objective@257
依赖：import hashlib; import json; from pathlib import Path; import xml.etree.ElementTree as ET; import numpy as np; from algos.horizon_risk import PROTOCOL, route_hash; from algos.journal_io import open_journal, journal_digest_size

## src/sac_rwb/algos/__init__.py
（无模块说明）
定义：
依赖：

## src/sac_rwb/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## src/sac_rwb/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@113
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## src/sac_rwb/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@124, __init__@9, select_action@39, train@47, save@111, load@118, __init__@125, add@137, sample@148
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os; from sac.disk_replay import DiskReplayBuffer

## src/sac_rwb/sac/__init__.py
（无模块说明）
定义：
依赖：

## src/sac_rwb/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, str2bool@70, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## src/sac_rwb/sac/disk_replay.py
Disk-mapped replay with the original capacity, precision and sampling RNG.
定义：DiskReplayBuffer@7, __init__@8, add@28, sample@36, close@45
依赖：from pathlib import Path; import numpy as np; import torch

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@22, PositionalEncoding@136, TransformerRiskPredictor@166, __init__@23, add@29, clear_pending@48, pad_sequence@53, update_data@67, sample@96, __len__@118, get_sequence@121, __init__@137, forward@150, __init__@167, _create_attention_bias@197, forward@217, save_model@256, load_model@260
依赖：import torch; import torch.nn as nn; import torch.nn.functional as F; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import torch; import torch.nn as nn; import collections

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/train_sac.py
（无模块说明）
定义：main@50
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/Env.py
（无模块说明）
定义：Env@29, __init__@30, n_obs@105, n_action@110, env_step@115, _print_debug@118, init_env@123, get_avg_wait_time@204, get_queue_len@216, rotated_keywords_order@226, change_conflict_mechanism_type@262, change_veh_route@269, change_rl_prob@273, change_default_spawn_rl_prob@289, change_spawn_rl_prob@292, conflict_predetection@295, virtual_id_assign@325, convert_virtual_id_to_real_id@338, terminate_veh@341, need_to_control@345, get_distance_to_intersection@351, norm_value@354, reward_compute@360, _traffic_light_program_update@387, compute_max_len_of_control_queue@391, _compute_total_num_control_queue@398, _update_obs@404, _check_and_manage_deadlock@496, step_once@569, step@853, reset@861, close@893, check_obs_constraint@898
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from gym.spaces import Discrete; from core.monitor import DataMonitor

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@21, PositionalEncoding@124, TransformerRiskPredictor@154, __init__@22, add@28, update_data@38, sample@83, __len__@102, get_sequence@105, __init__@125, forward@138, __init__@155, _create_attention_bias@183, forward@203, train_model@240, save_model@306, load_model@310
依赖：import torch; import torch.nn as nn; import torch.nn.functional as F; import numpy as np; import random; import math; import torch; import torch.nn as nn; import collections

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/train_sac.py
（无模块说明）
定义：main@44
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import argparse; import torch; from Env import Env; import numpy as np; import time; from torch.utils.tensorboard import SummaryWriter; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/test_sac.py
（无模块说明）
定义：main@56
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import gymnasium as gym; import os, shutil; import argparse; import torch; import random; from Env import Env; import numpy as np; import time; from core.runtime import wait_for_observation; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@42, setup_sub@46, val_to_str@61, generate_sumo@64, start_sumo@86, reset_sumo@107, step@114, get_sim_info@117, bk_tl@121, disable_all_trafficlight@127, restore_trafficlight@141, set_safety_junction@149, set_veh_route@152, set_tau@156, set_max_speed_all@159, get_vehicle_edge@162, get_veh_waiting_time@165, get_average_wait_time@168, get_last_step_vehicle_ids@171, accl_control@174, set_color@177, set_veh_mode@180, remove_veh@183, close@190
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/custom_logger.py
Example of using RLlib's debug callbacks.

Here we use callbacks to track the average CartPole pole angle magnitude as a
custom metric.
定义：CustomLoggerCallback@20, on_episode_start@21, on_episode_step@34, on_episode_end@51
依赖：from typing import Dict; import argparse; import numpy as np; import ray; from ray import tune; from ray.rllib.env import BaseEnv; from ray.rllib.policy import Policy; from ray.rllib.policy.sample_batch import SampleBatch; from ray.rllib.evaluation import MultiAgentEpisode, RolloutWorker; from ray.rllib.algorithms.callbacks import DefaultCallbacks

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@52, evaluate@83, eval_traffic_flow@93, save_to_pickle@101, get_data@106
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/test_sac.py
（无模块说明）
定义：main@53
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import gymnasium as gym; import os, shutil; import argparse; import torch; import random; from Env import Env; import numpy as np; import time; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/Env.py
（无模块说明）
定义：Env@29, __init__@30, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@866, reset@874, close@906, check_obs_constraint@911
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from gym.spaces import Discrete; from core.monitor import DataMonitor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@889, reset@897, close@929, check_obs_constraint@934
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@111, __init__@9, select_action@33, train@41, save@98, load@105, __init__@112, add@124, sample@135
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/sac/main.py
（无模块说明）
定义：main@37
依赖：from utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from SAC import SAC_countinuous; import gymnasium as gym; import os, shutil; import argparse; import torch; from torch.utils.tensorboard import SummaryWriter

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p0/work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@108, step@115, get_sim_info@118, bk_tl@122, disable_all_trafficlight@128, restore_trafficlight@142, set_safety_junction@150, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261120T112031917855Z/m1-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@21, PositionalEncoding@135, TransformerRiskPredictor@165, __init__@22, add@28, clear_pending@47, pad_sequence@52, update_data@66, sample@95, __len__@117, get_sequence@120, __init__@136, forward@149, __init__@166, _create_attention_bias@196, forward@216, train_model@255, save_model@324, load_model@328
依赖：import torch; import torch.nn as nn; import torch.nn.functional as F; import numpy as np; import random; import math; import torch; import torch.nn as nn; import collections

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/train_sac.py
（无模块说明）
定义：main@49
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/p4_data.py
P4 scenario separation, immutable datasets and independent score audits.
定义：sha_file@17, create_scenarios@21, read_dataset@86, score_metrics@155, apply_calibration@193, fit_calibration@199, write_reliability@228, audit_datasets@259, edges_for@37, objective@208
依赖：import hashlib; import json; from pathlib import Path; import xml.etree.ElementTree as ET; import numpy as np; from algos.horizon_risk import PROTOCOL, route_hash

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@113
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/horizon_risk.py
P4 real-outcome supervision, reusing the P1 padded histories and sampler.
定义：route_hash@27, HorizonRiskBuffer@33, __init__@40, set_vehicle_route@65, start_episode@68, add@73, record_scores@94, confirm_action@100, update_data@109, _write@113, observe@126, clear_pending@173, close@183
依赖：from collections import defaultdict; import hashlib; import json; from pathlib import Path; import numpy as np; from algos.transformer_risk_model import RiskExperienceBuffer

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/train_sac.py
（无模块说明）
定义：main@58
依赖：from sac.utils import str2bool; from datetime import datetime; from sac.SAC import SAC_countinuous; import os; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from pathlib import Path; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime; from algos.horizon_risk import HorizonRiskBuffer; import hashlib

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/test_sac.py
（无模块说明）
定义：main@56
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import gymnasium as gym; import os, shutil; import argparse; import torch; import random; from Env import Env; import numpy as np; import time; from core.runtime import wait_for_observation; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/Env.py
（无模块说明）
定义：Env@29, __init__@30, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@866, reset@874, close@906, check_obs_constraint@911
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from gym.spaces import Discrete; from core.monitor import DataMonitor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@22, PositionalEncoding@136, TransformerRiskPredictor@166, __init__@23, add@29, clear_pending@48, pad_sequence@53, update_data@67, sample@96, __len__@118, get_sequence@121, __init__@137, forward@150, __init__@167, _create_attention_bias@197, forward@217, save_model@256, load_model@260
依赖：import torch; import torch.nn as nn; import torch.nn.functional as F; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import torch; import torch.nn as nn; import collections

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/train_sac.py
（无模块说明）
定义：main@50
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/train_sac.py
（无模块说明）
定义：main@50
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/m1-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, str2bool@70, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@108, step@115, get_sim_info@118, bk_tl@122, disable_all_trafficlight@128, restore_trafficlight@142, set_safety_junction@150, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/acceptance/20261120T104147769112Z/p1-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@879, reset@887, close@919, check_obs_constraint@924
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/test_sac.py
（无模块说明）
定义：main@56
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import gymnasium as gym; import os, shutil; import argparse; import torch; import random; from Env import Env; import numpy as np; import time; from core.runtime import wait_for_observation; from algos.transformer_risk_model import TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_safety_junction@153, set_veh_route@156, set_tau@160, set_max_speed_all@163, get_vehicle_edge@166, get_veh_waiting_time@169, get_average_wait_time@172, get_last_step_vehicle_ids@175, accl_control@178, set_color@181, set_veh_mode@184, remove_veh@187, close@194
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/Env.py
（无模块说明）
定义：Env@29, __init__@30, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@866, reset@874, close@906, check_obs_constraint@911
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from gym.spaces import Discrete; from core.monitor import DataMonitor

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/train_sac.py
（无模块说明）
定义：main@50
依赖：from sac.utils import str2bool, evaluate_policy, Action_adapter, Action_adapter_reverse, Reward_adapter; from datetime import datetime; from sac.SAC import SAC_countinuous; import os, shutil; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/m1-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@108, step@115, get_sim_info@118, bk_tl@122, disable_all_trafficlight@128, restore_trafficlight@142, set_safety_junction@150, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261120T112031917855Z/b0-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, Reward_adapter@71, Action_adapter@86, Action_adapter_reverse@90, evaluate_policy@95, str2bool@112, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@879, reset@887, close@919, check_obs_constraint@924
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/p4_data.py
P4 scenario separation, immutable datasets and independent score audits.
定义：sha_file@17, create_scenarios@21, read_dataset@86, score_metrics@155, apply_calibration@193, fit_calibration@199, write_reliability@228, audit_datasets@259, edges_for@37, objective@208
依赖：import hashlib; import json; from pathlib import Path; import xml.etree.ElementTree as ET; import numpy as np; from algos.horizon_risk import PROTOCOL, route_hash

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@113
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/horizon_risk.py
P4 real-outcome supervision, reusing the P1 padded histories and sampler.
定义：route_hash@27, HorizonRiskBuffer@33, __init__@40, set_vehicle_route@65, start_episode@68, add@73, record_scores@94, confirm_action@100, update_data@109, _write@113, observe@126, clear_pending@173, close@183
依赖：from collections import defaultdict; import hashlib; import json; from pathlib import Path; import numpy as np; from algos.transformer_risk_model import RiskExperienceBuffer

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/train_sac.py
（无模块说明）
定义：main@58
依赖：from sac.utils import str2bool; from datetime import datetime; from sac.SAC import SAC_countinuous; import os; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from pathlib import Path; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime; from algos.horizon_risk import HorizonRiskBuffer; import hashlib

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/control_agent.py
（无模块说明）
定义：control_agent@3, __init__@4, reset_acts@13, reset@26, set_yellow@30, step@34, get_result@82
依赖：import numpy as np; import copy

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_safety_junction@153, set_veh_route@156, set_tau@160, set_max_speed_all@163, get_vehicle_edge@166, get_veh_waiting_time@169, get_average_wait_time@172, get_last_step_vehicle_ids@175, accl_control@178, set_color@181, set_veh_mode@184, remove_veh@187, close@194
依赖：import subprocess, inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261120T132252406987Z/b0-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, str2bool@70, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@889, reset@897, close@929, check_obs_constraint@934
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p4/runs/20261121T115438612730Z/b0-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@879, reset@887, close@919, check_obs_constraint@924
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/train_sac.py
（无模块说明）
定义：main@53
依赖：from sac.utils import str2bool; from datetime import datetime; from sac.SAC import SAC_countinuous; import os; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/algos/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/algos/spatiotemporal_risk_model.py
Nine-token spatial and temporal risk predictor for the P2 architecture.
定义：SpatioTemporalRiskPredictor@9, __init__@23, _check_inputs@82, split_fields@104, encode_fields@115, encode_spatial@124, encode_temporal@129, readout@146, forward@155, save_model@162, load_model@165
依赖：import math; import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/algos/online_risk.py
P3 adapters: shared terminal buffer, batch scoring and latency accounting.
定义：OnlineSpatioTemporalRiskPredictor@14, create_risk_predictor@28, synchronize@45, OnlineRiskRuntime@50, __init__@21, __init__@53, score@63, summary@109
依赖：from collections import deque; import time; import numpy as np; import torch; from algos.risk_training import RiskTrainingMixin; from algos.spatiotemporal_risk_model import SpatioTemporalRiskPredictor; from algos.transformer_risk_model import RiskExperienceBuffer, TransformerRiskPredictor

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/algos/transformer_risk_model.py
（无模块说明）
定义：RiskExperienceBuffer@18, PositionalEncoding@132, TransformerRiskPredictor@162, __init__@19, add@25, clear_pending@44, pad_sequence@49, update_data@63, sample@92, __len__@114, get_sequence@117, __init__@133, forward@146, __init__@163, _create_attention_bias@193, forward@213, save_model@241, load_model@245
依赖：import torch; import torch.nn as nn; import numpy as np; import random; import math; from algos.risk_training import RiskTrainingMixin; import collections

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/algos/risk_training.py
Shared legacy BCE training schedule for w/o spatial interaction and the online P3 adapter.
定义：RiskTrainingMixin@7, train_model@8
依赖：import torch; from torch import nn

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/train_sac.py
（无模块说明）
定义：main@53
依赖：from sac.utils import str2bool; from datetime import datetime; from sac.SAC import SAC_countinuous; import os; import random; import argparse; import torch; from Env import Env; import numpy as np; import time; import json; from core.runtime import wait_for_observation, reserve_run; from torch.utils.tensorboard import SummaryWriter; from algos.online_risk import create_risk_predictor, OnlineRiskRuntime

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/m1-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, str2bool@70, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/test_sac.py
（无模块说明）
定义：main@45
依赖：from sac.utils import str2bool; from sac.SAC import SAC_countinuous; import argparse; import torch; import random; from Env import Env; import numpy as np; from core.runtime import wait_for_observation

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/sac/SAC.py
（无模块说明）
定义：SAC_countinuous@8, ReplayBuffer@113, __init__@9, select_action@33, train@41, save@100, load@107, __init__@114, add@126, sample@137
依赖：from sac.utils import Actor, Double_Q_Critic; import torch.nn.functional as F; import numpy as np; import torch; import copy; import os

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/sac/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/sac/utils.py
（无模块说明）
定义：build_net@8, Actor@17, Double_Q_Critic@55, str2bool@70, __init__@18, forward@29, __init__@56, forward@64
依赖：import torch; import argparse; import numpy as np; import torch.nn as nn; import torch.nn.functional as F; from torch.distributions import Normal

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/Env.py
（无模块说明）
定义：Env@28, __init__@29, n_obs@106, n_action@111, env_step@116, _print_debug@119, init_env@124, get_avg_wait_time@205, get_queue_len@217, rotated_keywords_order@227, change_conflict_mechanism_type@263, change_veh_route@270, change_rl_prob@274, change_default_spawn_rl_prob@290, change_spawn_rl_prob@293, conflict_predetection@296, virtual_id_assign@326, convert_virtual_id_to_real_id@339, risk_history_context@342, previous_waiting_times@347, terminate_veh@351, need_to_control@355, get_distance_to_intersection@361, norm_value@364, reward_compute@370, _traffic_light_program_update@397, compute_max_len_of_control_queue@401, _compute_total_num_control_queue@408, _update_obs@414, _check_and_manage_deadlock@506, step_once@579, step@879, reset@887, close@919, check_obs_constraint@924
依赖：from typing import Set; from core.sumo_interface import SUMO; from core.costomized_data_structures import Vehicle, Container; from core.NetMap import NetMap; from core.utils import rank_of_first; import numpy as np; import gym; import random, math; from gym.spaces.box import Box; from copy import deepcopy; from core.utils import start_edges, end_edges, dict_tolist, UNCONFLICT_SET; from core.monitor import DataMonitor

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/runtime.py
Shared bounded observation wait and collision-free run allocation.
定义：wait_for_observation@6, reserve_run@19
依赖：from pathlib import Path

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/costomized_data_structures.py
（无模块说明）
定义：Dict@7, Namespace@31, Container@66, Entity@70, Vehicle@81, JunctionQueue@106, Queue@123, __add__@8, merge@11, filter@17, map@25, __init__@32, var@35, unvar@46, setdefaults@51, __getattr__@56, __setattr__@62, __iter__@67, __hash__@71, __str__@74, __repr__@77, leader@82, leaders@88, follower@94, followers@100, __init__@107, update_all@113, get_density_obs@117, __init__@124, update_queue@132, get_queue_len@139, fleet_density@142
依赖：from collections import OrderedDict, defaultdict, Counter; import sys; import numpy as np; from core.utils import DIR_KEYWORDS

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/NetMap.py
（无模块说明）
定义：NetMap@7, __init__@8, _keyword_check@22, _add_recurse_intersection_edge@40, _compute_recursion_incoming@81, detect_threeleg_intersection@98, _allow_car@106, _compute_turning_map@111, get_facing_intersection@276, qurey_edge_direction@286, qurey_inner_edge_direction@303, query_turning@318, check_veh_location_to_control@326, get_veh_moving_direction@332, get_distance_to_intersection@349, junction_pos@357, edge_length@360, get_edge_veh_lanes@367, prev_edge@377, next_edge@396, query_turning@43, identify_lanedir@112, add_NE_edge@170
依赖：import sys, os; from core.utils import map_parser; from copy import deepcopy; import math

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/__init__.py
（无模块说明）
定义：
依赖：

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/sumo_interface.py
（无模块说明）
定义：SubscribeDef@13, SUMO@28, __init__@14, subscribe@19, get@23, __init__@29, _print_debug@43, setup_sub@47, val_to_str@62, generate_sumo@65, start_sumo@87, reset_sumo@111, step@118, get_sim_info@121, bk_tl@125, disable_all_trafficlight@131, restore_trafficlight@145, set_veh_route@153, set_tau@157, set_max_speed_all@160, get_vehicle_edge@163, get_veh_waiting_time@166, get_average_wait_time@169, get_last_step_vehicle_ids@172, accl_control@175, set_color@178, set_veh_mode@181, remove_veh@184, close@191
依赖：import inspect; import sumolib; import traci; import traci.constants as T; from traci.exceptions import FatalTraCIError, TraCIException; import os, sys; from core.costomized_data_structures import Namespace; from copy import deepcopy

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/utils.py
（无模块说明）
定义：rank_of_first@29, timer@37, dict_tolist@61, map_parser@72, detect_all_junctions@211, __init__@38, start@42, end@45, report@57
依赖：import time; import xml.etree.ElementTree as ElementTree; from lxml import etree

## plan/source_config_archive/p3/runs/20261121T092656852782Z/b0-work/core/monitor.py
（无模块说明）
定义：DataMonitor@6, __init__@7, clear_data@12, conduct_traj_recorder@16, conduct_data_recorder@25, step@53, _ensure_capacity@86, evaluate@99, eval_traffic_flow@114, save_to_pickle@123, get_data@131
依赖：import numpy as np; import pickle; import math

## plan/source_config_archive/review/m1-optimization-20261203/run_validation.py
Local functional validation only, with existing optional test dependencies.
定义：
依赖：import json, os, sys, unittest; from pathlib import Path; import importlib.util

## plan/source_config_archive/review/m1-optimization-20261203/verify_preservation.py
Read-only preservation, frozen-plan and syntax checks for this task.
定义：sha@7
依赖：from pathlib import Path; import ast, hashlib, json, sys; from experiment_plan import verify_plan
