# Graph Report - xpcsjax  (2026-12-07)

## Corpus Check
- 740 files · ~790,482 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: .npz 2, (none) 1, .bat 1)

## Summary
- 14273 nodes · 34211 edges · 642 communities (455 shown, 187 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 2763 edges (avg confidence: 0.9)
- Token cost: 2,221,470 input · 226,881 output

## Graph Freshness
- Built from commit: `1d52ba6a`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- make_synthetic_two_component
- _build_joint_problem
- jax_backend.py
- fit_heterodyne_stratified_least_squares
- restore_by_mask_jax
- test_heterodyne_constant_mode.py
- test_equal_bounds_scaling.py
- test_heterodyne_memory_adapter.py
- MainWindow
- test_heterodyne_cmaes_warmstart_auto_skip.py
- test_persist.py
- DataQualityController
- load_viz_bundle
- test_heterodyne_fixed_parameters.py
- data/validation.py
- logging
- compute_c2_heterodyne
- test_review_regressions.py
- test_config_debug_null_nonfinite.py
- ParameterInfo
- _normalize_data_to_object
- StratifiedResidualFunction
- test_uninstall_scripts.py
- service/persist.py
- NLSQConfig
- pytest
- models.py
- executors.py
- test_anti_degeneracy_layers.py
- copy
- test_fit_quality_noise_scale.py
- pytest
- get_registry
- Two-Component Config Template
- nlsq/__init__.py
- FitJob
- XPCSDataFilter
- test_observed_row_count.py
- diagonal_correction.py
- run_multistart_nlsq
- test_laminar_streaming_diag.py
- ProjectSidebar
- fit_with_stratified_hybrid_streaming
- preprocessing.py
- test_maintainer_decisions.py
- ConfigTextEditorDialog
- heterodyne_logging.py
- NLSQConfig
- test_pr81_review.py
- XPCSDataLoader
- _save_fit_comparison_only
- heterodyne_adapter.py
- wrapper.py
- test_laminar_streaming_route.py
- validate_xpcs_data
- post_install.py
- cpu.py
- fit_with_out_of_core_accumulation
- ConfigManager
- xpcs_loader.py
- StrategyDecision
- ConfigManager
- AntiDegeneracyController
- test_heterodyne_tied_result_assembly.py
- test_codex_optstrat.py
- PerAngleScaling
- test_fit_input_axes.py
- test_reader_final_drain_recovers_terminal_after_grace
- test_gui_jax_free.py
- xpcsjax/config/__init__.py
- fit_two_component_via_engine
- numpy
- .from_config
- test_debug_audit_2026_08_05.py
- test_heterodyne_multistart.py
- build_workbench
- main_window.py
- system_validator.py
- HierarchicalOptimizer
- test_layer2_chunked_heterodyne.py
- .canonical
- StratifiedResidualFunctionJIT
- test_plots_view.py
- test_hybrid_streaming_whitened.py
- HeterodyneParameterSpace
- compute_g2_scaled
- accumulate_chunks_sequential
- AntiDegeneracyController
- test_codex_cli.py
- npz_cache.py
- test_codex_gui.py
- test_homodyne_engine_preservation.py
- test_cache_source_file_validation.py
- .from_config
- OOCSharedArrays
- _build_param_dict
- test_sigma_label.py
- test_recovery_unknown_covariance.py
- ParameterRegistry
- DataInspectDialog
- A. Fix review
- test_heterodyne_tied_residuals.py
- ShearSensitivityWeighting
- PerAngleScalingPlan
- MemoryStats
- cmaes_wrapper.py
- os
- apply_angle_filtering_for_optimization
- npz_cache.py
- _write_npz_compressed
- resolve_per_angle_mode
- InspectorDock
- TwoComponentModel
- test_plots_view.py
- test_codex_review_fixes.py
- test_shear_weighting.py
- coerce_finite_float
- test_fit_quality.py
- test_result_presenter.py
- load_dataset
- HeterodyneParameterManager
- test_instrument_drafts.py
- test_ftol_and_equal_bounds.py
- test_memory_manager_cache_gating.py
- HomodyneModel
- test_cache_safety.py
- _build_minimal_heterodyne_model_for_fourier
- theme.py
- test_stratified_ls_polish.py
- test_strategy_executors.py
- test_gui_redesign.py
- test_rank_deficient_covariance.py
- Started
- noise_scale.py
- adapter.py
- ValidationResult
- jax_numpy
- test_heterodyne_data_prep.py
- test_runtime_shell.py
- _resolve_parameter_names
- get_adaptive_memory_threshold
- test_heterodyne_budget_stop_routes.py
- test_numeric_conversion_overflow.py
- test_repair_infinite_jax_m8.py
- test_laminar_mode_banners.py
- test_unidentified_uncertainty_marks.py
- PhiResultsGrid
- generate_completion.py
- test_error_recovery.py
- test_loader_performance_engine_cleanup.py
- NLSQWrapper
- fit_queue.py
- xpcsjax/cli/__init__.py
- format_comparison
- test_jax_backend.py
- Path
- test_heterodyne_joint_x_scale.py
- References and Citations Doc
- covariance.py
- os
- fit_with_stratified_hybrid_streaming
- homodyne_model.py
- xpcsjax/cli/__init__.py
- Iteration
- test_wired_layer2_equals_the_full_data_formula
- test_memory_error_not_retried.py
- NLSQResult
- test_heterodyne_tied_ssr_discriminators.py
- classify_option
- sequential.py
- json_serializer
- test_physics_nlsq_degenerate_grid.py
- test_gradient_monitor.py
- fit_nlsq entry point
- get_or_create_fitter
- ndarray
- plots_view.py
- test_memory_manager_logging.py
- test_fit_queue.py
- generate_nlsq_plots
- commands.py
- hybrid_streaming
- test_loader_config_sections_f29_f30.py
- save_nlsq_json_files
- test_cache_q_validation.py
- test_config_jax_free.py
- test_validation_branches.py
- hybrid_streaming
- test_debug_audit_regressions.py
- nlsq/validation.py
- run_fit
- LHS multistart
- Memory-Aware Strategy Routing
- test_no_pickle_loads.py
- hybrid_streaming
- test_post_install.py
- test_hybrid_streaming_retry.py
- test_layer5_gating.py
- hybrid_streaming
- compute_diagonal_overlay_stats
- main.py
- load_xpcs_data
- NLSQ CurveFit (trust-region least squares)
- test_stratified_max_iter_grading.py
- test_large_tier_dropped_chunks.py
- parameter_utils.py
- _cmaes_keep_best_over_seeds
- optimization/test_validation.py
- capture_dropped_chunks
- ._configure_impl
- PhiAngleFilter
- test_layer_gate_wiring.py
- test_artifact_file_modes_m4.py
- agy position — round 2
- test_two_component_observation_counts.py
- test_stratification_chunk_size_settings.py
- test_equal_bounds_direct_calls.py
- ProjectDialogHandler
- select_nlsq_strategy
- ResultBuilder
- quality_controller.py
- numpy
- test_out_of_core_route.py
- _logger_that_raises_on_log
- _laminar_pairing
- FitOverrides
- build_heterodyne_stratified_data
- cmaes
- test_logging.py
- TestChiSquaredZeroSigma
- cmaes
- _resolve_color_limits
- cmaes
- completion.sh
- test_docs_structure.py
- heterodyne_engine_route.py
- test_ooc_review_fixes.py
- test_freeze_safety.py
- nlsq
- ParameterSpace
- test_post_install_fish.py
- cmaes
- read_c2_preview
- test_debug_audit_2026_08_05.py
- json
- AdaptiveRegularizer
- TestTypeBoundary
- maps.py
- test_heterodyne_config_bounds_override.py
- pathlib
- All-modules registry page
- test_homodyne_compute_c2_empty_batch.py
- _Cfg
- load_result_summary
- Bugs
- ResultPresenter
- InputValidator
- ResultValidator
- TestNoScipyLeastSquares
- test_explicit_averaged_mode_parity.py
- viz/conftest.py
- fit_nlsq
- heterodyne_physics_validators.py
- test_run_controller.py
- _direct
- file
- quality_control
- test_lazy_imports.py
- 对外接口
- test_phase5_model_function_modes.py
- model_adapter.PointEvaluator
- physics_validators.py
- quality_control
- instrument_settings.py
- HeterodynePhysicsAdapter
- NLSQStrategy
- Review request: xpcsjax PR #81 (draft)
- test_stratified_ls_averaged_covariance_transform.py
- log_phase
- test_logging_quality_gate.py
- plot_nlsq_fit Baseline Figure (NLSQ Fit Results, 3-panel two-time C2)
- NLSQ Residual Diagnostics Baseline (phi=45deg)
- xpcsjax.cli.plot_dispatch
- xpcsjax.optimization.nlsq.fit_nlsq
- physics.py
- parallel_accumulator.py
- QualityControlStage
- file
- FitQualityConfig
- TestJSONFormatterCircularRef
- TestLogPerformanceNeverRaise
- TestContextFilterOnLogger
- file
- file
- xla_config.bash
- Public API Reference
- test_logging_primitives.py
- test_heterodyne_cmaes_warmstart_success_gate.py
- fit_nlsq
- utils 模块
- test_docs_no_fourier.py
- test_chunked_jacfwd.py
- multistart.py
- simulated.py
- test_debug_audit_2026_07_23_diagonal_skip.py
- plot_simulated_data Baseline (Simulated C2 Two-Time Map at phi=45deg)
- ConfigManager
- xpcsjax.core.HeterodyneModel
- AntiDegeneracyController
- 5-layer anti-degeneracy controller
- Second-order (intensity) correlation function c2
- TestExecuteLayersNLSQConfigHomodyne
- configure_logging
- test_ci_heavy_nodes_parity.py
- TestPropagateInversion
- test_diagnostics_map.py
- generate_nlsq_plots
- Joint global escape keep-better contract
- parse_per_angle_scaling_overrides
- test_prestratified_rows.py
- test_data_package_features.py
- load_config
- _ColorFormatter
- test_no_removed_per_angle_tokens_in_tests_or_package
- test_equal_bounds_large_routes.py
- Architecture Overview
- xpcsjax.cli.config_generator.main
- xpcsjax Project Logo
- test_debug_audit_2026_06_18.py
- heterodyne_scaling_utils.py
- make_model
- _SpyHandler
- Bugs
- configure_cpu_hpc
- DatashaderRenderer
- Decision Record: CPU-only Execution
- make test-smoke
- HomodyneModel
- User Guide Overview
- test_heterodyne_expand_reduced_result.py
- .__init__
- anti_degeneracy
- _RaisingHandler
- compute_c2_heterodyne
- compute_g2_scaled
- xpcsjax.post_install.main
- xpcsjax.cli.xla_config.configure_xla
- xpcsjax.core.models.CombinedModel
- NLSQConfig
- parameter_utils.resolve_optimized_physical_parameters
- Runtime Package API
- configure_logging
- PathValidationError
- compute_diagonal_overlay_stats
- regularization
- Bugs
- per_angle_mode.PerAngleScalingPlan
- test_parallel_accumulator.py
- nlsq
- nlsq
- nlsq
- test_noise_scale.py
- Domain Documentation Guide
- GitHub Issue Tracker Conventions
- Triage Label Mapping
- service.events
- service.persist
- Anti-degeneracy Controller Theory
- Lazy Public API Implementation
- xpcsjax.cli.main.main
- xpcsjax.cli.main.main_xjexp
- xpcsjax.cli.main.main_xjsim
- xpcsjax.core.models.DiffusionModel
- heterodyne_physics_kernel.compute_c2_unified
- xpcsjax.core.physics_factors.PhysicsFactors
- xpcsjax.core.models.PhysicsModelBase
- xpcsjax.core.physics.ValidationResult
- Data API Reference
- heterodyne_stratified_ls.fit_heterodyne_stratified_least_squares
- Contributing Guide
- .parse
- tests/benchmarks shard
- tests/core shard
- tests/heterodyne shard
- tests/property shard
- Examples Index
- Autosummary Module Template
- Theory and Physics Index
- Command-Line Interface
- test_system_validator.py
- test_config_unwrap.py
- .success
- types
- .from_config
- color_scale
- fit_with_stratified_hybrid_streaming_heterodyne
- Decision round: close the 3 remaining open items
- .from_config
- NLSQ Integration Contract
- test_codex_data.py
- Bugs
- Round 1 ledger (Codex claims -> Claude verification)
- _fake_optimizer
- create_ooc_kernels
- get_executor
- shear_weighting.py
- Any
- _validate_loaded_arrays
- test_output_dir_early_validation_m7.py
- test_plot_filename_collisions.py
- test_debug_audit_2026_07_23_negative_correlation_repair.py
- test_heterodyne_results.py
- Changelog Documentation
- test_validation_crash_coverage.py
- calculate_diffusion_coefficient
- ._apply_auto_repair
- datashader_backend.py
- optimization
- optimization
- parallel_accumulator.py
- create_ooc_kernels
- test_heterodyne_parameter_manager_tied.py
- test_completion_parity.py
- export_figures
- device 模块
- test_f3_batch_deadline_scales_with_rounds_of_tasks
- _fit
- test_artifact_file_modes_m4.py
- test_chunked_derivatives_equal_the_full_data_ones
- validate_frame_range
- xpcsjax_laminar_flow.yaml
- estimate_contrast_offset_from_quantiles
- test_covariance_and_info_share_the_parameter_count
- xpcsjax_static_anisotropic.yaml
- Any
- Bugs
- xpcsjax_static_isotropic.yaml
- test_registry_consistency.py
- test_template_keys_are_read.py
- test_fixed_value_outside_its_free_bound_is_returned_unchanged
- ._tighten_gc
- xpcsjax/__init__.py
- device 模块
- Bugs
- <codex|agy> position — round 2
- test_anti_degeneracy_transforms.py
- test_adapter_xdata_cache.py
- Findings
- Installation Guide
- optimization 模块
- experimental_data
- experimental_data
- experimental_data
- experimental_data
- config/test_debug_audit_2026_06_17.py
- test_filtering_utils_f31_f32.py
- _assert_safe_cache_filename
- OptimizationResult
- quality_control
- multi_start
- test_phase5_vector_build.py
- test_streaming_averaged_optimizes_scaling_and_sets_group_variance
- multi_start
- _fit_with_pcov
- optwrap-B3: Sequential fitting crashes after solving with a restricted active-parameter list
- multi_start
- test_chunks_stay_compiled_when_the_caller_disabled_jit
- quality_control
- multi_start
- _NoYAMLError
- test_laminar_no_worse_phase6.py
- yaml
- stub_heterodyne_model
- TestExecuteLayersNLSQConfigHeterodyne
- Closing check: fixes for your PR #81 review
- Maintainer-decision items from the 2026-11-24 review — dispositions
- analyzer_parameters
- test_the_streaming_optimizer_refuses_sigma
- analyzer_parameters
- regularization
- analyzer_parameters
- OOCComputePool
- analyzer_parameters
- xpcsjax_two_component.yaml
- inverse_transform_per_angle_params
- initial_parameters
- stratification
- initial_parameters
- initial_parameters
- GradientCollapseMonitor
- agy closing check of PR #81
- test_unweighted_stratified_data_does_not_materialize_dense_sigma
- test_transforms.py
- regularization
- regularization
- codex position — round 2
- data 模块
- test_config_debug_null_nonfinite.py
- ConfigManager
- Codex closing report
- codex position — round 1
- codex closing check of PR #81
- shear_weighting
- A. Fix review
- fit_nlsq_cmaes
- AnalysisMode
- build_heterodyne_pointwise_model
- AdvancedMemoryManager
- test_results_slices_scaling_first
- Codex review — shard opthet
- 对外接口
- service 模块
- Codex round 3 report
- nlsq_plots.py
- test_aps_u_alloc_guard.py
- Claude + Codex review/debug loop — 2026-11-24
- _validate_xla_mode
- test_result_accessors.py
- tests/conftest.py
- compute_c2_heterodyne
- test_l4_callback_layout.py
- types
- test_nlsq_support_modules.py
- agy position — round 2
- load_and_merge_config
- strategies/__init__.py
- _build_inputs
- test_thread_count_is_divided_across_concurrent_fits
- configure_cpu_hpc
- FitQualityReport
- log_performance
- test_codex_r2.py

## God Nodes (most connected - your core abstractions)
1. `ConfigManager` - 348 edges
2. `NLSQConfig` - 348 edges
3. `make_synthetic_two_component()` - 253 edges
4. `OptimizationResult` - 190 edges
5. `AnalysisMode` - 155 edges
6. `fit_nlsq_multi_phi()` - 154 edges
7. `get_logger()` - 147 edges
8. `fit_nlsq_jax()` - 128 edges
9. `HeterodyneModel` - 118 edges
10. `XPCSDataLoader` - 111 edges

## Surprising Connections (you probably didn't know these)
- `data-B9: The loader ignores the shipped cache enable flag and cache directory` --references--> `ConfigManager`  [INFERRED]
  docs/reviews/2026-11-24-evidence/round1-codex-shards/data.md → xpcsjax/config/manager.py
- `Item 2 — data-B9: `experimental_data.cache_directory` is ignored` --references--> `ConfigManager`  [INFERRED]
  docs/reviews/2026-11-25-evidence/open3_brief.md → xpcsjax/config/manager.py
- `optwrap-B7: Adapter flattening misclassifies shared time axes when the frame count is divisible by the angle count` --references--> `_normalize_data_to_object()`  [INFERRED]
  docs/reviews/2026-11-24-evidence/round1-codex-shards/optwrap.md → xpcsjax/optimization/nlsq/core.py
- `R3-C1: Stateful homodyne plots — The measured-q rebuild adds mandatory frame fields to plotting config` --references--> `HomodyneModel`  [INFERRED]
  docs/reviews/2026-11-24-evidence/round3-codex-report.md → xpcsjax/core/homodyne_model.py
- `core-B4: Distinct time axes can share a cache key and return stale meshgrids` --references--> `TestMeshgridCacheCollision`  [INFERRED]
  docs/reviews/2026-11-24-evidence/round1-codex-shards/core.md → tests/core/test_jax_backend.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Memory routing strategy tiers** — docs_source_advanced_memory_routing_strategy, docs_source_advanced_memory_routing_standard, docs_source_advanced_memory_routing_out_of_core, docs_source_advanced_memory_routing_hybrid_streaming [EXTRACTED 0.90]
- **GUI-Worker Process Isolation** — docs_source_user_guide_gui, xpcsjax_service_events [EXTRACTED 0.95]
- **Four Canonical Analysis Modes** — docs_source_changelog_analysis_mode_deprecation, xpcsjax_config_templates_xpcsjax_laminar_flow_doc, xpcsjax_config_templates_xpcsjax_static_anisotropic_doc, xpcsjax_config_templates_xpcsjax_static_isotropic_doc, xpcsjax_config_templates_xpcsjax_two_component_doc [EXTRACTED 1.00]
- **Anti-Degeneracy 5-Layer Defense System** — concept_anti_degeneracy_controller, concept_per_angle_reparameterization, concept_hierarchical_optimizer_l2, concept_adaptive_regularization_l3, concept_gradient_collapse_monitor_l4, concept_shear_weighting_l5 [EXTRACTED 1.00]
- **Homodyne 5-layer anti-degeneracy defense system** — docs_source_theory_anti_degeneracy_controller, docs_source_theory_anti_degeneracy_perangleplan, docs_source_theory_anti_degeneracy_hierarchicaloptimizer, docs_source_theory_anti_degeneracy_adaptiveregularizer, docs_source_theory_anti_degeneracy_gradientcollapsemonitor, docs_source_theory_anti_degeneracy_shearsensitivityweighting [EXTRACTED 1.00]
- **5-layer Anti-Degeneracy Defense feeding NLSQ CurveFit** — docs_diagrams_fitting_workflow_l1_per_angle_reparam, docs_diagrams_fitting_workflow_l2_hierarchical_opt, docs_diagrams_fitting_workflow_l3_adaptive_cv_reg, docs_diagrams_fitting_workflow_l5_shear_sensitivity_wt, docs_diagrams_fitting_workflow_nlsq_curvefit [EXTRACTED 1.00]
- **Documentation Coverage Enforcement** — docs_adr_0001_automated_structural_doc_coverage_check, tests_test_docs_structure, docs_source_api_index [EXTRACTED 1.00]
- **Five-Layer Anti-Degeneracy Stack** — docs_diagrams_fitting_workflow_l1_per_angle_reparameterization, docs_diagrams_fitting_workflow_l2_hierarchical_optimization, docs_diagrams_fitting_workflow_l3_adaptive_cv_regularization [EXTRACTED 1.00]
- **Global Search Escape Mechanisms Orchestrated by fit_nlsq** — concept_fit_nlsq, concept_cma_es_escape, concept_multistart [EXTRACTED 1.00]
- **Heterodyne joint-fit global escape flow (CMA-ES + multistart)** — docs_source_theory_heterodyne_anti_degeneracy_fit_joint_cmaes_multi_phi, docs_source_theory_heterodyne_anti_degeneracy_fit_joint_multistart, docs_source_theory_heterodyne_anti_degeneracy_fit_with_cmaes, docs_source_theory_heterodyne_anti_degeneracy_run_multistart_nlsq [EXTRACTED 1.00]
- **Memory Routing Strategy Tiers** — docs_diagrams_fitting_workflow_cmaes_escape, docs_diagrams_fitting_workflow_hybrid_streaming, docs_diagrams_fitting_workflow_stratified_ls, docs_diagrams_fitting_workflow_inmemory_engine_route [EXTRACTED 1.00]
- **xpcsjax NLSQ fit pipeline (config to result)** — docs_source_quickstart_configmanager, docs_source_quickstart_select_nlsq_strategy, docs_source_quickstart_antidegeneracycontroller, docs_source_quickstart_curvefit, docs_source_quickstart_optimizationresult [EXTRACTED 1.00]
- **Memory-budget strategy routing (CMA-ES / multistart / hybrid-streaming / stratified-LS / in-memory)** — docs_diagrams_fitting_workflow_select_nlsq_strategy, docs_diagrams_fitting_workflow_cmaes_escape, docs_diagrams_fitting_workflow_hybrid_streaming, docs_diagrams_fitting_workflow_stratified_ls [EXTRACTED 1.00]
- **Lazy-loaded public API surface** — docs_source_api_public_lazy_exports, docs_source_api_public_fit_nlsq, docs_source_api_public_load_xpcs_data, docs_source_api_public_configmanager, docs_source_api_public_homodynemodel, docs_source_api_public_heterodynemodel [EXTRACTED 1.00]
- **v0.1.6 Version Consistency Across Docs and Templates** — docs_source_development_releasing_version_consistency, docs_source_changelog_v016, docs_source_installation_doc, xpcsjax_config_templates_xpcsjax_laminar_flow_doc [EXTRACTED 1.00]
- **Anti-Degeneracy / Per-Angle-Mode Mechanism Family** — docs_source_changelog_anti_degeneracy_controller, xpcsjax_config_templates_xpcsjax_laminar_flow_anti_degeneracy, xpcsjax_config_templates_xpcsjax_static_anisotropic_per_angle_pinned, xpcsjax_config_templates_xpcsjax_two_component_per_angle_mode [INFERRED 0.85]
- **XPCS Theory Chapter Chain** — docs_source_theory_xpcs_basics, docs_source_theory_transport_coefficient, docs_source_theory_homodyne_model, docs_source_theory_heterodyne_model [INFERRED 0.85]

## Communities (642 total, 187 thin omitted)

### Community 0 - "make_synthetic_two_component"
Cohesion: 0.02
Nodes (98): opthet-B13: Sequential reduced chi-squared subtracts the size of the reporting vector, F1: Zero-DOF masked heterodyne joint fits crash in `OptimizationResult.__post_init__` across all three modes, F4: `fit_two_component_via_engine` silently accepts all-zero (and non-positive) uniform weights under `loss="linear"`, solving unweighted, _cfg(), _singular_curve_fit(), test_engine_route_singular_reports_nan_and_flag(), test_fixed_or_tied_slots_do_not_trip_the_placeholder_flag(), test_in_memory_multi_phi_singular_reports_nan_and_flag() (+90 more)

### Community 1 - "_build_joint_problem"
Cohesion: 0.04
Nodes (31): _assert_pure_revert(), _degraded_adapter(), _force_floor_revert(), _individual_cfg(), _revert_cfg(), test_build_floor_fallback_is_x0_for_non_individual_modes(), test_build_floor_fallback_is_x0_for_uniform_scaling(), test_build_floor_fallback_preserves_distinct_per_angle_scaling() (+23 more)

### Community 2 - "jax_backend.py"
Cohesion: 0.07
Nodes (23): agy position — round 1, core-B3, Disagreements with Claude's recommendation, test_diffusion_elementwise_matches_matrix(), test_diffusion_elementwise_no_grid_matches_matrix(), test_nearest_grid_index_clamps_and_rounds(), test_nearest_grid_index_is_exact_on_grid_points(), test_shear_elementwise_matches_matrix() (+15 more)

### Community 3 - "fit_heterodyne_stratified_least_squares"
Cohesion: 0.03
Nodes (53): opthet-B4: Individual-mode regularization produces a non-finite Jacobian at the default seed, _nonlinear_residual(), test_empty_params(), test_matches_for_various_col_block_sizes(), fn(), test_matches_jax_jacfwd_exactly(), test_stratified_ls_scaling_names_match_dedup_phi_count(), test_use_index_based_flows_into_diagnostics() (+45 more)

### Community 4 - "restore_by_mask_jax"
Cohesion: 0.40
Nodes (5): test_restore_by_mask_jax_matches_numpy_and_is_traceable(), traced(), restore_by_mask_jax(), _solver_model_fn(), _stripped_wrapped_residual_fn()

### Community 5 - "test_heterodyne_constant_mode.py"
Cohesion: 0.12
Nodes (11): _b2_config_dict(), _build_minimal_heterodyne_model(), _build_synthetic_c2_stack(), _expected_synthetic_scaling(), _make_synthetic_c2(), test_constant_mode_fit_optimizes_only_physics(), test_constant_mode_recovers_synthetic_truth(), test_individual_aggregate_converts_final_cost_to_ssr() (+3 more)

### Community 6 - "test_equal_bounds_scaling.py"
Cohesion: 0.09
Nodes (33): _assert_held(), _assert_sequential_contrast_held(), _cmaes_backend_fails(), _fit(), _force_route(), _head(), _held_two_component(), _hold() (+25 more)

### Community 7 - "test_heterodyne_memory_adapter.py"
Cohesion: 0.08
Nodes (31): opthet-B6: The single-angle JAX adapter reports convergence after the solver exhausts its budget, _patch_threshold(), test_assess_convergence_no_progress(), test_assess_convergence_nonfinite(), test_assess_convergence_poor_fit(), test_assess_convergence_success(), test_build_tier_list_drops_large_when_disabled(), test_build_tier_list_from_each_start() (+23 more)

### Community 8 - "MainWindow"
Cohesion: 0.03
Nodes (10): gui-B5: Reloading a project saved during a fit can permanently block Run for that dataset, test_on_export_figure_routes_through_run_controller(), test_append_log_multiple_lines(), test_status_manager_is_qobject_parented_to_window(), test_status_manager_overwrite(), test_status_manager_sets_status_and_appends_log(), _expand_path(), MainWindow (+2 more)

### Community 9 - "test_heterodyne_cmaes_warmstart_auto_skip.py"
Cohesion: 0.17
Nodes (7): _cfg(), test_apply_global_escape_auto_skips_cmaes_on_good_warmstart(), _spy(), test_apply_global_escape_never_auto_skips_multistart(), test_apply_global_escape_no_skip_when_dof_nonpositive(), test_apply_global_escape_respects_disabled_autoskip(), test_apply_global_escape_runs_cmaes_on_poor_warmstart()

### Community 10 - "test_persist.py"
Cohesion: 0.11
Nodes (19): gui-B10: Fitted-surface enrichment can report an already-saved fit as failed, ioviz-B4: A legal missing-uncertainty placeholder aborts plot artifact export, _probe_import(), test_extract_parameters_handles_zero_dim_result(), test_json_safe_handles_zero_dim_ndarray(), test_merge_fitted_c2_accepts_same_or_newer_fitted_npz(), test_merge_fitted_c2_happy_path(), test_merge_fitted_c2_missing_fitted_npz_is_noop() (+11 more)

### Community 11 - "DataQualityController"
Cohesion: 0.08
Nodes (4): test_same_bits_of_different_dtype_do_not_alias(), DataQualityController, QualityControlResult, validate_data_with_quality_control()

### Community 12 - "load_viz_bundle"
Cohesion: 0.11
Nodes (19): test_dropped_nonnumeric_array_is_logged(), test_malformed_axes_do_not_break_the_grid(), test_malformed_residuals_are_recomputed_from_exp_and_model(), test_nonnumeric_axis_becomes_none(), test_valid_axes_are_kept(), test_well_shaped_stored_residuals_are_kept(), _write(), test_exp_only_when_no_fitted_surface() (+11 more)

### Community 13 - "test_heterodyne_fixed_parameters.py"
Cohesion: 0.15
Nodes (12): _config(), test_active_parameters_alone_does_not_hold_scaling(), test_active_parameters_empty_list_also_raises(), test_fixed_contrast_is_honored(), test_fixed_offset_is_honored(), test_fixed_parameter_value_is_honored_not_flat_list_value(), test_fixed_parameters_alias_canonical_collision_rejected(), test_fixed_scaling_that_disagrees_with_equal_bounds_raises() (+4 more)

### Community 14 - "data/validation.py"
Cohesion: 0.08
Nodes (21): _report(), test_validate_array_shapes_records_issue_on_arithmeticerror(), test_validate_array_shapes_records_issue_on_attributeerror(), _raise(), _raise_boom(), test_array_shapes_crash_logs_error_and_invalidates_report(), test_report_add_issue_flips_is_valid_on_error(), test_report_warning_does_not_invalidate() (+13 more)

### Community 15 - "logging"
Cohesion: 0.04
Nodes (33): test_optional_top_level_blocks_are_known_sections(), test_f24_model_function_branch_initial_cost_is_residual_cost(), test_build_model_function_rejects_nan_q(), test_normalize_data_to_object_accepts_finite_q(), test_normalize_data_to_object_rejects_nan_q(), test_probe_filter_drops_only_the_owner_threads_matching_records(), _model(), _run() (+25 more)

### Community 16 - "compute_c2_heterodyne"
Cohesion: 0.08
Nodes (35): ioviz-B9: Residual traces use unequal-time points when the axes have different origins, test_evaluate_heterodyne_returns_2d_finite(), test_evaluate_homodyne_2d_finite(), test_evaluate_null_scattering_section_raises_valueerror(), test_plot_nlsq_fit_accepts_t_none(), test_plot_nlsq_fit_residual_cmap_is_rdbu(), test_plot_nlsq_fit_save_path_writes_png(), test_plot_nlsq_fit_shared_color_scale() (+27 more)

### Community 17 - "test_review_regressions.py"
Cohesion: 0.09
Nodes (23): _check_lazy_viz_import(), _make_heterodyne_config(), _make_heterodyne_data(), _make_heterodyne_result(), test_averaged_physics_first_uncertainties_use_head_slice(), test_compute_diagonal_overlay_stats_2d_input_raises(), test_datashader_module_load_does_not_block_when_missing(), test_datashader_path_produces_comparison_pngs() (+15 more)

### Community 18 - "test_config_debug_null_nonfinite.py"
Cohesion: 0.17
Nodes (11): test_cross_parameter_min_severity_filters_info(), test_cross_parameter_missing_keys_no_violation(), test_d_offset_overfitting_flagged_above_half_d0(), test_d_offset_overfitting_flagged_when_negative_and_dominant(), test_d_offset_within_bound_no_violation(), test_validate_all_parameters_aggregates_single_and_cross(), test_validate_all_parameters_no_violations_for_sane_values(), test_violation_format_keeps_scientific_notation_for_ordinary_values() (+3 more)

### Community 20 - "_normalize_data_to_object"
Cohesion: 0.19
Nodes (21): _cfg(), _data(), test_a_data_dt_and_gap_never_replace_the_configuration(), test_a_numeric_string_configured_gap_is_rejected(), test_a_plain_dict_config_and_a_scalar_section_are_handled_like_a_config_manager(), test_an_invalid_configured_dt_is_rejected(), test_an_object_input_gets_the_configured_dt_and_gap_without_changing_the_callers_object(), test_an_object_input_without_a_configured_dt_is_rejected() (+13 more)

### Community 21 - "StratifiedResidualFunction"
Cohesion: 0.06
Nodes (19): _full_grid_chunk(), _stratified(), test_compute_flat_indices_clamps_out_of_range_axis_independently(), test_deprecated_paths_raise(), test_diag_mask_uses_values_not_independent_unique_indices(), test_empty_chunks_raises(), test_factory_with_validation(), test_factory_without_validation() (+11 more)

### Community 22 - "test_uninstall_scripts.py"
Cohesion: 0.05
Nodes (54): test_cleanup_activation_scripts_dry_run(), test_cleanup_activation_scripts_no_venv(), test_cleanup_activation_scripts_scrubs_block(), test_cleanup_activation_scripts_skips_clean_files(), test_cleanup_completion_files_dry_run(), test_cleanup_completion_files_removes(), test_cleanup_xla_config_dry_run(), test_cleanup_xla_config_removes_and_prunes_parent() (+46 more)

### Community 23 - "service/persist.py"
Cohesion: 0.10
Nodes (18): gui-B9: Concurrent JSON result saves share the same staging file, test_config_summary_reads_real_surface(), test_save_npz_none_covariance_uses_documented_shapes(), config(), test_save_results_both_writes_durable_npz_before_json(), test_json_safe_recursion_guard_truncates_deep_nesting(), 入口与启动, _canonical_physics_names() (+10 more)

### Community 24 - "NLSQConfig"
Cohesion: 0.05
Nodes (33): optescape-B8: Homodyne config validation rejects the supported explicit `averaged` mode, test_cmaes_data_chunk_size_above_ceiling_is_rejected(), test_cmaes_data_chunk_size_none_is_accepted(), test_cmaes_data_chunk_size_normal_is_accepted(), test_cmaes_data_chunk_size_zero_still_rejected(), test_hybrid_chunk_size_above_ceiling_is_rejected(), test_hybrid_chunk_size_normal_is_accepted(), test_hybrid_chunk_size_zero_still_rejected() (+25 more)

### Community 26 - "pytest"
Cohesion: 0.15
Nodes (27): _cfg(), test_require_instrument_settings_raises_the_documented_error(), test_blank_values_count_as_missing(), test_config_manager_mapping_and_json_behave_identically(), test_end_frame_must_exceed_start_frame(), test_error_is_a_value_error_with_grouped_lists(), test_every_missing_key_is_named_in_one_error(), test_gap_given_outside_laminar_is_ignored() (+19 more)

### Community 27 - "models.py"
Cohesion: 0.04
Nodes (16): core-B10: Parameter validation succeeds when it cannot convert a concrete parameter, core-B5: A masked homodyne observation can make chi-squared NaN, core-B6: The public homodyne wrapper builds a laminar model from the shipped static templates, gui-B4: Homodyne NRMSE can measure a different model from the one fitted, ioviz-B2: Homodyne reconstruction uses the requested wavevector instead of the fitted wavevector, test_combined_model_param_count(), test_combined_model_static_mode_param_count(), test_diffusion_model_g1_runs() (+8 more)

### Community 28 - "executors.py"
Cohesion: 0.09
Nodes (8): optstrat-B16: The public standard executor crashes for unbounded fits, curve_fit(), test_get_executor_dispatch(), test_get_executor_streaming_passes_checkpoint_config(), test_r2_optstrat_b16_standard_executor_accepts_unbounded(), get_executor(), OptimizationExecutor, model_fn()

### Community 30 - "test_anti_degeneracy_layers.py"
Cohesion: 0.07
Nodes (12): test_anti_degeneracy_config_overrides_defaults(), test_module_exports_all_layer_classes(), test_regularization_auto_tune_lambda_wired_through_controller(), TestExecuteLayersFlag, test_anti_degeneracy_config_null_hierarchical_section_falls_back_to_defaults(), test_anti_degeneracy_config_null_hierarchical_tolerance_falls_back_to_default(), test_anti_degeneracy_config_null_scaling_threshold_falls_back_to_default(), test_anti_degeneracy_regularization_mode_null_and_unknown() (+4 more)

### Community 31 - "copy"
Cohesion: 0.13
Nodes (19): test_validate_config_reports_three_states(), test_validate_config_scalar_initial_parameters_reports_not_crashes(), _ip(), test_available_modes_are_the_four_known(), test_out_of_bounds_value_is_an_error(), test_parameter_not_used_by_mode_is_warned(), test_template_dict_loads_a_mode_template(), test_unknown_mode_is_an_error() (+11 more)

### Community 32 - "test_fit_quality_noise_scale.py"
Cohesion: 0.12
Nodes (32): _assert_same_blocks(), _boom(), _brute(), _cm(), _compute(), _lists_in(), _nan_to_none(), _non_noise() (+24 more)

### Community 33 - "pytest"
Cohesion: 0.09
Nodes (25): _state(), test_coerce_finite_float_reports_oversized_int_as_value_error(), test_equal_bounds_cannot_be_reactivated_until_widened(), test_ordinary_mutators_still_work(), test_set_bounds_rejects_nonfinite_and_leaves_state_unchanged(), _g2(), test_combined_model_chi_squared_rejects_different_t2(), test_combined_model_keeps_type_error_for_none_dt() (+17 more)

### Community 34 - "get_registry"
Cohesion: 0.10
Nodes (13): test_heterodyne_mode_lists_14_params(), test_heterodyne_param_specs(), test_heterodyne_synonym_normalize(), test_clip_value_lands_inside_bounds(), test_get_param_names_returns_valid_registry_keys(), test_heterodyne_synonyms_all_normalize(), test_homodyne_modes_have_expected_param_counts(), test_param_lists_have_non_empty_unique_names() (+5 more)

### Community 35 - "Two-Component Config Template"
Cohesion: 0.13
Nodes (23): analysis_mode Taxonomy Deprecation, Anti-Degeneracy Controller, Command-Line Interface, Desktop Analysis Workbench (GUI), Heterodyne Config Bounds Overrides, Heterodyne Joint Global Escapes, Heterodyne Streaming Anti-Degeneracy, Unified Public API (7 Lazy Exports) (+15 more)

### Community 36 - "nlsq/__init__.py"
Cohesion: 0.03
Nodes (30): test_l3_gate_reads_enable_and_mode(), BoundDict, AntiDegeneracyConfigError, NLSQNoObservationsError, NLSQOptimizationError, _resolve_regularization_mode(), safe_float(), safe_int() (+22 more)

### Community 37 - "FitJob"
Cohesion: 0.07
Nodes (17): test_worker_handle_shutdown_reaps_process(), _collect(), test_cancel_and_shutdown_join_reader_thread(), test_cancel_blocking_order_terminate_join_kill_join(), test_cancel_blocking_stops_a_real_worker(), test_cancel_escalates_to_sigkill_then_gives_up(), test_cancel_is_non_blocking_and_does_not_join(), test_cancel_on_already_exited_worker_still_reaps_and_emits() (+9 more)

### Community 38 - "XPCSDataFilter"
Cohesion: 0.06
Nodes (18): test_bounds_reject_nonfinite(), test_finite_bounds_still_load(), test_finite_initial_parameters_still_load(), test_initial_parameter_value_rejects_nonfinite(), test_per_angle_scaling_rejects_nonfinite(), test_quality_score_robust_to_single_boundary_artifact(), test_quality_score_still_flags_genuinely_overnormalized(), test_calculate_matrix_quality_score_never_returns_nan() (+10 more)

### Community 39 - "test_observed_row_count.py"
Cohesion: 0.10
Nodes (20): test_out_of_core_does_not_count_a_fixed_parameter(), test_out_of_core_static_constant_token_counts_the_dense_vector(), test_sigma_uniformity_is_relative_to_its_size(), _assert_nothing_reported(), _carried_rows(), _ooc_fit(), _per_point_fit(), _residual_sigma() (+12 more)

### Community 40 - "diagonal_correction.py"
Cohesion: 0.09
Nodes (17): test_degenerate_1x1_does_not_crash(), test_diagonal_is_replaced(), test_off_diagonal_preserved(), test_statistical_correction_warns_and_clamps_on_nonpositive_window_size(), apply_diagonal_correction(), apply_diagonal_correction_batch(), _basic_correction_numpy(), _diagonal_correction_batch_jax() (+9 more)

### Community 41 - "run_multistart_nlsq"
Cohesion: 0.05
Nodes (48): test_multistart_does_not_raise_when_every_start_only_dropped_chunks(), dropped(), test_multistart_reports_a_dropped_start_over_a_lower_failed_one(), single(), _fit_factory(), fit(), _single(), test_check_zero_volume_bounds() (+40 more)

### Community 42 - "test_laminar_streaming_diag.py"
Cohesion: 0.07
Nodes (23): data-B11: The NPZ boundary accepts angle metadata with no corresponding matrix, test_accepts_realistic_allocation(), test_accepts_realistic_frame_count(), test_accepts_square_matrix_shape(), test_rejects_absurd_frame_count(), test_rejects_huge_matrix_count_even_with_legal_frame_count(), test_rejects_negative_matrix_count(), test_rejects_non_2d_matrix_shape() (+15 more)

### Community 43 - "ProjectSidebar"
Cohesion: 0.11
Nodes (3): test_sidebar_reflects_project(), test_sidebar_selected_run_ids_returns_run_rows_only(), ProjectSidebar

### Community 44 - "fit_with_stratified_hybrid_streaming"
Cohesion: 0.05
Nodes (28): test_bound_stuck_ignores_nan_placeholder_covariance(), test_unique_streaming_axes_sorted_float64_for_chunks_and_flat(), HybridRecoveryConfig, per_angle_loss(), _bin_to_grid(), _find_bound_stuck_params(), fit_with_hybrid_streaming_optimizer(), model_fn() (+20 more)

### Community 45 - "preprocessing.py"
Cohesion: 0.05
Nodes (14): _integer_c2_with_fractional_correction(), test_diagonal_correction_upcasts_integer_c2_no_truncation(), _integer_c2(), test_reduce_noise_upcasts_integer_c2_no_truncation(), 数据模型, NoiseReductionMethod, NormalizationMethod, PreprocessingConfigurationError (+6 more)

### Community 46 - "test_maintainer_decisions.py"
Cohesion: 0.08
Nodes (28): Per-finding status, _ad_block(), _duplicate_phi_fixture(), _model(), _per_row_q_data(), test_core_b1_clamp_and_leading_exclusion_combine(), test_core_b1_leading_exclusion_is_unchanged(), test_core_b1_tail_clamp_keeps_the_leading_model_times() (+20 more)

### Community 47 - "ConfigTextEditorDialog"
Cohesion: 0.10
Nodes (11): gui-B8: A failed config save can destroy the previous YAML, test_config_text_editor_accepts_valid_yaml_on_save(), test_config_text_editor_disables_save_on_load_failure(), test_config_text_editor_rejects_invalid_yaml_on_save(), test_config_text_editor_round_trip(), test_config_text_editor_surfaces_write_failure(), test_config_text_editor_undecodable_file_is_a_read_error(), test_config_text_editor_utf8_still_loads_and_saves() (+3 more)

### Community 48 - "heterodyne_logging.py"
Cohesion: 0.10
Nodes (9): _layer_state(), log_anti_degeneracy_defense(), log_fit_start(), log_optimization_results(), log_physical_parameters(), log_strategy_selection(), log_stratification_diagnostics(), log_stratified_complete() (+1 more)

### Community 49 - "NLSQConfig"
Cohesion: 0.02
Nodes (79): _data(), test_engine_averaged_quantile_diagnostics_follow_row_order(), test_engine_constant_mode_is_row_order_invariant(), test_stratified_ls_is_row_order_invariant(), fit(), _sigma2_far_lag(), test_fit_local_reduced_chi2_uses_n_minus_1_n_minus_2_dof(), test_from_dict_ignores_stray_removed_reparam_keys() (+71 more)

### Community 50 - "test_pr81_review.py"
Cohesion: 0.08
Nodes (12): _CapturingOptimizer, _constant_mode_initial_and_bounds(), _FakeStratifiedData, _laminar_dataset(), _NullLogger, test_streaming_auto_tune_lambda_reaches_adaptive_regularization_config(), test_constant_mode_quantile_failure_resolves_l3_l4_as_averaged(), test_explicit_constant_mode_quantile_failure_uses_reduced_layout() (+4 more)

### Community 51 - "XPCSDataLoader"
Cohesion: 0.04
Nodes (20): data-B18: Memory-manager shutdown overwrites process GC thresholds it never changed, _loader(), test_empty_selection_raises(), test_nonempty_selection_returned_unchanged(), _bare(), _cfg(), test_blank_optional_section_gets_defaults_and_settings_still_load(), test_closest_q_has_no_distance_limit_and_reports_the_difference() (+12 more)

### Community 52 - "_save_fit_comparison_only"
Cohesion: 0.13
Nodes (10): _FakeResult, _make_data(), _stub_c2_eval(), test_per_phi_render_failure_logs_once_not_per_angle(), _fit_raises(), _resid_raises(), test_phi_index_threaded_matches_loop_position(), test_second_dispatch_call_is_not_cross_call_suppressed() (+2 more)

### Community 53 - "heterodyne_adapter.py"
Cohesion: 0.05
Nodes (27): replace(), _fit(), _residual(), test_fit_jax_budget_stop_is_not_reported_as_converged(), test_fit_jax_with_ample_budget_still_converges(), _bounds(), _residual(), test_callback_receives_the_full_parameter_vector() (+19 more)

### Community 54 - "wrapper.py"
Cohesion: 0.03
Nodes (31): R2-A6: optwrap-B5 — Sequential, adapter, stratified and CMA-ES diagnostics still charge fixed slots, test_bool_coercion_and_determinism(), test_core_activation_keys_always_present(), test_empty_gradient_monitor_is_still_included(), test_gradient_monitor_included_when_provided(), test_layer_detail_merged_verbatim(), dict_section(), NLSQPreStratifiedInputError (+23 more)

### Community 55 - "test_laminar_streaming_route.py"
Cohesion: 0.16
Nodes (18): _assert_cost_is_reported(), _assert_fitted_rows(), _assert_matches(), _fit(), _spy_on_solver(), test_absent_sigma_reports_the_unit_weight_chi_squared(), test_averaged_mode_uses_the_widest_bounds(), test_constant_mode_streams_the_stratified_frozen_scaling() (+10 more)

### Community 56 - "validate_xpcs_data"
Cohesion: 0.13
Nodes (18): _clean_data(), _correlation_warnings(), _data(), test_canonical_arrays_are_still_checked(), test_load_degradations_is_ignored_by_numeric_checks(), test_clean_data_is_valid(), test_levels_run_without_crashing_on_clean_data(), test_missing_required_key_is_error() (+10 more)

### Community 57 - "post_install.py"
Cohesion: 0.10
Nodes (16): test_post_install_shell_choices_preserved(), test_completion_and_xla_source_paths_exist(), test_fish_completion_is_nonfatal_noop_but_xla_stays(), test_install_bash_completion(), test_install_bash_completion_missing_source(), test_install_shell_completion_skips_outside_venv(), test_install_xla_config_scripts(), test_install_zsh_completion() (+8 more)

### Community 58 - "cpu.py"
Cohesion: 0.14
Nodes (9): _cpu_info_no_extras(), _fake_cpuinfo(), _fake_lscpu(), isolated_configure(), test_configure_jax_cpu_skips_warning_when_flag_already_applied(), test_configure_jax_cpu_warns_when_flag_entirely_missing(), test_configure_jax_cpu_warns_when_flag_value_differs(), test_explicit_thread_count_is_not_divided() (+1 more)

### Community 59 - "fit_with_out_of_core_accumulation"
Cohesion: 0.06
Nodes (22): optstrat-B5: Out-of-core covariance counts masked rows and fixed parameters, _adapter_inputs(), _ooc(), _ooc_laminar(), _StopError, test_out_of_core_laminar_takes_the_gap_from_the_configuration(), test_out_of_core_raises_without_a_configured_dt_not_a_0_001_fallback(), test_out_of_core_resolves_the_gap_for_the_laminar_layout_without_a_mode() (+14 more)

### Community 60 - "ConfigManager"
Cohesion: 0.02
Nodes (105): optwrap-B5: Restored fixed physical parameters are counted as fitted in reduced chi-squared, optwrap-B6: The stratified route can report zero chi-squared for an imperfect unweighted fit, test_apply_backend_outcome_mapping(), test_real_laminar_fit_with_tiny_budget_reports_max_iter_not_converged(), _dup_phi_data(), _fit(), test_cmaes_duplicate_phi_constant_mode_runs(), test_cmaes_individual_scaling_slots_follow_sorted_phi() (+97 more)

### Community 61 - "xpcs_loader.py"
Cohesion: 0.11
Nodes (18): _fresh_fig(), test_datashader_comparison_creates_missing_parent_dir(), test_datashader_heatmap_creates_missing_parent_dir(), test_datashader_heatmap_rejects_traversal(), test_save_fig_accepts_valid_path_and_creates_parent(), test_save_fig_rejects_non_image_extension(), test_save_fig_rejects_null_byte(), test_save_fig_rejects_parent_traversal() (+10 more)

### Community 62 - "StrategyDecision"
Cohesion: 0.05
Nodes (32): _force(), _mostly_diagonal_rows(), test_a_public_fit_compiles_nothing_larger_than_a_chunk(), fit(), jit(), strategy(), test_layer2_objective_equals_the_stratified_sum_of_squares(), test_layer2_result_carries_no_not_streamed_record() (+24 more)

### Community 63 - "ConfigManager"
Cohesion: 0.03
Nodes (41): config-B5: Grouped heterodyne initial values are lost in config-driven previews, config-B8: `ConfigManager.load_config()` leaves cached parameters from the previous file, data-B9, test_laminar_flow_warning_fires_on_uppercase_mode(), test_missing_config_file_raises_file_not_found(), test_none_config_path_falls_back_to_defaults(), test_quoted_max_iterations_does_not_raise_or_discard_config(), test_quoted_tolerance_does_not_raise() (+33 more)

### Community 65 - "test_heterodyne_tied_result_assembly.py"
Cohesion: 0.14
Nodes (15): test_tied_fit_ssr_matches_recompute_from_reported_parameters(), test_tied_gradient_sums_both_usages(), _tied_param_manager(), _assert_tied_result_shape(), _build_synthetic_c2(), _run_tied_fit(), test_averaged_mode_tied_fit_reports_full_physics(), test_constant_mode_tied_fit_reports_full_physics() (+7 more)

### Community 66 - "test_codex_optstrat.py"
Cohesion: 0.07
Nodes (16): R2-A7: optstrat-B4 — Stratified covariance still counts rows masked by sigma, _fake_hybrid_streaming_config(), _enable_generic_streaming(), _ooc_probe(), _fake_kernels(), _Reached, test_optstrat_b1(), test_optstrat_b14() (+8 more)

### Community 67 - "PerAngleScaling"
Cohesion: 0.10
Nodes (4): test_constant_mode_propagates_first_angle_to_all(), test_individual_mode_varying_roundtrip_is_identity(), PerAngleScaling, ScalingConfig

### Community 68 - "test_fit_input_axes.py"
Cohesion: 0.11
Nodes (33): _config(), _data(), _direct_inputs(), _rows(), _shifted(), test_axes_equal_to_round_off_are_accepted(), test_cmaes_rejects(), test_core_and_the_wrapper_do_not_read_rows() (+25 more)

### Community 69 - "test_reader_final_drain_recovers_terminal_after_grace"
Cohesion: 0.12
Nodes (3): gui-B6: A partial worker event can leave the IPC reader blocked after the worker dies, test_reader_final_drain_recovers_terminal_after_grace(), _ReaderThread

### Community 70 - "test_gui_jax_free.py"
Cohesion: 0.07
Nodes (22): _probe_import(), test_app_module_is_jax_free_at_import(), test_config_dialogs_is_jax_free(), test_data_inspect_is_jax_free(), test_diagnostics_module_is_jax_free(), test_error_presenter_is_jax_free(), test_export_is_jax_free(), test_fit_queue_controller_is_jax_free() (+14 more)

### Community 71 - "xpcsjax/config/__init__.py"
Cohesion: 0.04
Nodes (36): test_add_dataset_assigns_stable_unique_ids(), test_add_run_is_append_only_and_queued(), test_set_run_status_updates_in_place(), test_unknown_ids_return_none(), test_load_accepts_absolute_path_by_design(), test_load_rejects_backslash_style_traversal(), test_load_rejects_null_byte_in_path(), test_load_rejects_relative_path_that_escapes_project_directory() (+28 more)

### Community 72 - "fit_two_component_via_engine"
Cohesion: 0.02
Nodes (77): opthet-B1: The in-memory engine swaps angle-specific scaling on unsorted input, opthet-B9: Zero-valued regularization rows shrink the reported direct-fit covariance, Six-pass review of PR #81, _cfg(), test_engine_route_uncertainties_match_multi_phi_dof(), test_rescale_covariance_dof_factor(), test_rescale_covariance_dof(), synth() (+69 more)

### Community 73 - "numpy"
Cohesion: 0.03
Nodes (84): _build_synthetic_c2(), _het_smoke_config_dict(), test_perf_heterodyne_per_angle_local_fit(), test_build_result_from_nlsq_singular_marker_is_nan_not_inf(), _build_model(), _config_dict(), _synthetic_stack(), test_auto_mode_resolves_to_averaged_for_many_angles() (+76 more)

### Community 74 - ".from_config"
Cohesion: 0.09
Nodes (17): _ad_config_dict(), test_emit_parity_banners_best_effort_on_none(), test_emit_parity_banners_logs_layer_setup(), test_from_config_initializes_for_heterodyne_synonym(), test_from_config_initializes_for_two_component(), test_from_config_laminar_still_initializes(), test_from_config_static_homodyne_still_skips_init(), test_l2_banner_suppressed_when_hierarchical_disabled() (+9 more)

### Community 75 - "test_debug_audit_2026_08_05.py"
Cohesion: 0.07
Nodes (11): test_create_chunked_iterator_rejects_misaligned_phi(), test_create_chunked_iterator_slices_aligned_phi_correctly(), test_chunk_iterator_rejects_zero_chunk_size(), test_optimize_for_nlsq_converts_points_to_rows(), test_tiny_dataset_recommends_positive_sizes(), test_equal_size_different_sigma_get_distinct_cached_strategies(), create_dataset_optimizer(), DatasetOptimizer (+3 more)

### Community 76 - "test_heterodyne_multistart.py"
Cohesion: 0.07
Nodes (29): test_multistart_keeps_a_dropped_chunk_best_unknown(), _CfgMgr, _install_model_stub(), _StubModel, _StubParamManager, _StubResult, test_build_multistart_config_defaults_on_empty(), test_build_multistart_config_reads_nested_keys() (+21 more)

### Community 77 - "build_workbench"
Cohesion: 0.08
Nodes (16): gui-B12: Reopened runs with a missing or unreadable summary still appear as normal completed runs, test_build_workbench_returns_wired_window(), test_close_triggers_shutdown(), test_open_tolerates_deleted_result_dir(), test_save_then_open_round_trips_through_window(), _summary(), test_bottom_dock_is_log_only(), test_central_area_is_results_stack() (+8 more)

### Community 78 - "main_window.py"
Cohesion: 0.06
Nodes (21): FakeHandle, test_add_dataset_does_not_retarget_while_run_active(), test_dataset_row_selection_updates_active_dataset(), test_load_config_preserves_prior_sidebar_selection(), test_on_open_project_surfaces_malformed_file_as_warning_not_crash(), test_on_run_blocks_duplicate_run_for_same_dataset(), test_open_project_raises_on_malformed_file_leaves_state_untouched(), test_open_project_resets_stale_run_state() (+13 more)

### Community 79 - "system_validator.py"
Cohesion: 0.11
Nodes (11): test_main_returns_one_on_error(), test_main_returns_zero_when_no_errors(), test_print_report_renders_all_tags(), test_run_validation_human_report(), test_run_validation_json(), test_validate_verbose_prints(), build_parser(), main() (+3 more)

### Community 80 - "HierarchicalOptimizer"
Cohesion: 0.11
Nodes (15): optescape-B1: Hierarchical fitting can declare convergence immediately after scaling invalidates the physical solution, _opt(), test_config_defaults(), test_create_per_angle_loss_and_grad(), test_create_physical_grad_slices_physical_indices(), grad(), test_create_physical_loss_assembles_full_vector(), loss() (+7 more)

### Community 81 - "test_layer2_chunked_heterodyne.py"
Cohesion: 0.09
Nodes (20): _call(), _capture(), fit(), _dataset(), _full_data_oracle(), _nearly_singular(), _StopError, test_layer2_compiles_nothing_larger_than_a_chunk() (+12 more)

### Community 82 - ".canonical"
Cohesion: 0.06
Nodes (16): test_averaged_and_individual_are_not_frozen(), test_blocks_partition_the_vector_scaling_first(), test_canonical_rejects_unresolved_mode(), test_constant_mode_is_frozen_with_empty_scaling_head(), test_group_indices(), test_legacy_fourier_constructor_is_untouched(), test_vector_length_property(), test_mapper_constant_mode() (+8 more)

### Community 83 - "StratifiedResidualFunctionJIT"
Cohesion: 0.14
Nodes (19): _chunks_with_dt(), _full_grid_chunk(), _stratified(), test_all_none_dt_is_none_and_equal_dt_still_builds(), test_both_stratified_constructors_reject_inconsistent_q_and_l(), test_dt_none_is_rejected_not_replaced_by_a_default(), test_empty_chunks_raises(), test_fixed_scaling_constant_mode() (+11 more)

### Community 84 - "test_plots_view.py"
Cohesion: 0.15
Nodes (14): _args(), _cfg(), test_cli_override_wins_over_config(), test_legacy_output_settings_fallback(), test_none_when_unconfigured(), test_plots_dir_agrees_with_result_dir_template_schema(), test_plots_dir_honors_cli_override(), test_post_fit_plots_return_none_on_failure() (+6 more)

### Community 85 - "test_hybrid_streaming_whitened.py"
Cohesion: 0.14
Nodes (27): _data(), _model(), _noisy(), _root_rate(), _rows(), _start(), _summed(), test_all_infinite_sigma_raises() (+19 more)

### Community 87 - "compute_g2_scaled"
Cohesion: 0.11
Nodes (14): _raw(), test_is_dict_subclass_backward_compatible(), test_missing_correlation_raises_clear_error(), test_typed_accessors_resolve_canonical_and_alias_keys(), _fit(), _revert_records(), build(), fit() (+6 more)

### Community 88 - "accumulate_chunks_sequential"
Cohesion: 0.21
Nodes (12): test_accumulate_parallel_reduces_in_partition_order(), _int_chunks(), test_accumulate_sequential_empty_raises(), test_accumulate_sequential_sums_correctly(), test_parallel_below_threshold_falls_back(), test_parallel_bitwise_equals_partitioned_reduction(), test_parallel_matches_sequential_bit_exact(), test_parallel_spawns_no_process_pool() (+4 more)

### Community 89 - "AntiDegeneracyController"
Cohesion: 0.06
Nodes (25): BIPOP restart strategy, CMAESResult, CMAESWrapper, CMAESWrapperConfig, fit_nlsq, fit_nlsq_cmaes, CMAESWrapper.should_use_cmaes, laminar_flow analysis mode (+17 more)

### Community 90 - "test_codex_cli.py"
Cohesion: 0.07
Nodes (23): cli-B7: A plot-directory error changes a converged fit into a failed command, test_dispatch_fit_is_non_fatal_on_malformed_phi_angles(), test_dispatch_command_writes_log_file_when_config_enables_file(), _fake_standalone(), test_dispatch_command_writes_no_file_when_config_disables_file(), _clean_env(), _sim(), _stub_fit() (+15 more)

### Community 91 - "npz_cache.py"
Cohesion: 0.16
Nodes (3): ChunkedObjective, hessian(), value_and_grad()

### Community 92 - "test_codex_gui.py"
Cohesion: 0.11
Nodes (12): fit(), fit(), fit(), fit(), _opt_result(), _partial_frame_then_die(), test_gui_b1(), test_gui_b10() (+4 more)

### Community 93 - "test_homodyne_engine_preservation.py"
Cohesion: 0.09
Nodes (12): load_or_init_golden(), _assert_covariance_matches_flag(), _build_laminar_fit(), _build_stratified_residual_fn(), _recorded_versions(), test_explicit_individual_pins_layout_and_stays_bit_identical(), test_explicit_individual_unaffected_by_threshold_at_high_nphi(), test_golden_files_are_committed() (+4 more)

### Community 94 - "test_cache_source_file_validation.py"
Cohesion: 0.10
Nodes (31): _base_metadata(), _full_loader(), _load_aps_u(), _loader(), _synthetic_data(), test_current_version_cache_hit_needs_no_hdf5_read(), test_data_filename_can_contain_consecutive_dots(), test_direct_npz_ignores_unused_cache_template() (+23 more)

### Community 95 - ".from_config"
Cohesion: 0.08
Nodes (35): test_equal_bounds_allowed(), test_grouped_format_accepts_public_angle_alias(), test_grouped_format_accepts_public_velocity_alias(), test_grouped_format_coerces_string_scalars_to_float(), test_grouped_format_rejects_alias_and_canonical_collision(), test_grouped_format_rejects_inf_bounds(), test_grouped_format_rejects_inverted_bounds(), test_grouped_format_rejects_nan_value() (+27 more)

### Community 96 - "OOCSharedArrays"
Cohesion: 0.15
Nodes (10): test_worker_jax_cache_is_xpcsjax_scoped_and_bounded(), test_shared_arrays_accept_positive_infinity_mask_sentinel_and_reject_other_bad_sigma(), test_shared_arrays_rejects_non_finite_sigma(), test_shared_arrays_rejects_non_positive_sigma(), test_shared_arrays_roundtrip_and_cleanup(), test_shared_arrays_without_sigma(), test_worker_functions_in_process(), _ooc_worker_cleanup() (+2 more)

### Community 97 - "_build_param_dict"
Cohesion: 0.08
Nodes (20): _Cfg, _result(), test_bound_saturation_warning_names_the_parameter(), test_param_dict_keeps_generic_names_without_config_or_on_length_mismatch(), test_param_dict_uses_config_names_for_homodyne(), test_unidentified_mark_lands_on_named_parameter(), _make_result(), test_genuinely_zero_uncertainty_still_warns() (+12 more)

### Community 98 - "test_sigma_label.py"
Cohesion: 0.12
Nodes (28): _data(), _fit(), _stratified_result(), _streaming_fit(), test_a_direct_adapter_call_with_an_empty_sigma_is_unweighted(), test_a_failed_hybrid_stream_keeps_a_label_from_the_fallback(), test_a_sigma_rows_override_beats_the_placeholder_flag(), test_adapter_chi_squared_is_the_raw_sum_of_squares_whatever_sigma_is_supplied() (+20 more)

### Community 99 - "test_recovery_unknown_covariance.py"
Cohesion: 0.11
Nodes (18): _result(), _run(), solver(), _solve(), test_a_later_exception_keeps_the_earlier_usable_solve(), test_a_stagnated_last_retry_keeps_the_earlier_usable_solve(), test_an_exception_without_a_usable_solve_still_raises(), test_huber_scoring_handles_exact_zero_residuals() (+10 more)

### Community 100 - "ParameterRegistry"
Cohesion: 0.08
Nodes (3): test_is_physical_param(), ParameterRegistry, _is_physical_param()

### Community 101 - "DataInspectDialog"
Cohesion: 0.09
Nodes (9): gui-B13: A valid HDF5 null dataset aborts the data inspector, _make_h5(), test_corrupt_file_error_shown_not_crash(), test_empty_leading_axis_shows_error_not_crash(), test_lists_datasets(), test_missing_file_shows_error_not_crash(), test_preview_renders_selected_dataset(), test_preview_uses_stored_name_not_display_text() (+1 more)

### Community 102 - "A. Fix review"
Cohesion: 0.10
Nodes (19): A. Fix review, B. Disputes, C. New findings, Codex round 2 report, R2-A10: data-B11 — NPZ validation accepts multiple phi coordinates per matrix, R2-A12: cli-B4 — Partial nested scattering hides the top-level q, R2-A13: cli-B8 — Newline paths containing a non-BMP character do not round-trip, R2-A1: opthet-B2 — Restoring duplicate phi rows permutes physics parameters (+11 more)

### Community 103 - "test_heterodyne_tied_residuals.py"
Cohesion: 0.14
Nodes (10): test_averaged_mode_residual_enforces_tie(), test_constant_mode_residual_pattern_enforces_tie(), test_expand_varying_to_full_used_by_all_residual_sites_is_tied(), test_hybrid_streaming_model_fn_pattern_enforces_tie(), test_individual_mode_residual_pattern_enforces_tie(), test_make_numpy_residual_fn_pattern_enforces_tie(), test_per_angle_cmaes_residual_pattern_enforces_tie(), test_per_angle_local_residual_pattern_enforces_tie() (+2 more)

### Community 104 - "ShearSensitivityWeighting"
Cohesion: 0.12
Nodes (3): test_shear_weighting_update_frequency_zero_no_crash(), _compute_weights_jax(), ShearSensitivityWeighting

### Community 105 - "PerAngleScalingPlan"
Cohesion: 0.08
Nodes (19): _quantiles(), test_expand_back_averaged_broadcasts_then_splits_physics(), test_expand_back_constant_uses_frozen_quantiles_physics_only_vector(), test_expand_back_individual_reorders_to_full_per_angle(), test_expand_covariance_averaged_replicates_scalar_blocks(), test_expand_covariance_constant_has_zero_scaling_block(), test_expand_covariance_individual_is_identity(), test_expand_covariance_none_passes_through() (+11 more)

### Community 106 - "MemoryStats"
Cohesion: 0.15
Nodes (4): test_unproductive_probe_keeps_latch_and_rearms_only_on_recovery(), test_warning_after_recovery_probes_and_resets_latch(), logged_errors(), MemoryStats

### Community 107 - "cmaes_wrapper.py"
Cohesion: 0.05
Nodes (20): test_configure_memory_respects_explicit_popsize_override(), test_fit_calls_configure_memory_after_scale_ratio_block_with_final_popsize(), test_high_scale_ratio_triggers_cmaes(), test_low_scale_ratio_does_not_trigger(), _refined_search(), test_optescape_b2(), test_optescape_b4(), test_optescape_b8() (+12 more)

### Community 108 - "os"
Cohesion: 0.08
Nodes (10): test_json_safe_all_complex_dtypes_use_real_imag_pairs(), test_json_safe_all_float_dtypes_round_trip_through_json(), test_json_safe_array_size_limit_still_applies_to_new_dtypes(), test_json_safe_complex_nonfinite_parts_become_null(), TestJsonSafeContainers, TestJsonSafeEdgeCases, TestJsonSafeFloatSanitization, TestJsonSafeNumpyTypes (+2 more)

### Community 109 - "apply_angle_filtering_for_optimization"
Cohesion: 0.08
Nodes (24): _config(), test_plot_and_optimization_paths_select_same_angles_across_wrap(), _filter(), test_integer_dtypes_normalize_like_floats(), test_jax_helper_and_numpy_mask_honour_the_seam(), test_large_unsigned_input_keeps_exact_modulo(), test_narrow_integer_dtypes_normalize_without_overflow(), test_range_endpoint_at_seam_keeps_both_180_representations() (+16 more)

### Community 110 - "npz_cache.py"
Cohesion: 0.09
Nodes (15): R3-A5: R2-A10 — Size-only phi validation admits row vectors that downstream treats as a single angle, test_r2_a10_npz_has_one_phi_per_surface(), _configured_source_path(), hash_filter_config(), load_from_cache(), migrate_cache_template(), peek_npz_array_header(), save_to_cache() (+7 more)

### Community 111 - "_write_npz_compressed"
Cohesion: 0.09
Nodes (23): API Reference Index, xpcsjax.io API, _FakeHomodyne, _sample_arrays(), _sample_artifact_inputs(), test_heterodyne_export_without_matching_scaling_yields_nan(), test_homodyne_export_matches_evaluator_for_unsorted_angles(), test_save_artifacts_creates_output_dir() (+15 more)

### Community 112 - "resolve_per_angle_mode"
Cohesion: 0.15
Nodes (13): test_resolver_passes_through_explicit_averaged(), test_stratified_ls_modes_resolve_via_canonical_resolver(), test_resolve_per_angle_mode_keeps_exact_ints_and_numeric_strings(), test_auto_honors_custom_threshold(), test_auto_resolves_by_default_threshold(), test_explicit_modes_pass_through_identity(), test_n_optimized_rejects_unresolved_token(), test_n_optimized_truth_table() (+5 more)

### Community 113 - "InspectorDock"
Cohesion: 0.10
Nodes (8): _summary(), test_inspector_clears_on_none(), test_inspector_renders_nan_parameter_without_crash(), test_inspector_renders_params_and_diagnostics(), _cells(), test_inspector_ignores_a_missing_or_malformed_list(), test_inspector_marks_the_listed_parameters(), InspectorDock

### Community 114 - "TwoComponentModel"
Cohesion: 0.05
Nodes (16): test_core_b9_reported_fraction_is_the_one_the_kernel_uses(), HeterodyneModelBase, TwoComponentModel, _compute_c2_meshgrid(), _compute_c2_pointwise(), compute_c2_unified(), _fraction(), _half_transport_meshgrid() (+8 more)

### Community 115 - "test_plots_view.py"
Cohesion: 0.12
Nodes (10): test_map_applies_color_lookup_table(), test_map_axes_labelled_t1_t2(), test_map_keeps_equal_t1_t2_range_without_aspect_lock(), test_map_view_survives_unresolvable_colormap(), test_phi_grid_degrades_on_non_1d_phi_angles(), test_plot_widgets_render_square(), test_two_time_map_accepts_array(), test_two_time_map_falls_back_to_frame_indices() (+2 more)

### Community 116 - "test_codex_review_fixes.py"
Cohesion: 0.07
Nodes (22): test_controller_disabled_for_static_so_no_compression(), test_resolve_static_pinned_forces_individual(), test_resolve_static_pinned_laminar_honors_resolver(), test_routing_effective_n_params_laminar_reduction_unchanged(), _r(), test_routing_effective_n_params_static_is_dense_for_any_mode(), test_static_dof_uses_individual_param_count(), test_streaming_laminar_still_honors_resolver() (+14 more)

### Community 117 - "test_shear_weighting.py"
Cohesion: 0.20
Nodes (14): test_apply_weights_to_loss_disabled(), test_apply_weights_to_loss_enabled(), test_compute_weighted_mse_disabled(), test_compute_weighted_mse_enabled(), test_get_diagnostics(), test_get_weights_jax_matches(), test_get_weights_override_phi0(), test_update_phi0_changes_weights() (+6 more)

### Community 118 - "coerce_finite_float"
Cohesion: 0.12
Nodes (10): _apply_equal_bounds(), _apply_fixed_parameters(), _apply_initial_parameters(), _apply_parameter_space_bounds(), _apply_tied_parameters(), _canonical(), _merge_bounds_override(), _parse_vary() (+2 more)

### Community 119 - "test_fit_quality.py"
Cohesion: 0.10
Nodes (22): test_failed_fit_withholds_nrmse(), _cm(), _result(), test_angle_count_mismatch_raises_not_truncates(), test_attach_never_raises_on_broken_config_manager(), test_failed_angle_is_skipped_not_fatal(), _eval(), test_failed_angle_is_warned_with_cause() (+14 more)

### Community 120 - "test_result_presenter.py"
Cohesion: 0.10
Nodes (17): _summary(), test_result_presenter_is_qobject_parented_to_window(), test_show_error_does_not_switch_to_grid(), test_show_error_invalidates_in_flight_bundle_load(), test_show_error_renders_fit_failed(), test_show_inspector_none_clears(), test_show_inspector_populates_inspector(), test_show_result_contains_summary_fields() (+9 more)

### Community 121 - "load_dataset"
Cohesion: 0.09
Nodes (21): cli-B1: Generated configs can direct an analysis to the wrong dataset, config-B1: Template legacy fields override the explicitly selected dataset, data-B10: The public loader rejects the modern `experimental_data.file_path` configuration, gui-B2: Explicit angle selection leaves q values attached to discarded angles, gui-B3: `--phi nan` silently selects the first angle, _cm(), test_explicit_phi_subset_overrides_the_configured_phi_window(), test_explicit_phi_subset_still_normalizes_angles() (+13 more)

### Community 122 - "HeterodyneParameterManager"
Cohesion: 0.05
Nodes (4): config-B10: A rejected heterodyne update mutates values and leaves the cached array stale, test_config_b10(), HeterodyneParameterManager, HeterodyneValidationResult

### Community 123 - "test_instrument_drafts.py"
Cohesion: 0.06
Nodes (36): cli-B8: Config generation emits broken YAML for a data path containing a newline, _failing_open(), opener(), _FailingWriter, test_fallback_open_error_does_not_unlink_a_file_it_did_not_create(), test_interactive_write_is_atomic(), test_no_overwrite_falls_back_to_exclusive_create_without_hard_links(), test_no_overwrite_keeps_the_file_untouched() (+28 more)

### Community 124 - "test_ftol_and_equal_bounds.py"
Cohesion: 0.06
Nodes (50): name(), test_adapter_warns_that_tiny_heteroscedastic_sigma_is_dropped(), _assert_held_alpha(), _assert_same_fit(), _boom(), _held_alpha_fit(), _homodyne_fit(), _per_angle_search() (+42 more)

### Community 125 - "test_memory_manager_cache_gating.py"
Cohesion: 0.12
Nodes (11): _make_manager(), test_critical_demoted_to_warning_in_live_array_regime(), test_emergency_gc_does_not_loop_when_unproductive(), test_first_cache_clear_allowed_on_low_uptime(), test_gc_thresholds_divide_from_baseline_not_compounding(), test_jax_cache_clear_respects_cooldown(), test_live_array_pressure_skips_jax_cache_clear(), test_maybe_clear_jax_caches_direct_call_is_safe() (+3 more)

### Community 126 - "HomodyneModel"
Cohesion: 0.05
Nodes (31): _isolate_logging(), _reset_log_once(), TestHomodyneModelInitValidation, _reset_log_once_cache(), _fit(), test_averaged_dof_basis_is_expanded(), test_constant_dof_basis_is_physics_only(), test_individual_dof_basis_is_optimizer() (+23 more)

### Community 127 - "test_cache_safety.py"
Cohesion: 0.15
Nodes (9): _bare_loader(), _good_payload(), test_corrupt_metadata_json_is_rejected_clearly(), test_legacy_object_metadata_is_refused(), test_non_object_metadata_json_is_rejected(), test_object_dtype_under_data_key_is_refused(), test_oversized_cached_shape_rejected_before_materialization(), test_peek_npz_array_header_matches_full_read() (+1 more)

### Community 128 - "_build_minimal_heterodyne_model_for_fourier"
Cohesion: 0.19
Nodes (20): test_install_xla_bash_activation_injection_and_idempotency(), test_install_xla_bash_activation_missing_script(), _env(), _flags_bash(), _install_block(), _prefix(), test_bash_direct_execution_does_nothing(), test_bash_invalid_persisted_mode_falls_back_to_auto() (+12 more)

### Community 129 - "theme.py"
Cohesion: 0.13
Nodes (8): main(), app_icon(), apply_theme(), current_palette(), detect_scheme(), Palette, _qpalette(), stylesheet()

### Community 130 - "test_stratified_ls_polish.py"
Cohesion: 0.17
Nodes (18): _fit(), _ls(), _solve(), solves(), test_a_cheaper_restart_that_did_not_succeed_does_not_replace_the_result(), test_a_converged_stop_keeps_the_first_solve(), test_a_kept_restart_that_stops_early_again_is_restarted_until_it_gains_nothing(), test_a_later_restart_error_keeps_the_best_solve_so_far() (+10 more)

### Community 131 - "test_strategy_executors.py"
Cohesion: 0.08
Nodes (26): optstrat-B12: The public streaming executor fails on partial batches, test_select_strategy_out_of_core(), _enable_streaming(), _logger(), _resid(), test_execution_result_dataclass(), test_executor_names_and_progress(), test_get_executor_unknown_raises() (+18 more)

### Community 132 - "test_gui_redesign.py"
Cohesion: 0.06
Nodes (15): test_close_project_resets_to_empty_state(), test_close_project_tears_down_active_worker(), test_create_config_dialog_collects_inputs(), test_create_config_dialog_omits_blank_optionals(), test_create_config_dialog_raises_on_invalid_numeric(), test_create_config_writes_template_for_mode(), test_create_project_sets_working_dir(), test_file_menu_has_workflow_actions() (+7 more)

### Community 133 - "test_rank_deficient_covariance.py"
Cohesion: 0.12
Nodes (13): _loader(), test_bin_skip_raises_instead_of_misaligning(), test_matched_bins_and_matrices_load_cleanly(), test_missing_middle_matrix_raises_instead_of_pairing_the_next_one(), test_nonconsecutive_processed_bins_with_equal_counts_keep_the_positional_mapping(), _write_aps_u_file(), _write_gapped_aps_u_file(), loader_settings() (+5 more)

### Community 134 - "Started"
Cohesion: 0.15
Nodes (9): emit_started_then_finished(), exit_without_terminal(), sleep_forever(), test_expand_path_resolves_env_and_user(), test_map_views_clear_removes_image(), test_open_project_sets_active_dataset(), _window(), _run_fit() (+1 more)

### Community 135 - "noise_scale.py"
Cohesion: 0.10
Nodes (11): test_band_counts_tiny_and_balanced_cases(), _band_cell_counts(), _band_geometry(), build_noise_scale_block(), _check_real_numeric(), _finite_or_nan(), _gather(), _median_mad() (+3 more)

### Community 136 - "adapter.py"
Cohesion: 0.03
Nodes (44): core-B3 (B), _result(), test_explicit_cost_still_used(), test_missing_objective_yields_nonfinite_chi2_not_good(), _data_unsorted_phi(), test_flatten_duplicate_phi_does_not_crash(), test_flatten_non_rectangular_raises(), test_flatten_preserves_incoming_phi_block_order() (+36 more)

### Community 137 - "ValidationResult"
Cohesion: 0.10
Nodes (5): test_result_to_dict_roundtrip(), test_validate_maps_probe_exception_to_error(), test_validation_result_defaults(), _result_to_dict(), ValidationResult

### Community 138 - "jax_numpy"
Cohesion: 0.04
Nodes (38): test_coerce_finite_float_accepts_real_numbers(), test_coerce_finite_float_rejects_bool_false(), test_coerce_finite_float_rejects_bool_true(), test_coerce_finite_float_rejects_nan_and_inf(), test_traced_calls_are_unaffected(), test_finite_values_just_below_the_bound_match_jnp_exp(), test_float32_in_range_values_are_exact(), test_float32_keeps_valid_exponents_near_the_bound() (+30 more)

### Community 139 - "test_heterodyne_data_prep.py"
Cohesion: 0.06
Nodes (37): opthet-B3: Stratified fitting turns zero-weight observations back on, test_compute_weights_exclude_diagonal_zeros_diagonal(), test_compute_weights_inverse_variance_requires_sigma(), test_compute_weights_inverse_variance_shape_mismatch(), test_compute_weights_unknown_method(), test_degrees_of_freedom_normal(), test_degrees_of_freedom_underdetermined_floors_at_one(), test_far_lag_noise_variance_batched_averages_per_angle() (+29 more)

### Community 140 - "test_runtime_shell.py"
Cohesion: 0.12
Nodes (13): _bash_executable(), _source_xla_config(), test_get_completion_script_returns_absolute_existing_path(), test_get_xla_config_script_defaults_to_bash(), test_get_xla_config_script_per_shell(), test_get_xla_config_script_rejects_unknown_shell(), test_xla_config_bash_accepts_integer_mode(), test_xla_config_bash_no_arg_recovers_from_poisoned_mode_file() (+5 more)

### Community 141 - "_resolve_parameter_names"
Cohesion: 0.08
Nodes (11): _FakeConfigManager, _FakeModel, test_build_hybrid_streaming_result_expands_fixed_physics_param(), test_build_hybrid_streaming_result_mirrors_tied_child(), test_resolve_parameter_names_prefers_nlsq_diagnostics(), test_resolve_parameter_names_synthesizes_multi_angle_scaling_head(), test_resolve_parameter_names_synthesizes_scaling_head_for_homodyne(), test_save_results_json_labels_homodyne_scaling_params() (+3 more)

### Community 142 - "get_adaptive_memory_threshold"
Cohesion: 0.15
Nodes (17): test_detect_fit_concurrency_default_is_one(), test_detect_fit_concurrency_explicit_arg_wins(), test_detect_fit_concurrency_fit_env_beats_xdist(), test_detect_fit_concurrency_floors_at_one(), test_detect_fit_concurrency_ignores_garbage(), test_detect_fit_concurrency_reads_xdist(), test_heterodyne_select_strategy_accepts_concurrency(), test_heterodyne_select_strategy_escalates_under_concurrency() (+9 more)

### Community 143 - "test_heterodyne_budget_stop_routes.py"
Cohesion: 0.10
Nodes (23): _case(), _result(), seen(), record(), test_completion_line_keeps_the_public_status(), test_core_constant_keeps_the_budget_candidate(), test_core_joint_keeps_the_budget_candidate_without_a_second_solve(), test_engine_route_grades_the_budget_candidate_as_max_iter() (+15 more)

### Community 144 - "test_numeric_conversion_overflow.py"
Cohesion: 0.13
Nodes (22): _l4_cfg(), test_config_memory_fraction_ignores_unrepresentable_values(), test_direct_per_angle_overrides_unusable_are_warned_and_ignored(), test_homodyne_safe_float_rejects_non_finite_like_the_heterodyne_twin(), test_l4_gate_accepts_numeric_strings_and_ints(), test_l4_gate_keeps_defaults_for_unusable_values(), test_nan_ftol_cannot_reach_a_validated_config(), test_out_of_core_dof_helper_ignores_unusable_threshold() (+14 more)

### Community 145 - "test_repair_infinite_jax_m8.py"
Cohesion: 0.11
Nodes (11): _bare_loader(), test_final_qc_gate_failure_sets_degraded(), validate_data_stage(), test_record_degradation_accumulates(), test_record_degradation_appends_and_logs_error(), _controller(), test_default_config_leaves_inf_untouched(), test_jax_inf_repaired_stays_jax_and_warns() (+3 more)

### Community 146 - "test_laminar_mode_banners.py"
Cohesion: 0.11
Nodes (17): _laminar_controller(), test_averaged_banner_text(), test_broadcast_mode_label_resolves_word(), test_compute_fixed_per_angle_scaling_emits_neutral_banner(), test_constant_banner_has_no_zero_scaling(), test_fit_nlsq_cmaes_summary_routes_through_helper(), test_from_controller_constant_has_no_reason_line(), test_from_controller_maps_auto_averaged() (+9 more)

### Community 147 - "test_unidentified_uncertainty_marks.py"
Cohesion: 0.14
Nodes (8): _outputs(), _read(), _cm(), test_generate_plots_forwards_to_viz_and_forces_agg(), test_generate_plots_returns_none_when_get_model_fails(), test_generate_plots_returns_none_when_render_fails(), _generate_nlsq_plots(), generate_plots()

### Community 148 - "PhiResultsGrid"
Cohesion: 0.08
Nodes (10): _bundle(), test_phi_grid_builds_interactive_diagnostics_with_fit(), test_phi_grid_degenerate_bundle_is_finite_safe(), test_phi_grid_exp_only_has_no_diagnostics(), test_phi_grid_handles_missing_fit_surfaces(), test_phi_grid_section_count_matches_n_phi(), test_phi_grid_set_bundle_none_clears(), test_phi_grid_tolerates_mismatched_optional_lengths() (+2 more)

### Community 149 - "generate_completion.py"
Cohesion: 0.08
Nodes (16): runtime 模块, 关键依赖与配置, 变更记录 (Changelog), 对外接口, 常见问题 (FAQ), 数据模型, 模块职责, 测试与质量 (+8 more)

### Community 150 - "test_error_recovery.py"
Cohesion: 0.12
Nodes (6): _make_config(), _simple_bounds(), _simple_residual(), TestNLSQAdapterErrorRecovery, _raises_after_first_call(), TestNLSQAdapterFinishesCleanlyOnNoiseFixtures

### Community 151 - "test_loader_performance_engine_cleanup.py"
Cohesion: 0.33
Nodes (5): _bare_loader(), test_close_calls_memory_manager_shutdown(), test_close_is_idempotent_and_safe_with_no_components(), test_context_manager_closes_on_exit(), test_performance_engine_attribute_no_longer_exists()

### Community 152 - "NLSQWrapper"
Cohesion: 0.06
Nodes (42): _stratify(), _tagged(), spy(), test_repeated_angle_rows_read_their_own_sigma(), test_sequential_repeated_angle_rows_read_their_own_sigma(), spy(), checked(), test_streaming_real_solve_with_a_repeated_angle() (+34 more)

### Community 153 - "fit_queue.py"
Cohesion: 0.11
Nodes (20): Analysis Workbench (GUI) Guide, test_queue_forwards_per_run_diagnostics(), test_emitter_blocks_for_terminal_but_drops_telemetry_when_full(), _drain(), _install_fake_services(), test_worker_emits_layerstatus_and_banner(), _imports_jax(), _probe_import() (+12 more)

### Community 154 - "xpcsjax/cli/__init__.py"
Cohesion: 0.11
Nodes (9): test_load_and_validate_data_forwards_phi_as_phi_subset(), test_resolve_phi_angles_forwards_cli_phi_and_phi_angles_str(), _fake_loader_data(), test_load_and_validate_data_subsets_to_filtered_angles(), test_phi_filtering_disabled_keeps_all_angles(), _write_config(), load_and_validate_data(), resolve_phi_angles() (+1 more)

### Community 155 - "format_comparison"
Cohesion: 0.09
Nodes (20): _summary(), test_comparison_aligns_scaling_at_shared_angles(), test_empty_summaries_render_empty_string(), test_marks_differing_values_with_diff_marker(), test_nan_parameter_renders_distinct_from_absent(), test_repeated_angles_stay_separate_across_runs(), test_shows_two_runs(), test_signed_zero_angles_share_a_comparison_row() (+12 more)

### Community 156 - "test_jax_backend.py"
Cohesion: 0.06
Nodes (10): test_compute_g1_shear_static_mode_accepts_0d_scalar_t1(), TestDiagonalCorrectionBatchN1, TestG2ScaledContrastZero, TestG2ScaledFactorsParity, TestMeshgridCacheCollision, TestShearDtNoneContract, clear_meshgrid_cache(), compute_g1_shear() (+2 more)

### Community 157 - "Path"
Cohesion: 0.13
Nodes (16): fake_venv(), isolated_env(), test_completion_activation_missing_script(), test_completion_bash_activation_injection_and_idempotency(), test_configure_xla_mode_overwrites_with_force(), test_configure_xla_mode_preserves_existing_without_force(), test_configure_xla_mode_writes(), test_get_xla_mode_path_home_fallback() (+8 more)

### Community 158 - "test_heterodyne_joint_x_scale.py"
Cohesion: 0.18
Nodes (15): _n_joint(), _ramp(), _solve(), fit(), _solver(), test_averaged_moves_the_scaling_slots_to_the_tail(), test_default_jac_reaches_the_backend(), test_hierarchical_warm_start_takes_the_physics_slots() (+7 more)

### Community 159 - "References and Citations Doc"
Cohesion: 0.19
Nodes (22): Andrade1910 - Viscous flow in metals (creep law), Bradbury2018 - JAX composable transformations, Duri2005 - Time-resolved-correlation measurements, Hansen2016 - CMA evolution strategy tutorial, He2024 - Transport coefficient approach (PNAS), He2025 - Bridging microscopic dynamics and rheology (PNAS), Kubo1966 - Fluctuation-dissipation theorem, Lumma2000 - Area detector based photon correlation (+14 more)

### Community 160 - "covariance.py"
Cohesion: 0.12
Nodes (12): test_finalize_rejects_inf_zero_negative_and_missing(), test_gauss_newton_covariance_is_strict(), test_gauss_newton_covariance_matches_nlsq_curve_fit_estimator(), test_robust_scaling_matches_nlsq(), test_rank_checked_covariance_uses_observed_rows_and_the_robust_scale(), finalize_covariance(), gauss_newton_covariance(), hessian_covariance() (+4 more)

### Community 161 - "os"
Cohesion: 0.29
Nodes (7): _problem(), _run(), test_arbitrary_row_order_is_preserved(), test_jax_residual_callback_is_gathered_at_the_chunk_rows(), test_plain_residual_is_evaluated_per_chunk_and_recovers_the_line(), residual(), ydata_of()

### Community 162 - "fit_with_stratified_hybrid_streaming"
Cohesion: 0.10
Nodes (8): _CapturingAdaptiveOptimizerSpy, _FakeStratifiedDataWithSigma, _HierarchicalOptimizerSpy, test_heterodyne_hier_loss_actually_wired_to_sigma_weighted_mse(), test_heterodyne_hier_loss_honors_nonuniform_sigma(), test_laminar_loss_fn_combines_sigma_with_shear_weighting(), test_laminar_loss_fn_honors_nonuniform_sigma(), test_laminar_plain_path_threads_sigma_into_optimizer_fit()

### Community 163 - "homodyne_model.py"
Cohesion: 0.08
Nodes (6): test_module_doctests_pass(), test_nominal_factors_unchanged(), test_overflowing_q_is_a_value_error(), _coerce_bool_flag(), create_physics_factors_from_config_dict(), PhysicsFactors

### Community 164 - "xpcsjax/cli/__init__.py"
Cohesion: 0.07
Nodes (22): test_build_parser_returns_parser(), test_xla_config_threads_roundtrip(), _parse(), test_abbreviations_rejected(), test_constant_mode_missing_frozen_scaling_is_actionable(), test_interactive_eof_aborts_cleanly(), test_nonpositive_or_nonfinite_numeric_rejected(), test_valid_numeric_overrides_still_parse() (+14 more)

### Community 165 - "Iteration"
Cohesion: 0.09
Nodes (9): test_interleaved_emits_keep_queue_order(), send(), test_emitter_stamps_run_id_and_monotonic_seq(), test_fitjob_is_frozen_and_picklable(), test_log_handler_forwards_records_as_loglines(), EventEmitter, BannerLogHandler, QueueLogHandler (+1 more)

### Community 166 - "test_wired_layer2_equals_the_full_data_formula"
Cohesion: 0.25
Nodes (8): test_wired_layer2_equals_the_full_data_formula(), close(), covariance(), fit(), compare(), jit(), reference(), full()

### Community 167 - "test_memory_error_not_retried.py"
Cohesion: 0.08
Nodes (24): test_diagnose_error_convergence_failure_perturbs_zero_param(), test_diagnose_error_convergence_failure_retry_perturbs_zero_param(), test_diagnose_error_matches_nlsq_not_finite_message(), test_diagnose_error_numerical_instability_infinite_bounds_stays_finite(), test_diagnose_error_numerical_instability_resets_to_bounds_center(), test_diagnose_error_unknown_error_perturbs_zero_param(), _model(), _recover() (+16 more)

### Community 168 - "NLSQResult"
Cohesion: 0.03
Nodes (51): R3-A1: R2-A1 — Duplicate-angle diagnostics still mix raw rows and shared slots, _make_failing_adapter(), fit(), test_fallback_does_not_report_discarded_adapter_monitor(), _CaptureAndStopError, _install_capturing_spy(), spy(), test_all_cmaes_config_sites_pin_seed() (+43 more)

### Community 169 - "test_heterodyne_tied_ssr_discriminators.py"
Cohesion: 0.12
Nodes (10): _build_perturbed_tied_model_and_c2(), _recompute_joint_ssr(), test_averaged_mode_tied_fit_ssr_matches_recompute(), test_hybrid_streaming_tied_fit_ssr_matches_recompute(), test_individual_mode_tied_fit_ssr_matches_recompute(), test_numpy_wrapper_fallback_tied_fit_ssr_matches_recompute(), test_per_angle_cmaes_escape_reports_tied_parameters_and_a_self_consistent_cost(), test_stratified_ls_tied_fit_ssr_matches_recompute() (+2 more)

### Community 170 - "classify_option"
Cohesion: 0.25
Nodes (14): _action(), test_choices_become_choices_completion(), test_count_action_is_flag_returns_none(), test_dir_hint_overrides_path(), test_literal_word_hint(), test_path_type_defaults_to_file(), test_plain_value_no_hint_no_choices_is_none_kind(), test_store_false_is_flag_returns_none() (+6 more)

### Community 171 - "sequential.py"
Cohesion: 0.07
Nodes (24): optstrat-B6: Sequential uniform and point-count weighting mix fitted scaling with unused guesses, optstrat-B7: Sequential fits report finite variance for collinear parameters, test_sequential_singular_angle_is_excluded_not_weighted_as_sigma_one(), test_relocated_strip_and_restore_unchanged(), test_all_physical_fixed_hits_zero_free_vector_fast_path(), test_jax_jacobian_returns_real_jacobian_under_jacfwd(), residual(), restore_fixed_parameters() (+16 more)

### Community 172 - "json_serializer"
Cohesion: 0.11
Nodes (12): TestJsonSerializer, io 模块, 入口与启动, 关键依赖与配置, 变更记录 (Changelog), 对外接口, 常见问题 (FAQ), 数据模型 (+4 more)

### Community 173 - "test_physics_nlsq_degenerate_grid.py"
Cohesion: 0.12
Nodes (13): _grid_reference_diffusion(), _grid_reference_shear(), test_diffusion_degenerate_matches_grid(), test_g1_total_propagates_nan_instead_of_flooring_it(), test_shear_degenerate_matches_grid(), test_static_shear_accepts_0d_scalar_t1(), _compute_g1_diffusion_meshgrid(), _compute_g1_shear_meshgrid() (+5 more)

### Community 174 - "test_gradient_monitor.py"
Cohesion: 0.18
Nodes (12): _monitor(), test_check_collapse_after_consecutive_triggers(), test_check_disabled_returns_ok(), test_check_healthy_gradient_is_ok(), test_check_rearms_after_recovery(), test_check_skips_off_interval(), test_check_tracks_best_params(), test_config_defaults() (+4 more)

### Community 175 - "fit_nlsq entry point"
Cohesion: 0.25
Nodes (25): L3 Adaptive CV-based Regularization, analysis_mode (static_isotropic/anisotropic/laminar_flow/two_component), Anti-degeneracy controller (5/4-layer defense), CMA-ES global escape, ConfigManager, fit_nlsq entry point, fixed_parameters / active_parameters, L2 Hierarchical Optimization (+17 more)

### Community 176 - "get_or_create_fitter"
Cohesion: 0.12
Nodes (13): _Scope, test_scoped_fitters_do_not_pin_their_closures(), test_unscoped_cache_api_still_shares_fitters(), _clear_cache(), test_cache_distinct_keys(), test_cache_key_equality(), test_cache_miss_then_hit(), test_clear_model_cache_resets() (+5 more)

### Community 177 - "ndarray"
Cohesion: 0.08
Nodes (9): test_result_dataclass(), callback(), _full_callback(), per_angle_grad(), physical_grad(), physical_loss(), HierarchicalResult, _OptimizeResult (+1 more)

### Community 178 - "plots_view.py"
Cohesion: 0.07
Nodes (11): test_diagonal_residual_traces_diag_against_t1(), test_residual_histogram_renders_and_tolerates_all_nan(), test_residual_map_accepts_array(), test_residuals_vs_fitted_decimates_large_cloud(), test_residuals_vs_fitted_tolerates_all_nan(), _PhiSection, ResidualMapView, DiagonalResidualView (+3 more)

### Community 179 - "test_memory_manager_logging.py"
Cohesion: 0.09
Nodes (9): _make_manager(), test_atexit_cleanup_silences_closed_stream_logging_errors(), test_cleanup_failure_is_logged_at_debug_and_does_not_escape(), test_dead_weak_callback_does_not_crash_pressure_trigger(), test_logged_errors_fallback_reraise_policy_propagates(), test_logged_errors_fallback_shim_reraise_direct(), test_logged_errors_fallback_suppress_policy_swallows(), test_manager_collected_by_refcounting_without_cyclic_gc() (+1 more)

### Community 180 - "test_fit_queue.py"
Cohesion: 0.18
Nodes (11): _queue(), _SlowStop, test_bounded_concurrency_runs_one_at_a_time(), test_cancel_active_frees_slot_and_starts_next(), test_cancel_active_removes_partial_output_dir(), test_cancel_and_shutdown(), test_cancel_does_not_delete_non_per_run_dir(), test_cancel_pending_removes_before_start() (+3 more)

### Community 181 - "generate_nlsq_plots"
Cohesion: 0.11
Nodes (21): _phi_filename(), _png_sha256(), test_c2_exp_shape_mismatch_raises(), test_homodyne_model_no_legacy_plot_methods(), test_invalid_compression_raises(), test_missing_c2_exp_raises(), test_missing_q_raises(), test_orchestrator_closes_all_figures() (+13 more)

### Community 182 - "commands.py"
Cohesion: 0.07
Nodes (17): test_heterodyne_evaluator_is_a_point_evaluator(), test_heterodyne_evaluator_returns_per_angle_meshgrid(), test_homodyne_evaluator_is_a_point_evaluator(), test_homodyne_evaluator_matches_compute_g2_scaled(), _make_single_chunk_chunked(), _params14(), test_engine_takes_scattered_branch_and_matches_grid(), eval_scattered() (+9 more)

### Community 183 - "hybrid_streaming"
Cohesion: 0.10
Nodes (21): chunk_size, cost_increase_tolerance, enable, enable_adaptive_warmup_lr, enable_cost_guard, enable_step_clipping, enable_warm_start_detection, gauss_newton_max_iterations (+13 more)

### Community 185 - "test_loader_config_sections_f29_f30.py"
Cohesion: 0.18
Nodes (11): _config(), _load(), _synthetic_data(), test_export_flag_off_creates_no_quality_report_dir(), test_export_flag_on_writes_quality_report(), test_nested_reporting_overrides_flat_flag(), test_null_config_sections_do_not_crash(), test_null_experimental_data_is_rejected_cleanly() (+3 more)

### Community 186 - "save_nlsq_json_files"
Cohesion: 0.11
Nodes (6): TestSaveNlsqJsonFiles, boom(), _sanitize_float(), sibling_tmp_path(), _atomic_json_dump(), save_nlsq_json_files()

### Community 187 - "test_cache_q_validation.py"
Cohesion: 0.16
Nodes (14): _angle_hash(), _loader_with_q(), _meta(), test_angle_filtering_mismatch_is_rejected(), test_cache_missing_a_setting_is_stale(), test_dt_mismatch_is_a_stale_cache_not_a_failed_load(), test_dt_mismatch_is_rejected(), test_dt_that_differs_in_the_last_bit_is_rejected() (+6 more)

### Community 188 - "test_config_jax_free.py"
Cohesion: 0.29
Nodes (6): _imports_jax(), _probe_import(), test_importing_config_does_not_load_jax(), test_importing_parameter_manager_does_not_load_jax(), test_importing_registry_and_types_does_not_load_jax(), test_parameter_validation_still_works_after_lazy_import()

### Community 189 - "test_validation_branches.py"
Cohesion: 0.26
Nodes (14): _result(), test_fit_quality_acceptable_band_logged(), test_fit_quality_cmaes_max_restarts_warns(), test_fit_quality_cmaes_other_reason_passes(), test_fit_quality_condition_number_ok_via_pcov_fallback(), test_fit_quality_condition_number_too_high(), test_fit_quality_convergence_failed(), test_fit_quality_convergence_ok() (+6 more)

### Community 190 - "hybrid_streaming"
Cohesion: 0.10
Nodes (21): chunk_size, cost_increase_tolerance, enable, enable_adaptive_warmup_lr, enable_cost_guard, enable_step_clipping, enable_warm_start_detection, gauss_newton_max_iterations (+13 more)

### Community 191 - "test_debug_audit_regressions.py"
Cohesion: 0.06
Nodes (14): _make_aps_old_hdf5(), test_aps_old_quality_filter_guards_allocation_before_accumulation(), test_aps_old_zero_selection_raises(), test_combine_angle_results_excludes_nonfinite_covariance(), test_combine_angle_results_per_parameter_precision_dominates(), test_fallback_no_recovery_reports_failed_on_stagnation(), fake_curve_fit(), test_get_group_indices_scaling_resolves() (+6 more)

### Community 192 - "nlsq/validation.py"
Cohesion: 0.09
Nodes (17): test_classify_parameter_status_all_three_states(), test_validate_bounds_consistency_upper_length_mismatch(), test_validate_initial_params_within_bounds_direct(), test_validate_no_nan_inf_with_iteration_and_context(), test_validate_optimized_params_below_lower(), test_validate_bounds_consistency_accepts_sorted_bounds(), test_validate_bounds_consistency_rejects_inverted_or_misshaped(), test_validate_no_nan_inf_accepts_finite() (+9 more)

### Community 193 - "run_fit"
Cohesion: 0.11
Nodes (19): test_run_fit_attaches_fit_quality_laminar_flow_end_to_end(), _cm(), test_run_fit_applies_overrides(), test_run_fit_raises_on_unexpected_return_type(), test_run_fit_returns_result_and_emits_started(), test_run_fit_threads_on_iteration_into_iteration_events(), test_run_fit_unwraps_best_when_not_optimization_result(), gui 模块 (+11 more)

### Community 195 - "LHS multistart"
Cohesion: 0.18
Nodes (18): LHS multistart, AntiDegeneracyController (L1-L5), fit_nlsq, fit_nlsq_multi_phi, NLSQ adapters (CurveFit, trust-region), select_nlsq_strategy, StratifiedResidualFunctionJIT, Anti-Degeneracy Defense (per iteration) (+10 more)

### Community 196 - "Memory-Aware Strategy Routing"
Cohesion: 0.13
Nodes (13): Advanced Topics index, JAX Environment Configuration, NLSQStrategy.HYBRID_STREAMING, NLSQStrategy.OUT_OF_CORE, NLSQStrategy.STANDARD (in-memory), Memory-Aware Strategy Routing, OptimizationResult, Development index (+5 more)

### Community 197 - "test_no_pickle_loads.py"
Cohesion: 0.19
Nodes (7): _find_violations(), _is_np_load(), _iter_source_files(), test_guard_can_detect_a_violation(), test_guard_flags_nonliteral_allow_pickle(), test_guard_passes_on_safe_call(), test_no_unsafe_np_load_calls()

### Community 198 - "hybrid_streaming"
Cohesion: 0.10
Nodes (21): chunk_size, cost_increase_tolerance, enable, enable_adaptive_warmup_lr, enable_cost_guard, enable_step_clipping, enable_warm_start_detection, gauss_newton_max_iterations (+13 more)

### Community 199 - "test_post_install.py"
Cohesion: 0.10
Nodes (29): test_detect_shell_type_from_env(), test_detect_shell_type_unknown_via_psutil_match(), test_detect_shell_type_unknown_when_probe_raises(), test_get_venv_path_conda_fallback(), test_get_venv_path_prefers_virtual_env(), test_get_venv_path_sys_prefix_fallback(), test_install_completion_activation_routes(), test_install_completion_activation_skips_outside_venv() (+21 more)

### Community 200 - "test_hybrid_streaming_retry.py"
Cohesion: 0.14
Nodes (11): _AlwaysFailsOptimizer, _enable(), _FlakyOptimizer, _logger(), _residual_fn(), test_config_multipliers_apply_from_original_each_attempt(), factory(), test_non_recoverable_exception_propagates_without_retry() (+3 more)

### Community 201 - "test_layer5_gating.py"
Cohesion: 0.16
Nodes (7): _make_controller(), test_default_no_mode_keeps_all_layers_active(), test_heterodyne_synonym_also_inactive(), test_other_four_layers_active_for_heterodyne(), test_shear_layer_active_for_laminar_flow(), test_shear_layer_inactive_for_heterodyne(), test_shear_layer_inactive_for_static()

### Community 202 - "hybrid_streaming"
Cohesion: 0.10
Nodes (21): chunk_size, cost_increase_tolerance, enable, enable_adaptive_warmup_lr, enable_cost_guard, enable_step_clipping, enable_warm_start_detection, gauss_newton_max_iterations (+13 more)

### Community 203 - "compute_diagonal_overlay_stats"
Cohesion: 0.09
Nodes (18): test_diagonal_overlay_out_of_bounds_raises(), test_diagonal_overlay_rmse_matches_manual(), test_diagonal_overlay_shapes_match(), test_diagonal_overlay_variance_ignores_single_inf(), test_compute_diagonal_overlay_stats_shape_mismatch_raises(), should_use_datashader(), viz 模块, 入口与启动 (+10 more)

### Community 204 - "main.py"
Cohesion: 0.09
Nodes (21): cli-B3: `--threads 2` aborts JAX backend initialization, _config(), _run(), test_missing_setting_fails_instead_of_using_a_default(), test_obsolete_temporal_section_is_not_a_fallback(), test_unsupported_frame_step_fails_without_a_figure(), test_valid_config_still_renders_a_figure(), validate_args() (+13 more)

### Community 205 - "load_xpcs_data"
Cohesion: 0.25
Nodes (8): AdvancedMemoryManager, DataQualityController, load_xpcs_data, service.data, Fitting Workflow Diagram, load_xpcs_data, Raw C2 data + mode config, Raw C2 data + mode config

### Community 206 - "NLSQ CurveFit (trust-region least squares)"
Cohesion: 0.13
Nodes (18): L4 Gradient Collapse Monitoring, L5 Shear-Sensitivity Weighting (laminar_flow only), cli (argparse), generate_nlsq_plots, gui.ipc.worker, MainWindow (PySide6 workbench), OptimizationResult, service.fit (+10 more)

### Community 207 - "test_stratified_max_iter_grading.py"
Cohesion: 0.21
Nodes (7): _good_chi2_inputs(), test_converged_status_is_never_downgraded(), test_genuine_failure_stays_failed(), test_grading_is_numerics_safe(), test_max_nfev_with_good_chi2_grades_max_iter_via_reason_string(), test_max_nfev_with_good_chi2_grades_max_iter_via_status(), _wrapper()

### Community 208 - "test_large_tier_dropped_chunks.py"
Cohesion: 0.14
Nodes (16): _break_first_chunk(), _chunked(), _model(), _run(), test_a_dropped_chunk_is_not_retried_on_the_same_tier(), test_incompatible_nlsq_internals_stay_loud_and_are_not_retried(), broken_capture(), spy_call_tier() (+8 more)

### Community 210 - "parameter_utils.py"
Cohesion: 0.03
Nodes (53): fixture_data(), _polynomial_residual(), test_compute_jacobian_stats_handles_broken_residual(), test_compute_jacobian_stats_returns_jtj_and_norms(), _count_with_full_sorts(), test_row_count_in_blocks_is_identical(), test_row_count_maps_unsorted_angles_to_sorted_sigma_slabs(), _quantile_flat() (+45 more)

### Community 211 - "_cmaes_keep_best_over_seeds"
Cohesion: 0.22
Nodes (11): _data_ssr(), _result(), test_all_failed_returns_first_with_inf_ssr(), test_failed_runs_are_deprioritized_but_never_lose_a_result(), run(), test_joint_escape_runs_n_seeds_distinct_draws(), _fake_cmaes(), test_keeps_lowest_ssr_across_seeds() (+3 more)

### Community 212 - "optimization/test_validation.py"
Cohesion: 0.11
Nodes (19): test_validate_covariance_rejects_non_finite(), test_validate_result_consistency_low_and_high_still_pass(), _make_result(), test_classify_quality_flag_maps_band_to_qualityflag(), test_validate_array_dimensions_accepts_matching_shapes(), test_validate_array_dimensions_rejects_empty_and_mismatched(), test_validate_covariance_accepts_symmetric_finite_positive_diag(), test_validate_covariance_rejects_negative_diagonal() (+11 more)

### Community 213 - "capture_dropped_chunks"
Cohesion: 0.08
Nodes (29): _as_dict(), _break_chunk(), chunk_fit(), large(), _chunked_fit(), _large_inputs(), _OneEvaluation, _small_chunked_fit() (+21 more)

### Community 214 - "._configure_impl"
Cohesion: 0.11
Nodes (5): test_resolve_level(), _find_managed_handler(), _resolve_level(), _resolve_level_or(), _resolve_log_file_path()

### Community 215 - "PhiAngleFilter"
Cohesion: 0.13
Nodes (6): test_legacy_phi_filter_vectorized_path_honours_the_seam(), test_phi_angle_filter_matches_raw_360_convention_angle(), test_data_b12(), filter_phi_angles(), _normalize_target_ranges(), PhiAngleFilter

### Community 216 - "test_layer_gate_wiring.py"
Cohesion: 0.23
Nodes (5): _build(), test_from_config_accepts_analysis_mode_kwarg(), test_layer5_active_for_laminar_flow(), test_layer5_active_when_lineage_omitted(), test_layer5_gated_off_for_two_component()

### Community 217 - "test_artifact_file_modes_m4.py"
Cohesion: 0.27
Nodes (3): _make_npz_arrays(), TestSaveNlsqNpzFile, save_nlsq_npz_file()

### Community 218 - "agy position — round 2"
Cohesion: 0.18
Nodes (10): test_log_hint_emits_actionable_cmaes_message(), test_log_hint_robust_to_missing_attributes(), test_log_hint_silent_when_escape_already_enabled(), test_log_hint_silent_when_fit_succeeded(), test_no_hint_when_cmaes_already_enabled(), test_no_hint_when_fit_succeeded(), test_no_hint_when_multistart_already_enabled(), test_should_hint_when_failed_and_no_escape() (+2 more)

### Community 219 - "test_two_component_observation_counts.py"
Cohesion: 0.13
Nodes (8): one_cpu(), test_auto_selection_is_capped_by_affinity(), test_explicit_count_is_preserved(), test_portable_fallback_without_affinity_api(), 对外接口, _allowed_cpu_count(), configure_cpu_threading(), detect_cpu_info()

### Community 220 - "test_stratification_chunk_size_settings.py"
Cohesion: 0.16
Nodes (11): _config(), test_homodyne_stratified_ls_placeholder_covariance_keeps_the_held_zeros(), test_heterodyne_stratification_block_takes_the_default_for_a_bad_chunk_size(), test_homodyne_nlsq_config_takes_the_default_for_a_bad_chunk_size(), test_public_fit_reads_a_malformed_imbalance_threshold_as_the_default(), test_safe_positive_int(), test_stale_memory_threshold_key_is_ignored_and_memory_fraction_routes(), test_stratification_switches_parse_quoted_booleans() (+3 more)

### Community 221 - "test_equal_bounds_direct_calls.py"
Cohesion: 0.06
Nodes (53): _fit(), test_all_diagonal_data_is_rejected(), test_diagonal_only_perturbation_changes_nothing(), test_missing_config_dt_is_never_defaulted(), test_reduced_chi2_denominator_counts_only_off_diagonal_rows(), test_direct_wrapper_fit_needs_the_configured_gap_for_laminar_flow(), _direct_fit(), _direct_wrapper_call() (+45 more)

### Community 223 - "select_nlsq_strategy"
Cohesion: 0.11
Nodes (15): test_perf_select_strategy_10k_points(), test_perf_select_strategy_10m_points(), _strategy_name(), test_large_data_with_tight_threshold_escalates(), test_memory_fraction_clamped_to_valid_range(), test_n_params_zero_yields_zero_peak_and_standard(), test_out_of_core_isolated_from_hybrid_streaming(), test_router_executes_without_exception_for_typical_inputs() (+7 more)

### Community 224 - "ResultBuilder"
Cohesion: 0.06
Nodes (11): Non-blocking notes, _builder(), test_iterations_defaults_to_zero_without_nfev_fallback(), test_iterations_prefers_explicit_iterations_key_over_default(), test_iterations_uses_nit_not_nfev(), compute_quality_metrics(), compute_uncertainties(), determine_convergence_status() (+3 more)

### Community 225 - "quality_controller.py"
Cohesion: 0.07
Nodes (20): _baseline_config(), test_controller_exposes_stage_enum_via_attribute(), test_controller_instantiates_from_config_dict(), test_create_quality_controller_factory_returns_controller(), test_quality_config_defaults(), test_quality_config_from_dict_reads_quality_control_section(), test_quality_config_from_empty_dict_uses_defaults(), test_quality_levels_are_valid_validation_levels() (+12 more)

### Community 226 - "numpy"
Cohesion: 0.02
Nodes (112): R4-A3, Anything the plan missed, Item 1 — R4-A3: zero-weight rows in the heterodyne joint covariance DOF, R4-A3 (A), What to look for, _linear_residual_fn(), test_averaged_mode_now_wires_the_keep_better_floor(), _spy() (+104 more)

### Community 227 - "test_out_of_core_route.py"
Cohesion: 0.14
Nodes (10): optrest-B3: Out-of-core reduced chi-squared counts configured frozen scaling even when scaling was fitted, _canned_ooc(), _canned_ooc_counting(), fit(), _FakeConfig, _NullLogger, _run(), test_laminar_mode_constant_token_is_not_pinned() (+2 more)

### Community 228 - "_logger_that_raises_on_log"
Cohesion: 0.12
Nodes (3): _logger_that_raises_on_log(), TestLogCallsNeverRaise, boom()

### Community 229 - "_laminar_pairing"
Cohesion: 0.19
Nodes (9): _assert_pairs_with_reference(), _laminar_pairing(), _real_result(), _roll_scaling(), test_homodyne_clamped_window_pairs_through_the_real_evaluator(), test_homodyne_filtered_rows_pair_through_the_real_evaluator(), test_homodyne_repeated_angle_pairs_through_the_real_evaluator(), test_homodyne_unsorted_angles_pair_through_the_real_evaluator() (+1 more)

### Community 230 - "FitOverrides"
Cohesion: 0.16
Nodes (14): _cm(), test_max_iterations_is_coerced_to_int(), test_multistart_sets_nested_enable_and_n_starts(), test_non_dict_config_is_noop(), test_none_fields_write_nothing(), test_tolerance_relaxes_ftol_xtol_and_gtol_together(), test_verbose_quiet_mapping(), _apply() (+6 more)

### Community 231 - "build_heterodyne_stratified_data"
Cohesion: 0.04
Nodes (48): optstrat-B8: Hierarchical streaming accepts covariance with a negative variance direction, test_sequential_fit_rejects_ambiguous_scaling_length_before_solving(), test_sequential_public_fit_shares_the_default_scalar_scaling_across_angles(), _make_synthetic_heterodyne(), test_build_hybrid_streaming_result(), test_build_hybrid_streaming_result_dof_fallback_on_missing_varying_names(), test_build_hybrid_streaming_result_genuine_failure_stays_failed_poor(), test_build_hybrid_streaming_result_honours_nested_covariance_placeholder() (+40 more)

### Community 232 - "cmaes"
Cohesion: 0.07
Nodes (30): auto_select, data_chunk_size, diagonal_filtering, enable, max_generations, max_restarts, memory_limit_gb, nlsq_warmstart (+22 more)

### Community 233 - "test_logging.py"
Cohesion: 0.09
Nodes (21): ioviz-B5: Failure to open the optional log file can abort the CLI before fitting, ioviz-B7: Removing managed log handlers leaves host logging disconnected, test_configure_creates_rotating_file_handler(), test_configure_disables_propagation_when_handler_installed(), test_configure_from_dict_filename_auto_generated(), test_configure_from_dict_filename_timestamp_placeholder(), test_configure_from_dict_filename_without_run_id_placeholder(), test_configure_from_dict_null_file_values_use_defaults() (+13 more)

### Community 234 - "TestChiSquaredZeroSigma"
Cohesion: 0.15
Nodes (6): TestChiSquaredZeroSigma, test_backend_compute_chi_squared_rejects_bad_inputs_and_keeps_autodiff(), test_core_b5(), chi2(), compute_chi_squared(), validate_public_time_inputs()

### Community 235 - "cmaes"
Cohesion: 0.07
Nodes (30): auto_select, data_chunk_size, diagonal_filtering, enable, max_generations, max_restarts, memory_limit_gb, nlsq_warmstart (+22 more)

### Community 236 - "_resolve_color_limits"
Cohesion: 0.33
Nodes (7): test_all_nan_returns_fallback(), test_empty_matrix_returns_fallback(), test_flat_constant_matrix_returns_widened_range(), test_normal_data_returns_percentile_limits(), test_percentile_clamp_excludes_outliers(), test_returns_floats_not_numpy_scalars(), _resolve_color_limits()

### Community 237 - "cmaes"
Cohesion: 0.07
Nodes (30): auto_select, data_chunk_size, diagonal_filtering, enable, max_generations, max_restarts, memory_limit_gb, nlsq_warmstart (+22 more)

### Community 238 - "completion.sh"
Cohesion: 0.34
Nodes (13): _filedir(), _init_completion(), mapfile(), completion.sh script, _xpcsjax(), _xpcsjax_cleanup(), _xpcsjax_config(), _xpcsjax_config_xla() (+5 more)

### Community 239 - "test_docs_structure.py"
Cohesion: 0.21
Nodes (6): ADR 0001: Automated structural doc-coverage check, _missing_api_pages(), test_every_submodule_has_an_api_page(), test_excluded_packages_are_real_submodules(), test_missing_api_pages_detects_a_gap(), _top_level_submodules()

### Community 240 - "heterodyne_engine_route.py"
Cohesion: 0.16
Nodes (11): _fake_sequential(), _build_sequential_laminar_fit(), test_block_honest_active_from_streaming_info(), test_block_inactive_for_stratified_controller_only_info(), test_block_markers_when_no_info(), test_mapper_drives_streaming_L3_L4(), test_sequential_laminar_emits_symmetric_activation_keys(), _fake_sequential() (+3 more)

### Community 241 - "test_ooc_review_fixes.py"
Cohesion: 0.16
Nodes (10): _Captured, _Abort, _done(), _FakeExecutor, _pool(), _reversed_as_completed(), test_compute_accumulators_returns_chunk_order(), test_compute_chi2_reduces_in_chunk_order() (+2 more)

### Community 242 - "test_freeze_safety.py"
Cohesion: 0.10
Nodes (8): _extract_collect_all_names(), test_collect_all_extraction_ignores_comment_text(), test_main_calls_freeze_support_before_qapplication(), test_pyinstaller_spec_covers_runtime_deps(), test_controller_instantiates_with_minimal_config(), test_controller_source_references_all_layers(), test_driver_accepts_anti_degeneracy_dict_param(), test_streaming_function_routes_through_static_pin_helper()

### Community 243 - "nlsq"
Cohesion: 0.13
Nodes (15): ftol, gtol, loss, max_nfev, verbose, x_scale, xtol, optimization (+7 more)

### Community 244 - "ParameterSpace"
Cohesion: 0.14
Nodes (3): test_from_config_rejects_inf_bound(), test_from_config_rejects_nan_bound(), ParameterSpace

### Community 245 - "test_post_install_fish.py"
Cohesion: 0.36
Nodes (7): _appended_block(), _make_fake_venv(), test_fish_activation_is_idempotent(), test_fish_activation_missing_script_returns_false(), test_fish_activation_resolves_conda_prefix(), test_generated_fish_block_parses(), _install_xla_fish_activation()

### Community 246 - "cmaes"
Cohesion: 0.18
Nodes (11): enable, max_generations, max_restarts, popsize, restart_strategy, sigma, tol_fun, tol_x (+3 more)

### Community 247 - "read_c2_preview"
Cohesion: 0.09
Nodes (22): _make_h5(), test_c2_preview_missing_dataset_returns_none(), test_c2_preview_missing_group_returns_none(), test_c2_preview_nested_group_at_key_returns_none(), test_c2_preview_preserves_integer_diagonal(), test_c2_preview_reconstructs_group_half_matrix(), test_c2_preview_slices_and_downsamples(), test_c2_preview_unknown_type_group_path_returns_none() (+14 more)

### Community 248 - "test_debug_audit_2026_08_05.py"
Cohesion: 0.10
Nodes (15): test_advanced_memory_manager_collected_without_gc_sweep(), test_apply_angle_filtering_explicit_none_values_do_not_crash(), test_validate_numeric_range_rejects_nan_when_wrapped_and_unbounded(), test_validate_numeric_range_rejects_nan_with_require_positive(), test_validate_positive_value_rejects_nan(), test_huge_int_is_reported_not_raised(), test_text_and_nonnumeric_bounds_are_reported_not_raised(), test_validate_by_rules_accepts_wrapped_phi_range() (+7 more)

### Community 249 - "json"
Cohesion: 0.19
Nodes (11): test_save_results_survives_1200_chunks(), _Cfg, _result(), test_merge_fitted_c2_adds_axis_when_save_was_not_given_phi(), test_not_written_for_two_component_or_without_phi(), test_npz_and_json_carry_repeated_phi_in_slot_order(), test_npz_and_json_carry_sorted_scaling_phi(), _nested() (+3 more)

### Community 250 - "AdaptiveRegularizer"
Cohesion: 0.07
Nodes (23): _make(), test_auto_and_absolute_modes_both_finite(), test_disabled_returns_zero(), test_jax_path_finite_gradient_at_zero_mean_group(), test_jax_path_matches_numpy_fallback_at_zero_mean_group(), test_nonfinite_params_return_inf(), test_out_of_range_group_is_skipped_not_crash(), test_relative_mode_gradient_is_finite_for_a_uniform_group() (+15 more)

### Community 252 - "maps.py"
Cohesion: 0.09
Nodes (10): test_c2_levels_clamp_to_unit_band(), test_residual_levels_are_symmetric_about_zero(), test_time_rect_none_on_degenerate_axes(), _apply_colormap(), _c2_levels(), _leading_dim_matches(), _residual_levels(), _resolve_colormap() (+2 more)

### Community 253 - "test_heterodyne_config_bounds_override.py"
Cohesion: 0.17
Nodes (7): _resolved_bounds(), test_initial_parameters_flat_values_alias_canonical_collision_rejected(), test_parameter_space_bounds_alias_canonical_collision_rejected(), test_parameter_space_bounds_default_unchanged_without_override(), test_parameter_space_bounds_override_phi0_het_translation(), test_parameter_space_bounds_override_v_beta_negative(), test_parameter_space_bounds_unknown_name_is_skipped()

### Community 254 - "pathlib"
Cohesion: 0.08
Nodes (9): test_template_has_no_live_removed_keys(), _walk(), test_template_still_loads(), test_oom_message_is_friendly(), test_plain_message_passthrough(), test_traceback_is_summarized_with_details_retained(), present_failure(), repolish() (+1 more)

### Community 255 - "All-modules registry page"
Cohesion: 0.18
Nodes (10): All-modules registry page, xpcsjax.cli, xpcsjax.config, xpcsjax.core, xpcsjax.data, xpcsjax.device, xpcsjax.optimization.nlsq, xpcsjax.runtime.shell (+2 more)

### Community 256 - "test_homodyne_compute_c2_empty_batch.py"
Cohesion: 0.24
Nodes (7): _debug_caplog(), _model(), test_empty_phi_batch_returns_empty_array(), test_empty_phi_batch_with_debug_logging_enabled(), test_nonempty_result_and_debug_range_log(), fill_instrument_settings(), template_config()

### Community 257 - "_Cfg"
Cohesion: 0.16
Nodes (11): test_hybrid_streaming_follows_input_angle_order(), _R, _Cfg, _install_model_stub(), test_cmaes_precedence_over_hybrid(), test_flat_multistart_precedence_over_hybrid(), test_flat_multistart_skips_engine_route_on_auto_budget(), test_flat_multistart_skips_stratified_ls() (+3 more)

### Community 258 - "load_result_summary"
Cohesion: 0.10
Nodes (16): _summary(), test_finishing_active_run_does_not_clobber_selected_run(), test_finishing_run_still_shown_when_nothing_else_selected(), test_fit_log_cleared_between_runs_and_on_close(), test_inspector_tolerates_non_dict_diagnostics(), test_loader_coerces_null_diagnostics_to_dict(), _window(), test_load_result_summary_corrupt_json_returns_none() (+8 more)

### Community 259 - "Bugs"
Cohesion: 0.17
Nodes (11): Bugs, Codex review — shard optwrap, Files read, Non-blocking notes, optwrap-B10: Homodyne routing ignores the configured memory budget, optwrap-B1: The standard wrapper fits unsorted observations against the wrong angles, optwrap-B2: Unsorted angle input swaps per-angle uncertainty weights, optwrap-B4: Averaged-mode covariance uses the compressed solver denominator (+3 more)

### Community 260 - "ResultPresenter"
Cohesion: 0.10
Nodes (3): _BundleLoadSignals, _BundleLoadTask, ResultPresenter

### Community 261 - "InputValidator"
Cohesion: 0.17
Nodes (7): test_input_validator_bounds_inconsistent_and_out_of_range(), test_input_validator_dimension_mismatch_recorded(), test_input_validator_errors_property_is_copy(), test_input_validator_non_strict_returns_false_and_records_errors(), test_input_validator_passes_on_clean_input(), test_input_validator_strict_raises_on_bad_input(), InputValidator

### Community 262 - "ResultValidator"
Cohesion: 0.18
Nodes (6): test_result_validator_consistency_failure_recorded(), test_result_validator_happy_path_true(), test_result_validator_strict_raises_out_of_bounds(), test_result_validator_warnings_property_is_copy(), test_result_validator_records_warnings_for_bad_covariance(), ResultValidator

### Community 264 - "test_explicit_averaged_mode_parity.py"
Cohesion: 0.18
Nodes (6): _source_of(), test_controller_accepts_explicit_averaged(), test_controller_existing_tokens_unchanged(), resolved(), test_controller_rejects_unknown_token(), test_hybrid_streaming_routes_through_shared_resolver()

### Community 265 - "viz/conftest.py"
Cohesion: 0.27
Nodes (7): _agg_backend(), converged_heterodyne_result(), heterodyne_model(), homodyne_model(), minimal_homodyne_config(), synthetic_multi_angle_data(), synthetic_single_angle_data()

### Community 266 - "fit_nlsq"
Cohesion: 0.20
Nodes (9): fit_nlsq, load_xpcs_data, OptimizationResult, fit_nlsq, OptimizationResult, heterodyne_views.per_angle_chi2, heterodyne_views.reconstruct_per_angle_scaling, ConfigManager (+1 more)

### Community 267 - "heterodyne_physics_validators.py"
Cohesion: 0.11
Nodes (16): test_cross_parameter_fraction_sum_exceeds_unity(), test_cross_parameter_offset_ref_below_threshold_no_violation(), test_cross_parameter_offset_ref_dominance_negative(), test_cross_parameter_offset_ref_dominance_positive(), test_cross_parameter_offset_sample_dominance_negative(), test_cross_parameter_valid_fractions(), test_f3_negative_registry_value_is_valid_and_out_of_window_is_error(), test_single_parameter_flags_negative_diffusion() (+8 more)

### Community 268 - "test_run_controller.py"
Cohesion: 0.29
Nodes (4): test_cancel_confirmed_yes_proceeds(), test_cancel_declined_no_does_not_cancel(), test_cancel_no_selection_shows_message_not_queue_cancel(), _window_with_queued_run()

### Community 269 - "_direct"
Cohesion: 0.13
Nodes (13): _bounds(), _direct(), _RecordingLogger, test_averaged_start_reaches_the_solver_and_is_labelled(), test_custom_groups_with_layer_3_off_are_whitened(), test_frozen_scaling_has_no_monitor(), test_monitor_that_saw_nothing_is_not_reported(), test_other_routes_keep_the_flat_sigma() (+5 more)

### Community 270 - "file"
Cohesion: 0.10
Nodes (21): colors, enabled, format, level, backup_count, enabled, filename, format (+13 more)

### Community 271 - "quality_control"
Cohesion: 0.11
Nodes (19): quality_control, auto_repair, cache_validation_results, enable_filtering_validation, enable_final_validation, enable_preprocessing_validation, enable_raw_validation, enabled (+11 more)

### Community 272 - "test_lazy_imports.py"
Cohesion: 0.18
Nodes (5): tests/characterization shard, test_env_setup_mirrors_homodyne(), test_heterodyne_model_exported(), test_public_exports_phase4(), test_top_level_import_does_not_load_jax()

### Community 273 - "对外接口"
Cohesion: 0.12
Nodes (17): ioviz-B6: Nested log contexts overwrite inherited fields with `Ellipsis`, homodyne_config(), homodyne_model(), homodyne_result(), multi_angle_data(), _restore_xpcsjax_logger(), test_ioviz_b4(), test_ioviz_b5() (+9 more)

### Community 275 - "test_phase5_model_function_modes.py"
Cohesion: 0.30
Nodes (7): _data_obj(), _make_fn(), _phys(), test_averaged_equals_individual_when_uniform(), test_averaged_vector_runs_and_broadcasts(), test_constant_vector_runs_physics_only(), test_individual_vector_runs()

### Community 276 - "model_adapter.PointEvaluator"
Cohesion: 0.25
Nodes (8): heterodyne_engine_route.fit_two_component_via_engine, model_adapter.HeterodynePointEvaluator, model_adapter.HeterodynePointwiseEvaluator, model_adapter.HomodynePointEvaluator, model_adapter.PointEvaluator, StratifiedResidualFunctionJIT, coverage.run omit list (engine orchestration files), tests/optimization shard

### Community 277 - "physics_validators.py"
Cohesion: 0.13
Nodes (5): test_physics_validator_reports_integer_beyond_float_range(), ConstraintRule, ConstraintSeverity, is_non_finite(), get_constraint_summary()

### Community 278 - "quality_control"
Cohesion: 0.11
Nodes (19): quality_control, auto_repair, cache_validation_results, enable_filtering_validation, enable_final_validation, enable_preprocessing_validation, enable_raw_validation, enabled (+11 more)

### Community 279 - "instrument_settings.py"
Cohesion: 0.22
Nodes (9): test_integer_too_large_for_float_is_invalid_not_an_exception(), _as_mapping(), _blank(), instrument_problems(), integer(), number(), _is_number(), _lookup() (+1 more)

### Community 280 - "HeterodynePhysicsAdapter"
Cohesion: 0.05
Nodes (12): test_heterodyne_residual_needs_the_configuration_and_ignores_a_data_dt(), TestHeterodyneComputeG1MultiPhi, TestHeterodyneComputeResidual, test_analysis_mode_is_two_component(), test_default_params_length_14(), test_is_physics_model(), test_model_constructible_via_from_config(), test_param_bounds_match_docs() (+4 more)

### Community 281 - "NLSQStrategy"
Cohesion: 0.15
Nodes (6): _grep_callers(), _streaming_size_for_threshold(), test_homodyne_and_heterodyne_routers_both_escalate_to_streaming(), test_hybrid_streaming_triggers_when_index_exceeds_threshold(), test_select_strategy_is_reached_from_production_code(), NLSQStrategy

### Community 282 - "Review request: xpcsjax PR #81 (draft)"
Cohesion: 0.20
Nodes (9): Closed-as-intended items you dispute, <codex|agy> review of PR #81, F1: <one-line claim>, Findings, Report format (your file is named in the message that sent you here), Review request: xpcsjax PR #81 (draft), Rules, Verdict (+1 more)

### Community 283 - "test_stratified_ls_averaged_covariance_transform.py"
Cohesion: 0.25
Nodes (3): _broadcast_jacobian_transform(), test_hand_computed_n_phi2_n_physical1(), test_source_no_longer_uses_identity_diagonal_shortcut()

### Community 284 - "log_phase"
Cohesion: 0.10
Nodes (12): test_reused_decorator_logs_under_each_functions_module(), f(), test_log_phase_never_raises_when_memory_probe_fails(), test_get_memory_gb_returns_float_on_linux(), test_log_calls_logs_and_reraises_exception(), test_log_calls_logs_entry_exit_with_args_and_result(), test_log_calls_skips_when_level_disabled(), test_log_phase_logs_start_and_completion() (+4 more)

### Community 286 - "plot_nlsq_fit Baseline Figure (NLSQ Fit Results, 3-panel two-time C2)"
Cohesion: 0.43
Nodes (8): Reduced chi-squared goodness-of-fit (chi2_red = 0.906), Experimental Data panel (C2 heatmap), plot_nlsq_fit Baseline Figure (NLSQ Fit Results, 3-panel two-time C2), Fitted Model panel (NLSQ C2 heatmap), plot_nlsq_fit visualization function, NLSQ curve fit (XPCS correlation fit), Residuals panel (data minus model, diverging colormap), Two-time correlation C2(t1,t2) at phi=45 deg

### Community 287 - "NLSQ Residual Diagnostics Baseline (phi=45deg)"
Cohesion: 0.32
Nodes (8): Diagonal Residuals vs Time, NLSQ Residual Diagnostics Baseline (phi=45deg), NLSQ Fit (residual source), plot_residual_map (viz function), Residual Distribution with Normal Overlay, Two-Time Residual Map (t1 vs t2 heatmap), Residuals vs Fitted Value, Matplotlib Baseline Image Validation

### Community 288 - "xpcsjax.cli.plot_dispatch"
Cohesion: 0.25
Nodes (8): xpcsjax.cli.config_handling, xpcsjax.cli.data_pipeline, xpcsjax.cli.optimization_runner, plot_backend.resolve_plots_dir, plot_backend.should_use_datashader, xpcsjax.cli.plot_dispatch, plot_families.simulated.resolve_phi_angles_for_sim, xpcsjax.cli.result_saving

### Community 289 - "xpcsjax.optimization.nlsq.fit_nlsq"
Cohesion: 0.25
Nodes (8): CMAESWrapper, xpcsjax.optimization.nlsq.fit_nlsq, core.fit_nlsq_cmaes, core.fit_nlsq_jax, core.fit_nlsq_multistart, NLSQStrategy, select_nlsq_strategy, StrategyDecision

### Community 290 - "physics.py"
Cohesion: 0.15
Nodes (8): test_integer_beyond_float_range_is_a_violation_with_short_text(), test_jax_tracer_skip_is_preserved(), f(), test_numeric_inputs_unchanged(), test_text_parameter_is_a_violation(), validate_parameters(), validate_parameters_detailed(), ValidationResult

### Community 292 - "QualityControlStage"
Cohesion: 0.26
Nodes (10): _previous(), test_filtered_retention_follows_the_prefilter_count(), test_identical_input_and_context_is_still_a_cache_hit(), test_no_hash_when_caching_and_lookup_are_off(), test_preprocessed_fidelity_follows_previous_result_context(), test_repaired_result_is_not_replayed_from_cache(), test_reused_controller_does_not_return_stale_pass_for_changed_fields(), _minimal_data() (+2 more)

### Community 293 - "file"
Cohesion: 0.10
Nodes (21): colors, enabled, format, level, backup_count, enabled, filename, format (+13 more)

### Community 294 - "FitQualityConfig"
Cohesion: 0.19
Nodes (8): test_classify_fit_quality_bands(), test_classify_fit_quality_respects_custom_thresholds(), test_fit_quality_config_defaults_match_homodyne(), test_fit_quality_config_from_dict_falls_back_on_missing_keys(), test_fit_quality_config_from_none_returns_defaults(), test_validate_fit_quality_disabled_short_circuits(), classify_fit_quality(), FitQualityConfig

### Community 298 - "file"
Cohesion: 0.10
Nodes (21): colors, enabled, format, level, backup_count, enabled, filename, format (+13 more)

### Community 299 - "file"
Cohesion: 0.10
Nodes (21): colors, enabled, format, level, backup_count, enabled, filename, format (+13 more)

### Community 300 - "xla_config.bash"
Cohesion: 0.50
Nodes (7): xla_config.bash script, _xpcsjax_configure_xla(), _xpcsjax_get_cpu_count(), _xpcsjax_load_xla_mode(), _xpcsjax_resolve_mode_file(), _xpcsjax_save_xla_mode(), _xpcsjax_xla_setup()

### Community 301 - "Public API Reference"
Cohesion: 0.33
Nodes (6): Public API Reference, ConfigManager, fit_nlsq (single-entry NLSQ wrapper), HeterodyneModel, HomodyneModel, load_xpcs_data

### Community 302 - "test_logging_primitives.py"
Cohesion: 0.15
Nodes (11): test_json_formatter_handles_empty_exc_info_tuple(), test_json_formatter_never_raises_on_bad_format_args(), test_json_formatter_redaction_does_not_overredact(), test_json_formatter_redacts_secrets(), test_json_formatter_schema_and_jsonsafe(), test_log_exception_never_raises_on_bad_context(), test_logged_errors_reraise_propagates_original_and_logs(), test_logged_errors_suppress_swallows() (+3 more)

### Community 303 - "test_heterodyne_cmaes_warmstart_success_gate.py"
Cohesion: 0.09
Nodes (15): _cfg(), test_apply_global_escape_no_skip_when_warmstart_failed(), _spy(), test_apply_global_escape_still_skips_on_converged_warmstart(), test_averaged_auto_skip_preserves_covariance(), test_decision_does_not_skip_bad_basin_with_real_c2_data(), test_decision_no_skip_when_warmstart_not_converged(), test_decision_raw_and_noise_normalized_reduced_differ() (+7 more)

### Community 304 - "fit_nlsq"
Cohesion: 0.03
Nodes (51): make_cfgmgr_and_data(), test_two_component_held_fit_matches_an_independent_chi_squared(), test_heterodyne_rejects_non_finite(), test_homodyne_rejects_non_finite_g2(), test_nan_q_metadata_is_not_rejected(), test_flat_enable_cmaes_skips_stratified_ls(), test_ge_1M_constant_mode_uses_stratified_ls(), test_ge_1M_stratifies() (+43 more)

### Community 305 - "utils 模块"
Cohesion: 0.12
Nodes (12): test_log_configuration_apply_no_file(), test_log_configuration_defaults(), utils 模块, 入口与启动, 变更记录 (Changelog), 常见问题 (FAQ), 数据模型, 模块职责 (+4 more)

### Community 308 - "test_chunked_jacfwd.py"
Cohesion: 0.21
Nodes (4): _nonlinear_residual(), test_chunked_jacfwd_default_block_is_identical(), test_chunked_jacfwd_matches_jacfwd(), test_chunked_jacfwd_works_through_jit()

### Community 309 - "multistart.py"
Cohesion: 0.06
Nodes (22): _bad_start(), _settings_error(), test_the_per_start_wrapper_propagates_a_settings_error(), test_the_per_start_wrapper_still_survives_a_bad_start(), test_the_sequential_runner_propagates_a_settings_error(), test_the_sequential_runner_still_survives_a_bad_start(), test_pool_runner_raises_without_a_sequential_retry(), set_fit_concurrency_env() (+14 more)

### Community 310 - "simulated.py"
Cohesion: 0.11
Nodes (9): test_resolve_phi_angles_for_sim_all_empty_falls_back_to_data(), test_resolve_phi_angles_for_sim_trailing_comma(), test_simulated_grid_uses_elapsed_time(), _write_config(), _current_run_id(), _evaluate_model_c2(), _plot_simulated_from_config(), resolve_phi_angles_for_sim() (+1 more)

### Community 311 - "test_debug_audit_2026_07_23_diagonal_skip.py"
Cohesion: 0.19
Nodes (9): _synthetic_data(), test_correct_diagonal_stage_marks_data_as_corrected(), test_disabled_preprocessing_does_not_set_marker(), test_loader_applies_configured_diagonal_correction_end_to_end(), fake_load_from_hdf(), test_loader_applies_mandatory_correction_when_not_preprocessed(), test_loader_skips_mandatory_correction_when_already_corrected(), spy() (+1 more)

### Community 312 - "plot_simulated_data Baseline (Simulated C2 Two-Time Map at phi=45deg)"
Cohesion: 0.40
Nodes (6): C2 Value Colorbar / Range Annotation, Correlation Diagonal Ridge (t1=t2), plot_simulated_data Baseline (Simulated C2 Two-Time Map at phi=45deg), Scattering Angle phi = 45 deg, C2(t1,t2) Two-Time Correlation Map, plot_simulated_data Visualization Function

### Community 313 - "ConfigManager"
Cohesion: 0.33
Nodes (6): AnalysisMode (StrEnum), ConfigManager, ParameterManager, ParameterRegistry, ParameterSpace, PhysicsViolation / physics validators

### Community 314 - "xpcsjax.core.HeterodyneModel"
Cohesion: 0.40
Nodes (6): xpcsjax.optimization.nlsq.fit_nlsq, heterodyne_jax_backend.compute_c2_heterodyne, xpcsjax.core.heterodyne_model_stateful, xpcsjax.core.HeterodyneModel, xpcsjax.core.jax_backend, HeterodyneModel

### Community 315 - "AntiDegeneracyController"
Cohesion: 0.33
Nodes (6): adaptive_regularization.AdaptiveRegularizer, AntiDegeneracyController, gradient_monitor.GradientCollapseMonitor, hierarchical.HierarchicalOptimizer, per_angle_mode.PerAngleScalingPlan, shear_weighting.ShearSensitivityWeighting

### Community 316 - "5-layer anti-degeneracy controller"
Cohesion: 0.33
Nodes (6): 5-layer anti-degeneracy controller, CMA-ES escape, ConfigManager, NLSQ CurveFit (trust-region solve), OptimizationResult, select_nlsq_strategy

### Community 317 - "Second-order (intensity) correlation function c2"
Cohesion: 0.33
Nodes (6): First-order correlation function c1, Second-order (intensity) correlation function c2, g2(q, tau) equilibrium projection, load_xpcs_data, Siegert relation, Sutton2008 (Siegert relation citation)

### Community 319 - "configure_logging"
Cohesion: 0.23
Nodes (11): test_configure_from_dict_null_levels_default_to_info(), _managed_console_handler(), _managed_logger(), test_context_filter_installed_once(), test_debug_precedence_env_over_yaml(), test_default_behavior_unchanged_without_optins(), test_format_does_not_leak_across_configures(), test_quiet_beats_env_debug() (+3 more)

### Community 320 - "test_ci_heavy_nodes_parity.py"
Cohesion: 0.60
Nodes (4): _ci_yml_node_occurrences(), _makefile_heavy_nodes(), test_ci_yml_deselects_exactly_the_makefile_heavy_nodes(), test_ci_yml_references_each_heavy_node_symmetrically()

### Community 322 - "test_diagnostics_map.py"
Cohesion: 0.21
Nodes (8): test_classify_banner_ignores_ordinary_log_lines(), test_classify_banner_recognizes_engine_prefixes(), test_layer_status_l5_inactive_sentinels_are_false(), test_layer_status_maps_diagnostics_keys(), classify_banner(), _l5_active(), layer_status_from_diagnostics(), BannerKind

### Community 323 - "generate_nlsq_plots"
Cohesion: 0.40
Nodes (4): generate_nlsq_plots, plot_nlsq_fit, plot_residual_map, plot_simulated_data

### Community 324 - "Joint global escape keep-better contract"
Cohesion: 0.40
Nodes (4): _fit_joint_cmaes_multi_phi, _fit_joint_multistart, cmaes_wrapper.fit_with_cmaes, run_multistart_nlsq

### Community 325 - "parse_per_angle_scaling_overrides"
Cohesion: 0.25
Nodes (8): test_direct_per_angle_overrides_valid_and_wrong_length_unchanged(), _RecordingLogger, test_malformed_value_is_dropped_with_default_wording(), test_none_input_yields_no_overrides(), test_sequential_wording_matches_original_second_call_site(), test_valid_overrides_pass_through(), test_wrong_length_is_dropped_with_default_wording(), parse_per_angle_scaling_overrides()

### Community 326 - "test_prestratified_rows.py"
Cohesion: 0.26
Nodes (11): _config(), _force_out_of_core(), _grid(), _ooc_fit(), _rows(), _stratified_ls(), test_out_of_core_refuses_rows_by_name(), test_out_of_core_still_fits_a_grid() (+3 more)

### Community 328 - "load_config"
Cohesion: 0.10
Nodes (6): cli-B4: Standalone heterodyne simulation ignores the grouped wavevector, _probe_import(), test_config_service_is_jax_free(), test_load_config_applies_mode_and_output(), test_load_config_no_overrides_leaves_config(), load_config()

### Community 329 - "_ColorFormatter"
Cohesion: 0.14
Nodes (4): _record(), test_color_formatter_applies_and_restores_color(), test_color_formatter_no_color(), _ColorFormatter

### Community 331 - "test_equal_bounds_large_routes.py"
Cohesion: 0.07
Nodes (39): grid(), _direct_ls(), _dof(), _head(), _hybrid_fit(), recording_fit(), with_sigma(), _hold_contrast_everywhere() (+31 more)

### Community 333 - "xpcsjax.cli.config_generator.main"
Cohesion: 0.50
Nodes (4): xpcsjax.cli.config_generator.main, xpcsjax.cli.config_generator.generate_config, xpcsjax.cli.config_generator.show_template, xpcsjax.cli.config_generator.validate_config

### Community 334 - "xpcsjax Project Logo"
Cohesion: 0.67
Nodes (4): xpcsjax Project Logo, Time Axes t1 and t2, Two-Time Correlation Surface c2(t1, t2), xpcsjax Wordmark (xpcs + jax)

### Community 335 - "test_debug_audit_2026_06_18.py"
Cohesion: 0.13
Nodes (15): test_size_guard_fires_before_any_correlation_array_is_read(), test_valid_selective_read_unchanged(), _bare_loader(), _load_aps_u_eager_reference(), test_aps_old_invalid_q_tolerance_is_a_format_error_not_an_empty_reduction(), test_aps_old_missing_matrix_is_rejected_not_shifted(), test_aps_old_q_band_is_not_widened_across_separated_q_rings(), test_aps_old_quality_filtering_empty_phi_match_records_one_degradation() (+7 more)

### Community 336 - "heterodyne_scaling_utils.py"
Cohesion: 0.14
Nodes (5): _BoundsAdapter, compute_averaged_scaling(), estimate_per_angle_scaling(), _scaling_param_info(), _ScalingParamProxy

### Community 337 - "make_model"
Cohesion: 0.06
Nodes (12): test_config_manager_normalizes_heterodyne_synonym(), test_heterodyne_synonym_dispatches_to_heterodyne(), test_laminar_flow_does_not_dispatch_to_heterodyne(), test_make_model_accepts_dict(), test_static_does_not_dispatch_to_heterodyne(), test_two_component_dispatches_to_heterodyne(), _write_config(), TestMakeModelDispatch (+4 more)

### Community 340 - "Bugs"
Cohesion: 0.09
Nodes (5): test_deadzone_preserves_state_and_recovery_still_fires(), test_destructor_swallows_failures(), test_restart_is_refused_while_old_worker_is_alive_then_allowed(), log_once(), MemoryPressureMonitor

### Community 342 - "configure_cpu_hpc"
Cohesion: 0.67
Nodes (3): configure_cpu_hpc, xpcsjax.device.cpu.configure_cpu_threading, detect_cpu_info

### Community 343 - "DatashaderRenderer"
Cohesion: 0.67
Nodes (3): DatashaderRenderer, plot_c2_comparison_fast, plot_c2_heatmap_fast

### Community 345 - "make test-smoke"
Cohesion: 0.67
Nodes (3): HEAVY_NODES deselected tests, make test-smoke, make verify

### Community 346 - "HomodyneModel"
Cohesion: 0.67
Nodes (3): ConfigManager, HomodyneModel, static_isotropic analysis mode

### Community 348 - "test_heterodyne_expand_reduced_result.py"
Cohesion: 0.20
Nodes (8): _manager(), test_expand_reduced_result_fixed_physics_param_gets_zero_uncertainty(), test_expand_reduced_result_fixed_physics_param_without_a_covariance(), test_expand_reduced_result_held_scaling_rows_are_not_a_measurement(), test_expand_reduced_result_physics_first_with_scaling(), test_expand_reduced_result_scaling_first_with_scaling(), test_expand_reduced_result_tied_child_mirrors_parent_covariance(), test_expand_reduced_result_untied_physics_first_no_scaling()

### Community 350 - "anti_degeneracy"
Cohesion: 0.12
Nodes (16): constant_scaling_threshold, enable, execute_layers, gradient_monitoring, hierarchical, per_angle_mode, consecutive_triggers, enable (+8 more)

### Community 363 - "regularization"
Cohesion: 0.10
Nodes (20): constant_scaling_threshold, execute_layers, gradient_monitoring, hierarchical, per_angle_mode, regularization, consecutive_triggers, enable (+12 more)

### Community 364 - "Bugs"
Cohesion: 0.10
Nodes (20): Bugs, Codex review — shard data, data-B12: A full-turn phi range silently collapses to a single direction, data-B13: Default JAX output skips final QC symmetry and decay calculations, data-B14: QC retains a hard validation error after successfully repairing the reported values, data-B15: Incremental QC can reuse a passing result after the time axis becomes invalid, data-B16: A skipped preprocessing stage can leave the loaded dataset marked clean, data-B17: The schema validator raises on a field type it has already identified as invalid (+12 more)

### Community 367 - "test_parallel_accumulator.py"
Cohesion: 0.35
Nodes (7): _kernels(), _static_physics_config(), test_compute_pool_matches_direct_kernel(), test_kernel_accumulator_chi2_matches_chi2_kernel(), test_kernel_diagonal_chunk_has_zero_chi2(), test_should_use_parallel_accumulation(), test_should_use_parallel_compute()

### Community 368 - "nlsq"
Cohesion: 0.10
Nodes (21): enabled, sample_size, diagnostics, gtol, loss, max_iterations, memory_fraction, progress (+13 more)

### Community 376 - "nlsq"
Cohesion: 0.12
Nodes (17): enabled, sample_size, diagnostics, gtol, loss, max_iterations, memory_fraction, progress (+9 more)

### Community 377 - "nlsq"
Cohesion: 0.12
Nodes (17): enabled, sample_size, diagnostics, gtol, loss, max_iterations, memory_fraction, progress (+9 more)

### Community 379 - "test_noise_scale.py"
Cohesion: 0.08
Nodes (48): _angle_record(), _band_of_cells(), _brute_band_counts(), _fail_on_calls(), _has_inf(), _is_nan(), _mad_scatter(), _paired_pass_fixture() (+40 more)

### Community 398 - ".parse"
Cohesion: 0.10
Nodes (12): _result(), test_converged_result_with_empty_parameters_is_rejected(), test_converged_result_with_nonfinite_parameters_is_rejected(), test_covariance_shape_mismatch_is_rejected(), test_failed_result_with_empty_parameters_is_allowed(), test_parse_allows_bare_static_when_opted_in(), test_parse_canonicalizes_synonyms(), test_parse_rejects_bare_static_by_default() (+4 more)

### Community 407 - "test_system_validator.py"
Cohesion: 0.09
Nodes (16): test_config_templates_probe_finds_all(), test_cpu_info_probe_reports(), test_dependency_versions_probe_buckets_unparseable_version(), test_dependency_versions_probe_passes(), test_dependency_versions_probe_reports_a_qt_that_cannot_be_imported(), test_jax_installation_probe_x64_enabled(), test_python_version_probe_passes(), test_severity_values() (+8 more)

### Community 408 - "test_config_unwrap.py"
Cohesion: 0.16
Nodes (6): captured_nlsq(), _fake_data(), _StubConfigManager, test_analysis_mode_only_in_nested_section(), test_flat_legacy_config_still_works(), test_nested_optimization_nlsq_is_applied()

### Community 414 - ".success"
Cohesion: 0.22
Nodes (8): Bugs, Codex review — shard optrest, Files read, optrest-B2: A successful retry produces a failed public result, optrest-B4: Standard recovery discards the configured parameter scales before the first solve, optrest-B5: Homodyne strategy routing ignores `NLSQ_MEMORY_FRACTION`, optrest-B6: Per-angle initialization pools observations from neighboring angle bins, Verdict

### Community 416 - "types"
Cohesion: 0.16
Nodes (8): _drain(), _install_fake_services(), test_run_worker_emits_failed_on_exception(), test_run_worker_happy_path_emits_started_then_finished(), test_run_worker_passes_phi_angles_to_save_results(), _install(), test_worker_merges_plots_only_when_npz_written(), run_worker()

### Community 419 - ".from_config"
Cohesion: 0.08
Nodes (23): Bugs, Codex review — shard config, config-B11: Heterodyne correlation validation accepts an infinite time coordinate, config-B2: Equal heterodyne bounds leave a fixed coordinate in the optimizer’s free vector, config-B3: Misspelled heterodyne constraints change the fitted model instead of stopping the fit, config-B4: Quoted heterodyne `vary: "false"` frees the parameter, config-B6: Blank optional heterodyne parameter groups crash model construction, config-B9: Midpoint initialization drops explicitly configured per-angle scaling (+15 more)

### Community 421 - "color_scale"
Cohesion: 0.11
Nodes (15): _heterodyne_streaming_fit(), _laminar_streaming_fit(), _masked(), _spy_on_real_fit(), test_heterodyne_equal_weights_match_the_unweighted_fit(), test_heterodyne_fewer_observations_than_parameters(), test_heterodyne_masked_equal_weights_fit_the_observed_rows(), test_heterodyne_masked_values_do_not_steer_the_fit() (+7 more)

### Community 422 - "fit_with_stratified_hybrid_streaming_heterodyne"
Cohesion: 0.09
Nodes (18): agy review of PR #81, Closed-as-intended items you dispute, F2: `heterodyne_stratified_ls` and `heterodyne_hybrid_streaming` return finite `reduced_chi_squared` at zero data DOF, and stratified-LS omits `covariance_is_placeholder=True` when adapter covariance becomes NaN, F3: `heterodyne_hybrid_streaming` excludes zero-weight rows from `info["n_data_points"]` while `info["ssr"]` still sums masked rows unweighted, F5: Layer 3 off-switch half-fixes: `create_nlsq_callbacks` still emits `group_variance_indices` when `enable: false`, and streaming layer builders ignore `mode: "none"`, F6: Pre-binding `_applied_start_frame`/`_applied_end_frame = None` breaks `save_to_cache`'s `getattr` fallback, F7: `test_fallback_chain_names_the_unsupported_streaming_tier` inspects source text instead of testing runtime behavior, and `fallback_chain.py:328` skips the guard for `config=None`, Findings (+10 more)

### Community 423 - "Decision round: close the 3 remaining open items"
Cohesion: 0.17
Nodes (11): <codex|agy> position — round <n>, Context, core-B3, data-B9, Decision round: close the 3 remaining open items, Disagreements with Claude's recommendation, Item 2 — data-B9: `experimental_data.cache_directory` is ignored, Item 3 — core-B3: the opt-in adapter path clips times beyond `10000 * dt` (+3 more)

### Community 424 - ".from_config"
Cohesion: 0.26
Nodes (7): test_heterodyne_model_from_config_tolerates_null_scaling_section(), _cfg(), _initial(), test_each_value_resolves_per_key(), test_grouped_values_win_over_legacy_block(), test_legacy_only_config_is_preserved(), test_registry_default_when_nothing_given()

### Community 429 - "test_codex_data.py"
Cohesion: 0.12
Nodes (32): R3-A4: R2-A9 — Legacy cache validation misidentifies direct NPZ sources and misses the all-frames request, _plain_npz_config(), test_load_synthetic_npz_cache_roundtrip(), test_plain_npz_time_axis_must_match_dt(), test_plain_npz_with_wrong_frame_count_is_an_error(), _write_synthetic_npz_cache(), _bare_loader(), _half() (+24 more)

### Community 430 - "Bugs"
Cohesion: 0.22
Nodes (8): Bugs, Codex review — shard gui, Files read, gui-B14: Malformed parameter names make config validation raise, gui-B1: Persistence can label fitted homodyne parameters with the wrong names, gui-B7: Closing or replacing a project can bring back its old plots, Non-blocking notes, Verdict

### Community 432 - "Round 1 ledger (Codex claims -> Claude verification)"
Cohesion: 0.12
Nodes (15): cli (cli + runtime + device + __init__; 10 claims: 9 confirmed, 1 design), config (11 claims: 7 confirmed, 3 design, 1 rejected), core (10 claims: 7 confirmed, 2 design, 1 rejected), data (18 claims: 15 confirmed, 3 rejected) — verifier rule: CONFIRMED needs an in-package caller, gui (gui + service; 14 claims: 12 confirmed, 1 design, 1 rejected), ioviz (io + utils + viz; 10 claims: 6 confirmed, 2 design, 2 rejected), LEAD ADJUDICATIONS (one rule applied to all shards), optescape (8 claims: 6 confirmed, 1 design, 1 rejected) (+7 more)

### Community 433 - "_fake_optimizer"
Cohesion: 0.18
Nodes (9): _echo(), _fake_optimizer(), fit(), _spy_on_result(), test_dependent_parameters_report_unknown_uncertainties(), test_reduced_chi_squared_uses_the_covariance_parameter_count(), beyond(), test_status_reaches_the_result() (+1 more)

### Community 435 - "create_ooc_kernels"
Cohesion: 0.13
Nodes (14): Bugs, Codex review — shard optstrat, Files read, Non-blocking notes, optstrat-B10: Generic hybrid streaming rejects the wrapper’s normal config type, optstrat-B11: Generic hybrid streaming supplies an incorrect prediction callback, optstrat-B13: Out-of-core ignores the documented iteration limit, optstrat-B14: Out-of-core reports an exact optimum as a line-search stall (+6 more)

### Community 436 - "get_executor"
Cohesion: 0.12
Nodes (15): A. Fix review, B. Disputes, C. New findings, Codex round 4 report, R4-A1: R3-A3 — Stratified covariance counts index diagonals instead of intersecting the masks, R4-A2: R3-A5 — Accepted NPZ phi columns still break plotting, R4-A3: R3-A8 — Zero-weight observations still make a zero-DOF fit report covariance, R4-A4: R3-C2 — The standard executor still declares a failed fit converged via its top-level status (+7 more)

### Community 437 - "shear_weighting.py"
Cohesion: 0.15
Nodes (8): test_config_defaults(), test_create_defaults_phi0_index_when_no_names(), test_create_disabled_returns_none(), test_create_none_config_returns_none(), test_create_resolves_phi0_index_from_names(), test_create_without_phi0_param_returns_none(), create_shear_weighting(), ShearWeightingConfig

### Community 439 - "Any"
Cohesion: 0.15
Nodes (7): test_context_adapter_no_extra_passthrough(), test_context_adapter_prefixes_and_filters(), test_with_context_extracts_base_from_plain_adapter(), test_with_context_merges_nested_context(), test_with_context_plain_logger(), _ContextAdapter, with_context()

### Community 440 - "_validate_loaded_arrays"
Cohesion: 0.32
Nodes (12): _good_data(), test_accepts_all_nan_q_list(), test_accepts_nan_in_q_list(), test_accepts_non_monotonic_q_list(), test_accepts_valid_data(), test_frame_guard_is_invoked_for_3d_buffer(), test_rejects_inf_in_q_list(), test_rejects_nan_in_c2_exp() (+4 more)

### Community 441 - "test_output_dir_early_validation_m7.py"
Cohesion: 0.22
Nodes (7): _args(), test_output_below_a_regular_file_fails_before_data_load_or_fit(), test_traversal_output_fails_before_data_load_or_fit(), test_validate_output_dir_checks_the_nearest_existing_ancestor(), test_validate_output_dir_rejects_dangling_links_and_keeps_directory_links(), test_validate_output_dir_rules_and_no_creation(), validate_output_dir()

### Community 442 - "test_plot_filename_collisions.py"
Cohesion: 0.18
Nodes (5): test_experimental_missing_phi_list_gets_distinct_files(), test_postfit_close_angles_get_distinct_files(), test_simulated_close_angles_get_distinct_files(), _write_config(), _plot_experimental_data()

### Community 443 - "test_debug_audit_2026_07_23_negative_correlation_repair.py"
Cohesion: 0.22
Nodes (8): _data_with_one_skipped_matrix(), _data_with_one_skipped_matrix_robust(), test_normalize_data_tracks_per_matrix_mask(), test_normalize_data_tracks_per_matrix_mask_robust(), test_repair_negative_correlations_clamps_everything_when_unmarked(), test_repair_negative_correlations_respects_per_matrix_mask(), test_repair_negative_correlations_respects_real_pipeline_mask(), test_repair_negative_correlations_upcasts_integer_c2()

### Community 444 - "test_heterodyne_results.py"
Cohesion: 0.21
Nodes (5): _minimal_result(), test_failure_result_message_preserved(), test_metadata_is_per_instance_dict(), test_optional_arrays_round_trip(), test_required_fields_round_trip()

### Community 445 - "Changelog Documentation"
Cohesion: 0.14
Nodes (12): Changelog Documentation, fixed_parameters/active_parameters Hardening, Tied Parameters Feature, v0.1.1 Release, v0.1.2 Release, v0.1.3 Release, v0.1.4 Release, v0.1.5 Release (+4 more)

### Community 446 - "test_validation_crash_coverage.py"
Cohesion: 0.29
Nodes (6): _fresh_report(), _raise_boom(), test_compute_data_statistics_crash_logs_error_and_invalidates_report(), test_correlation_matrices_crash_logs_error_and_invalidates_report(), test_physics_parameters_crash_logs_error_and_invalidates_report(), test_statistical_properties_crash_logs_error_and_invalidates_report()

### Community 447 - "calculate_diffusion_coefficient"
Cohesion: 0.06
Nodes (19): TestSafeSincContinuity, TestTimeIntegralMatrixN1, test_a_float16_grid_keeps_a_finite_floor(), test_the_time_floor_follows_the_grid_dtype(), test_the_time_floor_is_unchanged_for_integer_and_float64_grids(), test_a_matching_spacing_is_silent(), test_a_missing_dt_is_an_error_not_derived_from_the_spacing(), test_a_non_positive_or_non_finite_dt_is_rejected() (+11 more)

### Community 449 - "datashader_backend.py"
Cohesion: 0.10
Nodes (6): ioviz-B10: Datashader crashes when a heatmap axis has one coordinate, test_r2_ioviz_b10_singleton_axis_is_a_clear_error(), test_datashader_renderer_handles_rectangular_grid(), symmetric_residual_limit(), DatashaderRenderer, plot_c2_comparison_fast()

### Community 450 - "optimization"
Cohesion: 0.14
Nodes (14): optimization, max_iterations, sequential, stratification, min_success_rate, weighting, check_memory_safety, collect_diagnostics (+6 more)

### Community 451 - "optimization"
Cohesion: 0.14
Nodes (14): optimization, max_iterations, sequential, stratification, min_success_rate, weighting, check_memory_safety, collect_diagnostics (+6 more)

### Community 452 - "parallel_accumulator.py"
Cohesion: 0.18
Nodes (4): _batch_timeout(), _gather_in_submission_order(), should_use_parallel_accumulation(), should_use_parallel_compute()

### Community 453 - "create_ooc_kernels"
Cohesion: 0.23
Nodes (8): test_compiled_temporaries_grow_about_linearly_with_the_time_grid(), test_kernels_match_the_meshgrid_reference_on_one_axis(), reference(), test_unequal_time_axes_are_rejected_with_the_existing_error(), create_ooc_kernels(), compute_chunk_accumulators(), chunk_residual(), residual_fn()

### Community 454 - "test_heterodyne_parameter_manager_tied.py"
Cohesion: 0.31
Nodes (6): _manager_with_tie(), test_expand_varying_to_full_mirrors_tied_child(), test_expand_varying_to_full_tied_value_updates_with_parent(), test_expand_varying_to_full_untied_matches_previous_behavior(), test_tied_idx_pairs_empty_when_untied(), test_tied_idx_pairs_maps_names_to_physics_indices()

### Community 455 - "test_completion_parity.py"
Cohesion: 0.22
Nodes (3): _generate_via_subprocess(), generated(), test_generated_script_is_valid_bash()

### Community 456 - "export_figures"
Cohesion: 0.24
Nodes (5): test_export_avoids_an_existing_directory(), test_export_copies_figures_to_dest(), test_export_disambiguates_same_name_files(), test_export_returns_empty_when_plots_dir_absent(), export_figures()

### Community 457 - "device 模块"
Cohesion: 0.15
Nodes (8): test_helpers_never_raise(), test_safe_configure_cpu_threading_emits_device_cpu_block(), test_safe_log_memory_strategy_emits_phase_and_threshold(), 入口与启动, log_effective_mode(), _fit_nlsq_heterodyne(), _safe_configure_cpu_threading(), _safe_log_memory_strategy()

### Community 459 - "_fit"
Cohesion: 0.17
Nodes (6): _fit(), test_flag_off_is_single_solve_no_l2(), test_flag_on_executes_l2_and_l3_keep_better(), test_flag_on_l2_without_l3(), test_info_threads_convergence_reason_and_status(), test_unrepresentable_solver_options_use_the_local_defaults()

### Community 460 - "test_artifact_file_modes_m4.py"
Cohesion: 0.29
Nodes (7): _mode(), _result(), test_gui_project_file(), test_io_nlsq_writers(), test_service_persist_writers(), test_viz_writers(), umask002()

### Community 461 - "test_chunked_derivatives_equal_the_full_data_ones"
Cohesion: 0.33
Nodes (7): _rows(), _term(), test_a_chunk_size_below_one_is_refused(), test_chunked_derivatives_equal_the_full_data_ones(), full(), penalty(), test_first_derivatives_do_not_pay_for_the_penalty_hessian()

### Community 462 - "validate_frame_range"
Cohesion: 0.28
Nodes (6): test_validate_frame_range_rejects_minus_one_sentinel(), test_frame_range_lower_bound_checked_when_end_is_none(), test_frame_range_valid_start_with_end_none_passes(), test_normalize_angle_preserves_minus_180_array(), test_normalize_angle_preserves_minus_180_scalar(), validate_frame_range()

### Community 463 - "xpcsjax_laminar_flow.yaml"
Cohesion: 0.10
Nodes (19): analysis_mode, max, min, name, metadata, config_version, output, base_directory (+11 more)

### Community 464 - "estimate_contrast_offset_from_quantiles"
Cohesion: 0.33
Nodes (4): _lag_separated_dataset(), test_all_finite_inputs_unchanged(), test_nan_delta_t_is_dropped_not_poisoning_thresholds(), estimate_contrast_offset_from_quantiles()

### Community 465 - "test_covariance_and_info_share_the_parameter_count"
Cohesion: 0.22
Nodes (5): spy(), record(), test_constant_mode_uses_the_widest_bounds_and_keeps_the_frozen_values(), test_covariance_and_info_share_the_parameter_count(), fail()

### Community 466 - "xpcsjax_static_anisotropic.yaml"
Cohesion: 0.10
Nodes (19): analysis_mode, max, min, name, metadata, config_version, output, base_directory (+11 more)

### Community 467 - "Any"
Cohesion: 0.29
Nodes (3): _FakeOpt, log_heterodyne_start(), _safe_log_heterodyne_start()

### Community 468 - "Bugs"
Cohesion: 0.25
Nodes (7): Bugs, Codex review — shard ioviz, Files read, ioviz-B1: Homodyne reconstruction assigns fitted scaling to the wrong angles, ioviz-B3: The JSON size guard blocks saving fits with a modest diagnostic covariance, Non-blocking notes, Verdict

### Community 469 - "xpcsjax_static_isotropic.yaml"
Cohesion: 0.10
Nodes (19): analysis_mode, max, min, name, metadata, config_version, output, base_directory (+11 more)

### Community 470 - "test_registry_consistency.py"
Cohesion: 0.29
Nodes (3): test_manager_bounds_match_registry_for_all_modes(), test_no_inline_bound_constants_in_manager(), get_bounds()

### Community 471 - "test_template_keys_are_read.py"
Cohesion: 0.43
Nodes (4): _keys(), _load(), test_removed_qc_keys_absent_from_templates(), test_templates_load_through_config_manager()

### Community 472 - "test_fixed_value_outside_its_free_bound_is_returned_unchanged"
Cohesion: 0.32
Nodes (5): _patch_expanded_bounds(), expand(), test_fixed_value_outside_its_free_bound_is_returned_unchanged(), _uneven_scaling_bounds(), edit()

### Community 474 - "xpcsjax/__init__.py"
Cohesion: 0.25
Nodes (3): _detect_worker_count(), __getattr__(), _xla_host_device_count()

### Community 475 - "device 模块"
Cohesion: 0.22
Nodes (8): device 模块, 关键依赖与配置, 变更记录 (Changelog), 常见问题 (FAQ), 数据模型, 模块职责, 测试与质量, 相关文件清单

### Community 476 - "Bugs"
Cohesion: 0.13
Nodes (12): Bugs, Codex review — shard core, core-B1: Heterodyne fits shift the entire time axis when the loader clamps the end frame, core-B2: The scattered homodyne kernel changes the modeled correlation on the same frame grid, core-B3: The opt-in homodyne adapter flattens correlations beyond 10,000 frame intervals, core-B4: Distinct time axes can share a cache key and return stale meshgrids, core-B7: Stateful heterodyne residuals silently broadcast incomplete correlation matrices, core-B8: JAX diagonal correction truncates fractional interpolants for integer arrays (+4 more)

### Community 478 - "<codex|agy> position — round 2"
Cohesion: 0.20
Nodes (9): Anything the plan missed, <codex|agy> position — round 2, core-B3 open point (check inside model_func): DROP | INSIST — <one or two sentences>, core-B3: RATIFY | OBJECT — <reason if OBJECT>, data-B9 (B), data-B9: RATIFY | OBJECT — <reason if OBJECT>, R4-A3: RATIFY | OBJECT — <reason if OBJECT>, Round 2 — ratify the merged decision (+1 more)

### Community 479 - "test_anti_degeneracy_transforms.py"
Cohesion: 0.31
Nodes (8): _build(), _make_controller(), _per_angle_params(), test_constant_collapse_uses_nanmean_and_preserves_physical(), test_constant_round_trip_is_exact_for_constant_scaling(), test_controller_rejects_removed_tokens_after_phase7(), test_controller_resolves_individual_no_legacy_scaling_attr(), test_get_diagnostics_returns_mapping()

### Community 480 - "test_adapter_xdata_cache.py"
Cohesion: 0.16
Nodes (8): _coord_sensitive_model_func(), _expected(), test_distinct_xdata_objects_do_not_cross_contaminate(), test_model_cache_evicts_least_recently_used_entry(), test_repeated_same_object_is_cached_and_correct(), _xdata(), _fresh_cache(), clear_model_cache()

### Community 481 - "Findings"
Cohesion: 0.17
Nodes (11): Closed-as-intended items you dispute, codex review of PR #81, F1: The in-memory engine treats a fully masked linear fit as unweighted, F2: Large masked fits report finite reduced chi-squared at zero data DOF, F3: Duplicate phi rows pick up another measurement's mask on both large-data paths, F4: Hybrid-streaming reduced chi-squared includes the error of masked pixels, F5: Legacy regularization settings can override the Layer 3 off switch, F6: Programmatic NumPy frame counts lose the tail-clamp metadata (+3 more)

### Community 482 - "Installation Guide"
Cohesion: 0.15
Nodes (14): NLSQ Engine Split, Data-Layer Provenance Version, Releasing Guide, Package Version, PyPI Trusted Publishing (OIDC), Release Steps, release.yml Publishing Workflow, Version Consistency Table (+6 more)

### Community 484 - "optimization 模块"
Cohesion: 0.25
Nodes (7): optimization 模块, 关键依赖与配置, 变更记录 (Changelog), 常见问题 (FAQ), 模块职责, 测试与质量, 相关文件清单

### Community 485 - "experimental_data"
Cohesion: 0.22
Nodes (9): experimental_data, cache_compression, cache_filename_template, data_file_name, data_folder_path, data_type, file_path, phi_angles_path (+1 more)

### Community 486 - "experimental_data"
Cohesion: 0.22
Nodes (9): experimental_data, cache_compression, cache_filename_template, data_file_name, data_folder_path, data_type, file_path, phi_angles_path (+1 more)

### Community 487 - "experimental_data"
Cohesion: 0.22
Nodes (9): experimental_data, cache_compression, cache_filename_template, data_file_name, data_folder_path, data_type, file_path, phi_angles_path (+1 more)

### Community 488 - "experimental_data"
Cohesion: 0.22
Nodes (9): experimental_data, cache_compression, cache_filename_template, data_file_name, data_folder_path, data_type, file_path, phi_angles_path (+1 more)

### Community 489 - "config/test_debug_audit_2026_06_17.py"
Cohesion: 0.29
Nodes (5): test_bounds_cache_hit_returns_isolated_dicts(), test_memory_fraction_string_does_not_crash(), test_phi_angles_null_path_does_not_crash(), test_phi_normalization_runs_when_data_folder_is_none(), test_repr_optimizable_matches_set_difference()

### Community 491 - "test_filtering_utils_f31_f32.py"
Cohesion: 0.33
Nodes (7): _select(), test_normalized_inputs_unchanged(), test_null_stride_keeps_other_filters(), test_one_sided_max_bound_compares_raw_angles(), test_one_sided_min_bound_compares_raw_angles(), test_raw_angle_350_matches_symmetric_window(), test_unnormalized_bound_is_wrapped()

### Community 492 - "_assert_safe_cache_filename"
Cohesion: 0.38
Nodes (3): test_accepts_plain_filename(), test_rejects_unsafe_cache_filenames(), _assert_safe_cache_filename()

### Community 493 - "OptimizationResult"
Cohesion: 0.04
Nodes (37): _build_minimal_heterodyne_model_for_fourier(), _build_synthetic_c2_stack_for_fourier(), _c2_config_dict(), test_averaged_path_returns_single_optimization_result(), test_cmaes_path_returns_single_optimization_result(), test_fit_nlsq_multi_phi_top_level_returns_optimization_result(), test_multistart_path_returns_single_optimization_result(), test_no_list_indexed_consumers_remain() (+29 more)

### Community 494 - "quality_control"
Cohesion: 0.11
Nodes (19): quality_control, auto_repair, cache_validation_results, enable_filtering_validation, enable_final_validation, enable_preprocessing_validation, enable_raw_validation, enabled (+11 more)

### Community 495 - "multi_start"
Cohesion: 0.22
Nodes (9): degeneracy_threshold, enable, n_starts, n_workers, sampling_strategy, screen_keep_fraction, seed, use_screening (+1 more)

### Community 496 - "test_phase5_vector_build.py"
Cohesion: 0.43
Nodes (5): _run(), test_fit_vector_length_observed_averaged_expands_to_dense(), test_fit_vector_length_observed_individual(), test_vector_length_per_mode(), _vlen()

### Community 498 - "multi_start"
Cohesion: 0.22
Nodes (9): degeneracy_threshold, enable, n_starts, n_workers, sampling_strategy, screen_keep_fraction, seed, use_screening (+1 more)

### Community 500 - "optwrap-B3: Sequential fitting crashes after solving with a restricted active-parameter list"
Cohesion: 0.67
Nodes (3): optwrap-B3: Sequential fitting crashes after solving with a restricted active-parameter list, _expand_compact_layout(), _maybe_expand_x_scale()

### Community 501 - "multi_start"
Cohesion: 0.22
Nodes (9): degeneracy_threshold, enable, n_starts, n_workers, sampling_strategy, screen_keep_fraction, seed, use_screening (+1 more)

### Community 503 - "quality_control"
Cohesion: 0.11
Nodes (19): quality_control, auto_repair, cache_validation_results, enable_filtering_validation, enable_final_validation, enable_preprocessing_validation, enable_raw_validation, enabled (+11 more)

### Community 504 - "multi_start"
Cohesion: 0.25
Nodes (8): degeneracy_threshold, enable, n_starts, sampling_strategy, screen_keep_fraction, seed, use_screening, multi_start

### Community 506 - "test_laminar_no_worse_phase6.py"
Cohesion: 0.33
Nodes (6): _homodyne_config(), _ssr(), _stratified_info(), test_fourier_rejected_all_laminar_paths(), test_stratified_individual_ssr_tripwire(), test_stratified_ssr_finite()

### Community 507 - "yaml"
Cohesion: 0.11
Nodes (11): _build_synthetic_c2(), _smoke_config_dict(), test_heterodyne_smoke_fit_recovers_truth(), _write_config(), _cmaes_available(), _cmaes_smoke_config_dict(), test_heterodyne_one_angle_cmaes_runs_the_joint_search(), _make_model_with_fixed_ref_params() (+3 more)

### Community 510 - "Closing check: fixes for your PR #81 review"
Cohesion: 0.20
Nodes (9): Closing check: fixes for your PR #81 review, <codex|agy> closing check of PR #81, Exact paths (do NOT search the filesystem), New issues introduced by the fixes, Per-finding status, Questions, Rules, Verdict (+1 more)

### Community 511 - "Maintainer-decision items from the 2026-11-24 review — dispositions"
Cohesion: 0.22
Nodes (8): Closed as intended, Decided by the three-way round, Fixed, Maintainer-decision items from the 2026-11-24 review — dispositions, Recommendation, Review of PR #81 (Codex + Antigravity), Summary, Verification status

### Community 513 - "analyzer_parameters"
Cohesion: 0.20
Nodes (10): analyzer_parameters, dt, end_frame, frame_step, geometry, scattering, start_frame, time_unit (+2 more)

### Community 515 - "analyzer_parameters"
Cohesion: 0.25
Nodes (8): analyzer_parameters, dt, end_frame, frame_step, scattering, start_frame, time_unit, wavevector_q

### Community 516 - "regularization"
Cohesion: 0.29
Nodes (7): regularization, auto_tune_lambda, enable, lambda, mode, target_contribution, target_cv

### Community 517 - "analyzer_parameters"
Cohesion: 0.25
Nodes (8): analyzer_parameters, dt, end_frame, frame_step, scattering, start_frame, time_unit, wavevector_q

### Community 519 - "analyzer_parameters"
Cohesion: 0.25
Nodes (8): analyzer_parameters, dt, end_frame, frame_step, scattering, start_frame, time_unit, wavevector_q

### Community 521 - "xpcsjax_two_component.yaml"
Cohesion: 0.08
Nodes (24): analysis_mode, max, min, name, initial_parameters, active_parameters, fixed_parameters, parameter_names (+16 more)

### Community 525 - "inverse_transform_per_angle_params"
Cohesion: 0.24
Nodes (9): test_close_event_calls_queue_shutdown(), test_close_project_clears_folder_name_from_sidebar(), test_close_project_stops_active_and_pending_runs(), test_create_project_shows_folder_name_in_sidebar(), test_repeated_runs_get_distinct_output_dirs(), test_show_result_renders_summary(), test_status_and_log_slots_update_widgets(), test_window_constructs_with_expected_actions() (+1 more)

### Community 532 - "initial_parameters"
Cohesion: 0.25
Nodes (8): initial_parameters, active_parameters, fixed_parameters, parameter_names, per_angle_scaling, values, contrast, offset

### Community 534 - "stratification"
Cohesion: 0.14
Nodes (14): optimization, max_iterations, sequential, stratification, min_success_rate, weighting, check_memory_safety, collect_diagnostics (+6 more)

### Community 536 - "initial_parameters"
Cohesion: 0.25
Nodes (8): initial_parameters, active_parameters, fixed_parameters, parameter_names, per_angle_scaling, values, contrast, offset

### Community 540 - "initial_parameters"
Cohesion: 0.25
Nodes (8): initial_parameters, active_parameters, fixed_parameters, parameter_names, per_angle_scaling, values, contrast, offset

### Community 545 - "GradientCollapseMonitor"
Cohesion: 0.08
Nodes (23): _monitor(), test_callback_feeds_monitor_per_iteration(), grad_fn(), test_callback_swallows_grad_fn_errors(), test_diagnostics_block_shape_and_mechanism(), test_diagnostics_empty_history_is_fallback(), test_update_frequency_throttles_grad_evals(), test_zero_or_nan_denominator_yields_inf_ratio() (+15 more)

### Community 548 - "agy closing check of PR #81"
Cohesion: 0.50
Nodes (3): agy closing check of PR #81, New issues introduced by the fixes, Verdict

### Community 550 - "test_transforms.py"
Cohesion: 0.05
Nodes (46): test_x_scale_override_beyond_float_range_is_ignored_not_raised(), _laminar_index_map(), test_adjust_covariance_beta_unchanged(), test_adjust_covariance_log_jacobian(), test_adjust_covariance_no_state_or_empty(), test_build_physical_index_map(), test_format_x_scale_for_log(), test_forward_bounds_none_or_empty_state_passthrough() (+38 more)

### Community 551 - "regularization"
Cohesion: 0.11
Nodes (19): enable, gradient_monitoring, hierarchical, regularization, consecutive_triggers, enable, ratio_threshold, enable (+11 more)

### Community 552 - "regularization"
Cohesion: 0.11
Nodes (19): enable, gradient_monitoring, hierarchical, regularization, consecutive_triggers, enable, ratio_threshold, enable (+11 more)

### Community 554 - "codex position — round 2"
Cohesion: 0.29
Nodes (6): Anything the plan missed, codex position — round 2, core-B3 open point (check inside model_func): DROP — Validate both time coordinates once at the adapter boundary, where their meaning and effective `dt` are known. A check tied to cache misses and concrete NumPy arrays would leave traced calls uncovered., core-B3: RATIFY, data-B9: RATIFY, R4-A3: RATIFY

### Community 560 - "data 模块"
Cohesion: 0.22
Nodes (8): data 模块, 入口与启动, 关键依赖与配置, 变更记录 (Changelog), 常见问题 (FAQ), 模块职责, 测试与质量, 相关文件清单

### Community 563 - "test_config_debug_null_nonfinite.py"
Cohesion: 0.18
Nodes (11): _has_error(), test_heterodyne_finite_value_still_passes(), test_heterodyne_nan_is_error(), test_homodyne_finite_value_still_passes(), test_homodyne_inf_is_error(), test_homodyne_nan_is_error(), test_inverted_bounds_rejected(), test_one_sided_override_inverting_against_default_rejected() (+3 more)

### Community 569 - "ConfigManager"
Cohesion: 0.33
Nodes (6): AnalysisMode (4 modes), ConfigManager, NLSQConfig, parameter_registry, ParameterManager, service.config

### Community 570 - "Codex closing report"
Cohesion: 0.33
Nodes (5): Codex closing report, Fix check, Handoffs, Regressions, Verdict

### Community 571 - "codex position — round 1"
Cohesion: 0.33
Nodes (5): codex position — round 1, core-B3, data-B9, Disagreements with Claude's recommendation, R4-A3

### Community 572 - "codex closing check of PR #81"
Cohesion: 0.33
Nodes (5): codex closing check of PR #81, F1: An explicit null now turns on Layer 3 in heterodyne hybrid streaming, New issues introduced by the fixes, Per-finding status, Verdict

### Community 579 - "shear_weighting"
Cohesion: 0.29
Nodes (7): shear_weighting, alpha, enable, initial_phi0, min_weight, normalize, update_frequency

### Community 584 - "A. Fix review"
Cohesion: 0.20
Nodes (10): A. Fix review, R3-A10: R2-C2 — Mixed-width HDF quality candidates can still exceed preflight allocation limits, R3-A11: R2-A8 — Mixed floating-point bins no longer use their source arithmetic on selective reads, R3-A2: R2-A2 — Shared weight slabs still fail during engine scoring, R3-A3: R2-A7 — The covariance count diverges from the actual residual mask, R3-A6: R2-A13 — Raw Unicode in the newline workaround still corrupts valid paths, R3-A7: R2-C4 — Cache replay still leaks degradation across loader calls, R3-A8: R2-A3 — Zero data degrees of freedom still yield a finite covariance (+2 more)

### Community 585 - "fit_nlsq_cmaes"
Cohesion: 0.03
Nodes (50): Bugs, Codex review — shard optescape, Files read, Non-blocking notes, optescape-B2: CMA-ES refinement reports convergence when the local solver exhausts its evaluation budget, optescape-B3: Selecting streaming CMA-ES refinement prevents refinement from running, optescape-B4: Adaptive population sizing overrides an explicit CMA-ES generation cap, optescape-B5: A timed-out multistart worker survives fallback and can block process exit (+42 more)

### Community 587 - "AnalysisMode"
Cohesion: 0.05
Nodes (32): cli-B5: Standalone simulation drops fixed parameters before assembling the model vector, config-B7: Public homodyne `ParameterSpace` rejects a null bound that its manager accepts, test_empty_active_parameters_list_means_none_active(), test_missing_active_parameters_key_falls_back_to_defaults(), test_analysis_mode_property_returns_enum(), test_null_bound_falls_back_to_default(), test_empty_tied_parameters_dict_is_noop_for_homodyne(), test_malformed_tied_parameters_still_rejected_for_homodyne() (+24 more)

### Community 592 - "build_heterodyne_pointwise_model"
Cohesion: 0.10
Nodes (11): optstrat-B2: Weighted heterodyne streaming swaps sigma slabs for unsorted angles, test_frozen_per_angle_scaling_invariant_to_input_phi_order(), _frozen(), test_model_fn_pointwise_matches_kernel(), test_pointwise_data_excludes_t0_and_diagonal(), test_pointwise_model_averaged_param_layout(), test_pointwise_model_rejects_removed_token(), test_optstrat_b2() (+3 more)

### Community 593 - "AdvancedMemoryManager"
Cohesion: 0.14
Nodes (7): restore_gc(), test_late_warning_callback_after_shutdown_does_not_retighten(), test_recovery_of_one_manager_keeps_the_other_tightening(), test_two_managers_restore_the_original_thresholds(), manager(), test_data_b18(), AdvancedMemoryManager

### Community 596 - "Codex review — shard opthet"
Cohesion: 0.40
Nodes (4): Codex review — shard opthet, Files read, Non-blocking notes, Verdict

### Community 597 - "对外接口"
Cohesion: 0.09
Nodes (19): config 模块, 入口与启动, 关键依赖与配置, 变更记录 (Changelog), 对外接口, 常见问题 (FAQ), 数据模型, 模块职责 (+11 more)

### Community 598 - "service 模块"
Cohesion: 0.25
Nodes (7): service 模块, 变更记录 (Changelog), 常见问题 (FAQ), 数据模型, 模块职责, 测试与质量, 相关文件清单

### Community 599 - "Codex round 3 report"
Cohesion: 0.29
Nodes (6): B. Disputes, C. New findings, Codex round 3 report, R3-C1: Stateful homodyne plots — The measured-q rebuild adds mandatory frame fields to plotting config, R3-C2: Standard executor — An exhausted backend fit is published as converged, Verdict

### Community 610 - "nlsq_plots.py"
Cohesion: 0.06
Nodes (33): ioviz-B8: Per-angle simulated heatmaps display the mean contrast and offset, R2-A11: gui-B4/ioviz-B2 — The documented stateful plotting path still evaluates the wrong q, test_viz_sorted_unique_scaling_unchanged_for_unique_phi(), test_viz_uses_row_indexed_scaling_for_duplicate_phi(), test_ioviz_b2(), test_r3_c1_stateful_plot_model_keeps_its_own_grid_at_fit_q(), test_r4_c1_fit_q_twin_does_not_chain_previous_twins(), test_heterodyne_evaluator_matches_fit_time_model_on_short_grid() (+25 more)

### Community 613 - "test_aps_u_alloc_guard.py"
Cohesion: 0.31
Nodes (6): _FakeDS, test_guard_noop_when_no_valid_bins_in_range(), test_guard_passes_for_legitimate_small_input(), test_guard_rejects_budget_exceeded(), test_guard_rejects_non_square(), test_guard_rejects_oversized_frame_count()

### Community 615 - "Claude + Codex review/debug loop — 2026-11-24"
Cohesion: 0.20
Nodes (9): Behaviour changes users can see, Claude + Codex review/debug loop — 2026-11-24, Fixes that change reported uncertainties or DOF, How it was run, Maintainer decisions, Not done, Recommendation, Summary (+1 more)

### Community 618 - "_validate_xla_mode"
Cohesion: 0.40
Nodes (3): test_install_shell_completion_routes(), test_validate_xla_mode(), _validate_xla_mode()

### Community 621 - "test_result_accessors.py"
Cohesion: 0.48
Nodes (5): _result(), test_accessors_raise_clearly_when_n_physics_unknown(), test_global_escape_typed_read(), test_physics_and_scaling_split_when_n_physics_known(), test_physics_parameters_empty_when_n_physics_zero()

### Community 625 - "compute_c2_heterodyne"
Cohesion: 0.07
Nodes (24): _het_params(), test_compute_g1_total_elementwise_time_grid_avoids_truncation(), test_heterodyne_chi_squared_ignores_diagonal_and_frame0_perturbation(), test_heterodyne_chi_squared_masks_nonpositive_and_nonfinite_weights(), test_heterodyne_chi_squared_matches_residuals_masking(), test_heterodyne_chi_squared_zero_weight_huge_value_does_not_overflow(), case(), _position() (+16 more)

### Community 635 - "test_l4_callback_layout.py"
Cohesion: 0.29
Nodes (7): _make(), _StubConfig, _StubModel, _StubParamManager, test_disabled_monitoring_returns_none(), test_physics_first_layout_partitions_physics_as_head(), test_scaling_first_layout_partitions_physics_as_tail()

### Community 643 - "types"
Cohesion: 0.06
Nodes (19): _patch_hessian(), test_a_failing_inversion_gives_a_placeholder_not_an_error(), test_held_value_keeps_zero_uncertainty_when_the_hessian_is_singular(), test_unusable_hessian_gives_a_placeholder(), test_well_conditioned_hessian_gives_the_covariance(), matrix(), _layer2(), _rows() (+11 more)

### Community 656 - "test_nlsq_support_modules.py"
Cohesion: 0.08
Nodes (19): test_finite_env_is_still_clamped_and_used(), test_heterodyne_nonfinite_env_keeps_the_default_budget(), test_homodyne_nonfinite_env_keeps_the_default_fraction(), _linear_residual(), test_adaptive_threshold_argument_source(), test_adaptive_threshold_clamps_fraction(), test_adaptive_threshold_default_source(), test_adaptive_threshold_env_source() (+11 more)

### Community 659 - "agy position — round 2"
Cohesion: 0.33
Nodes (5): agy position — round 2, core-B3 open point (check inside model_func): DROP — All in-package adapter calls already pass through `_build_model_function` outside any JAX trace, so checking there closes the bug with minimal risk and avoids putting eager array checks inside a potentially traced closure. Direct callers of `get_or_create_model` can rely on a brief docstring note pointing to the `[0, (GRID_SIZE - 1) * dt]` fallback bound., core-B3: RATIFY, data-B9: RATIFY, R4-A3: RATIFY

### Community 665 - "load_and_merge_config"
Cohesion: 0.11
Nodes (16): Bugs, cli-B10: The public `xpcsjax.cli.main` export changes type with import order, cli-B2: A JSON-only rerun can write current C₂ arrays into a previous fit’s NPZ, cli-B6: Config validation reports empty and scalar YAML documents as valid, cli-B9: A previous shell activation overrides the newly activated environment’s XLA mode, Codex review — shard cli, Files read, Non-blocking notes (+8 more)

### Community 667 - "strategies/__init__.py"
Cohesion: 0.03
Nodes (51): test_empty_input_has_an_empty_order_and_no_chunks(), test_single_angle_chunks_are_bounded_contiguous_with_short_remainder(), test_single_angle_exact_multiple_and_large_unbounded_case(), test_single_angle_small_input_is_one_chunk(), _balanced_dataset(), _stratify(), test_adaptive_chunk_size_clamped_to_max(), test_adaptive_chunk_size_clamped_to_min() (+43 more)

### Community 676 - "test_thread_count_is_divided_across_concurrent_fits"
Cohesion: 0.29
Nodes (3): test_configure_jax_cpu_never_adds_fast_math_on_avx512(), test_thread_count_is_divided_across_concurrent_fits(), test_thread_reservation_at_tier_boundaries()

### Community 677 - "configure_cpu_hpc"
Cohesion: 0.28
Nodes (4): configure_cpu_hpc(), _configure_jax_cpu(), _jax_backend_initialized(), _set_cpu_environment_variables()

### Community 687 - "log_performance"
Cohesion: 0.22
Nodes (3): get_logger(), jit(), log_performance()

### Community 697 - "test_codex_r2.py"
Cohesion: 0.12
Nodes (19): Bugs, opthet-B10: Nested configuration enables regularization even when `enable` is false, opthet-B11: Uniform non-unit weights change the robust objective but the engine discards them, opthet-B12: Stratified budget exhaustion is graded as a hard failure, opthet-B2: Stratified-LS results label sorted scaling and per-angle chi-squared with input-order angles, opthet-B5: Joint individual global searches fall back when any physics parameter is fixed, opthet-B7: The engine route sends bounded `lm` fits into a backend that rejects them, opthet-B8: The stratified gradient check rejects fits with sensitivity in other parameters (+11 more)

## Knowledge Gaps
- **175 isolated node(s):** `g1/g2/c2 correlation functions`, `Bradbury2018 - JAX composable transformations`, `Duri2005 - Time-resolved-correlation measurements`, `Hansen2016 - CMA evolution strategy tutorial`, `Lumma2000 - Area detector based photon correlation` (+170 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 5964 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **187 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `get_logger()` connect `nlsq/__init__.py` to `jax_backend.py`, `fit_heterodyne_stratified_least_squares`, `test_heterodyne_memory_adapter.py`, `data/validation.py`, `logging`, `StratifiedResidualFunction`, `service/persist.py`, `models.py`, `copy`, `XPCSDataFilter`, `test_transforms.py`, `diagonal_correction.py`, `test_laminar_streaming_diag.py`, `preprocessing.py`, `heterodyne_logging.py`, `NLSQConfig`, `heterodyne_adapter.py`, `wrapper.py`, `xpcs_loader.py`, `fit_two_component_via_engine`, `numpy`, `.from_config`, `test_debug_audit_2026_08_05.py`, `test_plots_view.py`, `test_codex_cli.py`, `_build_param_dict`, `nlsq_plots.py`, `cmaes_wrapper.py`, `apply_angle_filtering_for_optimization`, `npz_cache.py`, `resolve_per_angle_mode`, `coerce_finite_float`, `test_fit_quality.py`, `load_dataset`, `test_instrument_drafts.py`, `HomodyneModel`, `types`, `adapter.py`, `jax_numpy`, `test_heterodyne_data_prep.py`, `test_unidentified_uncertainty_marks.py`, `xpcsjax/cli/__init__.py`, `strategies/__init__.py`, `homodyne_model.py`, `sequential.py`, `test_physics_nlsq_degenerate_grid.py`, `log_performance`, `test_memory_manager_logging.py`, `save_nlsq_json_files`, `nlsq/validation.py`, `main.py`, `parameter_utils.py`, `._configure_impl`, `test_two_component_observation_counts.py`, `ResultBuilder`, `quality_controller.py`, `numpy`, `_logger_that_raises_on_log`, `FitOverrides`, `test_logging.py`, `ResultPresenter`, `physics_validators.py`, `log_phase`, `physics.py`, `test_logging_primitives.py`, `multistart.py`, `simulated.py`, `configure_logging`, `heterodyne_scaling_utils.py`, `types`, `shear_weighting.py`, `Any`, `test_plot_filename_collisions.py`, `datashader_backend.py`, `parallel_accumulator.py`, `device 模块`, `fit_nlsq`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 150 inferred relationships involving `ConfigManager` (e.g. with `data-B9: The loader ignores the shipped cache enable flag and cache directory` and `optstrat-B10: Generic hybrid streaming rejects the wrapper’s normal config type`) actually correct?**
  _`ConfigManager` has 150 INFERRED edges - model-reasoned connections that need verification._
- **What connects `g1/g2/c2 correlation functions`, `Bradbury2018 - JAX composable transformations`, `Duri2005 - Time-resolved-correlation measurements` to the rest of the system?**
  _175 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `make_synthetic_two_component` be split into smaller, more focused modules?**
  _Cohesion score 0.02191730921012689 - nodes in this community are weakly interconnected._
- **Why does `ConfigManager` connect `ConfigManager` to `make_synthetic_two_component`, `test_heterodyne_constant_mode.py`, `test_equal_bounds_scaling.py`, `test_rank_deficient_covariance.py`, `adapter.py`, `_resolve_parameter_names`, `logging`, `test_unidentified_uncertainty_marks.py`, `_normalize_data_to_object`, `service/persist.py`, `NLSQWrapper`, `load_and_merge_config`, `pytest`, `xpcsjax/cli/__init__.py`, `models.py`, `copy`, `.from_config`, `nlsq/__init__.py`, `color_scale`, `fit_with_stratified_hybrid_streaming_heterodyne`, `Decision round: close the 3 remaining open items`, `XPCSDataFilter`, `test_heterodyne_tied_ssr_discriminators.py`, `test_observed_row_count.py`, `NLSQResult`, `fit_nlsq`, `data 模块`, `create_ooc_kernels`, `test_config_debug_null_nonfinite.py`, `_save_fit_comparison_only`, `simulated.py`, `wrapper.py`, `test_codex_r2.py`, `test_plot_filename_collisions.py`, `ConfigManager`, `StrategyDecision`, `test_debug_audit_regressions.py`, `test_heterodyne_tied_result_assembly.py`, `run_fit`, `test_fit_input_axes.py`, `test_prestratified_rows.py`, `fit_two_component_via_engine`, `numpy`, `fit_nlsq_cmaes`, `AnalysisMode`, `test_equal_bounds_large_routes.py`, `load_config`, `make_model`, `test_plots_view.py`, `对外接口`, `test_template_keys_are_read.py`, `test_fit_quality.py`, `test_codex_cli.py`, `test_stratification_chunk_size_settings.py`, `test_equal_bounds_direct_calls.py`, `test_homodyne_engine_preservation.py`, `test_codex_gui.py`, `_build_param_dict`, `numpy`, `test_sigma_label.py`, `FitOverrides`, `build_heterodyne_stratified_data`, `config/test_debug_audit_2026_06_17.py`, `cmaes_wrapper.py`, `Bugs`, `OptimizationResult`, `test_laminar_no_worse_phase6.py`, `test_codex_review_fixes.py`, `yaml`, `load_dataset`, `HomodyneModel`, `test_instrument_drafts.py`, `test_ftol_and_equal_bounds.py`, `pathlib`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 131 inferred relationships involving `NLSQConfig` (e.g. with `_cfg()` and `_diag()`) actually correct?**
  _`NLSQConfig` has 131 INFERRED edges - model-reasoned connections that need verification._
- **Should `_build_joint_problem` be split into smaller, more focused modules?**
  _Cohesion score 0.04134697357203751 - nodes in this community are weakly interconnected._